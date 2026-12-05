"""mlx-vlm prefix-reuse guard: a ``CacheList`` layout has no top-level
``offset``, so mlx-vlm took a stale cache for one that needs no trim."""

import mlx.core as mx
import pytest

pytest.importorskip("mlx_vlm")

from mlx_vlm.generate import dispatch  # noqa: E402
from mlx_vlm.models.cache import ArraysCache, CacheList, KVCache  # noqa: E402

from applerum.engine import mlx_vlm_fixes  # noqa: E402


def _filled_kv(tokens: int) -> KVCache:
    cache = KVCache()
    cache.update_and_fetch(mx.zeros((1, 1, tokens, 4)), mx.zeros((1, 1, tokens, 4)))
    return cache


@pytest.fixture
def guard(monkeypatch):
    """The guard over mlx-vlm's own function, uninstalled afterwards."""
    original = mlx_vlm_fixes._original_trim_amount or dispatch._prefix_cache_trim_amount
    monkeypatch.setattr(dispatch, "_prefix_cache_trim_amount", original)
    monkeypatch.setattr(mlx_vlm_fixes, "_original_trim_amount", None)
    mlx_vlm_fixes.install_prefix_trim_guard()
    mlx_vlm_fixes.install_prefix_trim_guard()  # idempotent
    assert dispatch._prefix_cache_trim_amount is mlx_vlm_fixes._guarded_trim_amount
    return original


def test_upstream_misses_cache_list_length(guard):
    """Locks in the upstream behaviour the guard exists for."""
    layout = [CacheList(_filled_kv(10), ArraysCache(2))]
    assert guard(layout, 3) == 0


def test_untrimmable_cache_list_past_prefix_is_cold(guard):
    # Inkling 2: every entry is CacheList(attention, conv state).
    layout = [CacheList(_filled_kv(10), ArraysCache(2))]
    assert dispatch._prefix_cache_trim_amount(layout, 3) is None


def test_cache_list_exactly_at_prefix_is_reused(guard):
    layout = [CacheList(_filled_kv(10), ArraysCache(2))]
    assert dispatch._prefix_cache_trim_amount(layout, 10) == 0


def test_trimmable_cache_list_reports_its_trim(guard):
    layout = [CacheList(_filled_kv(10), _filled_kv(10))]
    assert dispatch._prefix_cache_trim_amount(layout, 4) == 6


def test_flat_layouts_keep_upstream_result(guard):
    assert dispatch._prefix_cache_trim_amount([_filled_kv(10)], 4) == 6
    assert dispatch._prefix_cache_trim_amount([_filled_kv(10)], 10) == 0
    # Hybrid flat layout (qwen4_exp): upstream already refuses.
    assert (
        dispatch._prefix_cache_trim_amount([_filled_kv(10), ArraysCache(2)], 4) is None
    )


# --- Gemma 4 E2B/E4B per-layer inputs on a prefix hit ----------------------


def _tiny_gemma4_text():
    """mlx-vlm's real Gemma 4 text model with per-layer token embeddings."""
    from mlx.utils import tree_map
    from mlx_vlm.models.gemma4.config import TextConfig
    from mlx_vlm.models.gemma4.language import Gemma4TextModel

    mx.random.seed(0)
    config = TextConfig(
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=2,
        head_dim=16,
        global_head_dim=16,
        vocab_size=64,
        vocab_size_per_layer_input=64,
        num_key_value_heads=1,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=8,
        sliding_window=64,
        sliding_window_pattern=2,
    )
    model = Gemma4TextModel(config)
    model.update(
        tree_map(
            lambda a: mx.random.normal(a.shape, dtype=mx.float32) * 0.2,
            model.parameters(),
        )
    )
    mx.eval(model.parameters())
    return model


def _gemma4_forward_like_mlx_vlm(model, ids, prefix):
    """The calls mlx-vlm makes for a prompt whose first ``prefix`` tokens are
    already cached: per-layer inputs for the rest, a chunk with all but the
    last token, then the last token."""
    from mlx_vlm.models.cache import KVCache

    cache = [KVCache() for _ in model.layers]
    if prefix:
        model(mx.array([ids[:prefix]]), cache=cache)
    rest = mx.array([ids[prefix:]])
    per_layer = model.get_per_layer_inputs(rest)
    embeds = model.embed_tokens(rest) * model.embed_scale
    model(
        rest[:, :-1],
        inputs_embeds=embeds[:, :-1],
        cache=cache,
        per_layer_inputs=per_layer,
    )
    out = model(
        rest[:, -1:],
        inputs_embeds=embeds[:, -1:],
        cache=cache,
        per_layer_inputs=per_layer,
    )
    mx.eval(out)
    return out[:, -1]


@pytest.fixture
def gemma4_guard(monkeypatch):
    from mlx_vlm.models.gemma4.language import Gemma4TextModel

    original = mlx_vlm_fixes._gemma4_original_call or Gemma4TextModel.__call__
    monkeypatch.setattr(Gemma4TextModel, "__call__", original)
    monkeypatch.setattr(mlx_vlm_fixes, "_gemma4_original_call", None)
    return Gemma4TextModel


_GEMMA_IDS = [2, 11, 23, 5, 41, 7, 19, 33, 29, 13, 47, 3]


def test_upstream_gemma4_shifts_per_layer_inputs_on_a_prefix_hit(gemma4_guard):
    """Locks in the upstream behaviour the guard exists for."""
    model = _tiny_gemma4_text()
    cold = _gemma4_forward_like_mlx_vlm(model, _GEMMA_IDS, prefix=0)
    warm = _gemma4_forward_like_mlx_vlm(model, _GEMMA_IDS, prefix=4)
    assert not mx.allclose(cold, warm, atol=1e-3).item()


def test_gemma4_prefix_hit_matches_a_cold_prefill(gemma4_guard):
    mlx_vlm_fixes.install_gemma4_per_layer_guard()
    mlx_vlm_fixes.install_gemma4_per_layer_guard()  # idempotent
    assert gemma4_guard.__call__ is mlx_vlm_fixes._gemma4_guarded_call
    model = _tiny_gemma4_text()
    cold = _gemma4_forward_like_mlx_vlm(model, _GEMMA_IDS, prefix=0)
    for prefix in (1, 4, 9):
        warm = _gemma4_forward_like_mlx_vlm(model, _GEMMA_IDS, prefix=prefix)
        assert mx.allclose(cold, warm, atol=1e-4).item(), prefix


def test_gemma4_guard_keeps_plain_calls_unchanged(gemma4_guard):
    model = _tiny_gemma4_text()
    ids = mx.array([_GEMMA_IDS])
    before = model(ids)
    mlx_vlm_fixes.install_gemma4_per_layer_guard()
    after = model(ids)
    assert mx.array_equal(before, after).item()
