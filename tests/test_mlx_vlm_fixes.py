"""mlx-vlm prefix-reuse guard: a ``CacheList`` layout has no top-level
``offset``, so mlx-vlm took a stale cache for one that needs no trim."""

import mlx.core as mx
import pytest

pytest.importorskip("mlx_vlm")

from mlx_vlm.generate import dispatch  # noqa: E402
from mlx_vlm.models.cache import ArraysCache, CacheList, KVCache  # noqa: E402

from olmlx.engine import mlx_vlm_fixes  # noqa: E402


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
