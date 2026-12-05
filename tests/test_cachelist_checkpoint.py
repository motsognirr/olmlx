"""``CacheList`` layouts on the checkpoint path, beyond GigaChat 4.

The checkpoint allowlist judges a ``CacheList`` by its members, which also
puts mlx-lm's DeepSeek V3.2 (``CacheList(KVCache, KVCache)`` on every layer:
MLA latents plus the sparse indexer's keys) on that path. A tiny real model
checks that a snapshot of that layout resumes like the live cache.
"""

import threading

import mlx.core as mx
import pytest
from mlx.utils import tree_map

_TOPK = 8
_VOCAB = 256


def _tiny_deepseek_v32():
    from mlx_lm.models.deepseek_v32 import Model, ModelArgs

    mx.random.seed(0)
    model = Model(
        ModelArgs(
            vocab_size=_VOCAB,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=8,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
            kv_lora_rank=32,
            q_lora_rank=48,
            qk_rope_head_dim=16,
            qk_nope_head_dim=16,
            v_head_dim=16,
            index_head_dim=32,
            index_n_heads=4,
            index_topk=_TOPK,
        )
    )

    def _randomize(p):
        noise = mx.random.normal(p.shape) * 0.1
        return noise if p.ndim > 1 else p + noise

    model.update(tree_map(_randomize, model.parameters()))
    mx.eval(model.parameters())
    return model


def _tokens(n):
    mx.random.seed(1)
    return mx.random.randint(0, _VOCAB, (1, n))


@pytest.fixture(autouse=True)
def _cpu():
    with mx.stream(mx.cpu):
        yield


def test_deepseek_v32_layout_takes_the_checkpoint_path():
    from applerum.engine.cache_capabilities import (
        _cache_supports_checkpoint_persistence,
        _cache_supports_trim,
    )

    cache = _tiny_deepseek_v32().make_cache()
    assert {type(c).__name__ for c in cache} == {"CacheList"}
    assert _cache_supports_checkpoint_persistence(cache)
    assert not _cache_supports_trim(cache)


def test_deepseek_v32_resumed_snapshot_matches_one_forward():
    from applerum.engine.prompt_cache.checkpoint import snapshot_cache_for_persistence

    model = _tiny_deepseek_v32()
    toks = _tokens(40)  # well past index_topk: the sparse path is active
    full = model(toks, cache=model.make_cache())

    cache = model.make_cache()
    model(toks[:, :24], cache=cache)
    # eager_eval=False is what the drive passes for a layout with no
    # ArraysCache, after evaluating the state itself.
    mx.eval([c.state for c in cache])
    snapshot = snapshot_cache_for_persistence(cache, eager_eval=False)
    model(toks[:, 24:], cache=cache)  # the live cache moves on

    for _ in range(2):
        resumed = snapshot_cache_for_persistence(snapshot, eager_eval=False)
        tail = model(toks[:, 24:], cache=resumed)
        assert mx.allclose(full[:, 24:], tail, atol=1e-4).item()


def test_deepseek_v32_snapshot_resumes_on_another_thread():
    """On the default device: a lazy leaf bound to the snapshotting thread's
    stream would raise ``There is no Stream`` on the resuming one."""
    from applerum.engine.prompt_cache.checkpoint import (
        flatten_cache_state,
        snapshot_cache_for_persistence,
    )

    out: dict = {}

    def build():
        try:
            with mx.stream(mx.default_device()):
                model = _tiny_deepseek_v32()
                toks = _tokens(40)
                cache = model.make_cache()
                model(toks[:, :24], cache=cache)
                mx.eval(flatten_cache_state(cache))
                out["snapshot"] = snapshot_cache_for_persistence(
                    cache, eager_eval=False
                )
                out["model"], out["toks"] = model, toks
        except Exception as exc:  # pragma: no cover - surfaced below
            out["error"] = exc

    def resume():
        try:
            with mx.stream(mx.default_device()):
                cache = snapshot_cache_for_persistence(
                    out["snapshot"], eager_eval=False
                )
                logits = out["model"](out["toks"][:, 24:], cache=cache)
                mx.eval(logits)
                out["shape"] = logits.shape
        except Exception as exc:  # pragma: no cover - surfaced below
            out["error"] = exc

    for target in (build, resume):
        thread = threading.Thread(target=target)
        thread.start()
        thread.join()
        assert "error" not in out, out.get("error")
    assert out["shape"] == (1, 16, _VOCAB)
