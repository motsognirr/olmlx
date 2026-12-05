"""Vendored GigaChat 4 architecture (applerum.engine.backports.gigachat4).

A tiny real model: hybrid Gated DeltaNet + MLA layers, with ``index_topk``
small enough that the sparse indexer is active for most of each prompt.
"""

import threading

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten, tree_map

from applerum.engine.backports import install_mlx_lm_backports

_TOPK = 8
_TINY_CONFIG = {
    "model_type": "gigachat4",
    "vocab_size": 256,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "kv_lora_rank": 32,
    "q_lora_rank": 48,
    "qk_rope_head_dim": 16,
    "qk_nope_head_dim": 16,
    "v_head_dim": 16,
    "full_attention_layers": [1, 3],
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_attn_o_norm_eps": 1e-6,
    "swiglu_limit": 10.0,
    "final_logit_softcapping": 30.0,
    "index_n_heads": 4,
    "index_head_dim": 32,
    "index_topk": _TOPK,
    "rope_scaling": {
        "factor": 32.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 32768,
        "type": "yarn",
    },
}


def _classes():
    install_mlx_lm_backports()
    from mlx_lm.utils import _get_classes

    return _get_classes(_TINY_CONFIG)


def _tiny_model(**overrides):
    model_cls, args_cls = _classes()
    mx.random.seed(0)
    model = model_cls(args_cls.from_dict({**_TINY_CONFIG, **overrides}))

    # Zero-initialised gates and unit norms would hide most of the model.
    def _randomize(p):
        noise = mx.random.normal(p.shape) * 0.1
        return noise if p.ndim > 1 else p + noise

    model.update(tree_map(_randomize, model.parameters()))
    mx.eval(model.parameters())
    return model


def _tokens(n, seed=1):
    mx.random.seed(seed)
    return mx.random.randint(0, _TINY_CONFIG["vocab_size"], (1, n))


@pytest.fixture(scope="module")
def model():
    with mx.stream(mx.cpu):
        yield _tiny_model()


@pytest.fixture(autouse=True)
def _cpu():
    # Float32 matmul on Metal is only good to ~1e-3; parity needs the CPU.
    with mx.stream(mx.cpu):
        yield


def test_registration_resolves_gigachat4_model_type():
    import importlib.util

    install_mlx_lm_backports()
    assert importlib.util.find_spec("mlx_lm.models.gigachat4") is not None


def test_cache_layout_is_arrays_for_linear_and_cachelist_for_attention(model):
    names = [type(c).__name__ for c in model.make_cache()]
    assert names == ["ArraysCache", "CacheList", "ArraysCache", "CacheList"]


def test_split_prefill_matches_one_forward(model):
    toks = _tokens(40)
    full = model(toks, cache=model.make_cache())
    cache = model.make_cache()
    model(toks[:, :24], cache=cache)
    tail = model(toks[:, 24:], cache=cache)
    assert mx.allclose(full[:, 24:], tail, atol=1e-4).item()


def test_single_token_decode_matches_one_forward(model):
    # L == 1 takes the gathered-keys path once the cache passes index_topk.
    toks = _tokens(3 * _TOPK)
    full = model(toks, cache=model.make_cache())
    cache = model.make_cache()
    steps = [model(toks[:, i : i + 1], cache=cache) for i in range(toks.shape[1])]
    assert mx.allclose(full, mx.concatenate(steps, axis=1), atol=1e-4).item()


def test_sparse_indexer_changes_the_output(model):
    # With index_topk above the prompt length attention is dense; the tiny
    # prompt is long enough that the sparse selection must differ from it.
    toks = _tokens(40)
    sparse = model(toks, cache=model.make_cache())
    for layer in model.layers:
        if not layer.is_linear:
            layer.self_attn.indexer.index_topk = 1000
    try:
        dense = model(toks, cache=model.make_cache())
    finally:
        for layer in model.layers:
            if not layer.is_linear:
                layer.self_attn.indexer.index_topk = _TOPK
    assert mx.allclose(sparse[:, :_TOPK], dense[:, :_TOPK], atol=1e-4).item()
    assert not mx.allclose(sparse[:, -1], dense[:, -1], atol=1e-4).item()


def test_logits_are_soft_capped():
    model = _tiny_model(final_logit_softcapping=0.5)
    logits = model(_tokens(12))
    assert mx.abs(logits).max().item() <= 0.5
    assert logits.dtype == mx.float32


def test_unsupported_variant_is_refused_at_load():
    _, args_cls = _classes()
    with pytest.raises(ValueError, match="norm_type"):
        args_cls.from_dict({**_TINY_CONFIG, "norm_type": "RMSNorm"})
    with pytest.raises(ValueError, match="full_attention_layers"):
        args_cls.from_dict({**_TINY_CONFIG, "full_attention_layers": []})


def test_sanitize_converts_the_reference_layout(model):
    """Reference names (per-expert MLPs, kv_b_proj, torch conv layout, an MTP
    layer, drafter weights) load into the same model."""
    args = model.args
    ours = dict(tree_flatten(model.parameters()))
    ref = {}
    for key, value in ours.items():
        if ".mlp.switch_mlp." in key:
            prefix, rest = key.split(".mlp.switch_mlp.")
            for e in range(args.n_routed_experts):
                ref[f"{prefix}.mlp.experts.{e}.{rest}"] = value[e]
        elif key.endswith("self_attn.embed_q.weight"):
            prefix = key[: -len("embed_q.weight")]
            wk = value.swapaxes(-1, -2)
            wv = ours[prefix + "unembed_out.weight"]
            ref[prefix + "kv_b_proj.weight"] = mx.concatenate([wk, wv], axis=1).reshape(
                -1, args.kv_lora_rank
            )
        elif key.endswith("self_attn.unembed_out.weight"):
            continue
        elif key.endswith("conv1d.weight"):
            ref[key] = value.moveaxis(1, 2)
        else:
            ref[key] = value
    ref[f"model.layers.{args.num_hidden_layers}.mlp.gate.weight"] = mx.zeros((2, 2))
    ref["dflash_draft.fc.weight"] = mx.zeros((2, 2))

    sanitized = model.sanitize(ref)
    assert set(sanitized) == set(ours)
    for key, value in ours.items():
        assert sanitized[key].shape == value.shape, key
        assert mx.array_equal(sanitized[key], value).item(), key


def test_sanitize_leaves_a_converted_checkpoint_unchanged(model):
    ours = dict(tree_flatten(model.parameters()))
    sanitized = model.sanitize(dict(ours))
    assert set(sanitized) == set(ours)
    assert all(sanitized[k] is ours[k] for k in ours)


class TestTokenizerLoadsWithoutRepoCode:
    """The model repo's ``config.json`` points ``auto_map`` at a
    ``configuration_gigachat4.py`` shipped beside the weights. transformers
    doesn't know the model type, so loading the tokenizer would import and
    run that file (applerum defaults ``trust_remote_code`` on for tokenizers).
    The backport makes the config irrelevant: the tokenizer loads from
    ``tokenizer.json`` and the repo's code is never executed."""

    @staticmethod
    def _write_repo(path, config):
        import json

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        vocab = {"<s>": 0, "</s>": 1, "hi": 2}
        Tokenizer(WordLevel(vocab, unk_token="</s>")).save(str(path / "tokenizer.json"))
        (path / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "TokenizersBackend", "eos_token": "</s>"})
        )
        (path / "config.json").write_text(json.dumps(config))
        # Importing this file is the thing that must not happen.
        (path / "configuration_gigachat4.py").write_text(
            "from pathlib import Path\n"
            "Path(__file__).with_name('EXECUTED').write_text('x')\n"
            "from transformers import PreTrainedConfig\n"
            "class GigaChat4Config(PreTrainedConfig):\n"
            "    model_type = 'gigachat4'\n"
        )

    def test_tokenizer_loads_and_repo_code_does_not_run(self, tmp_path):
        from transformers import AutoTokenizer

        from applerum.engine.model_load_utils import _backport_tokenizer_config

        self._write_repo(
            tmp_path,
            {
                **_TINY_CONFIG,
                "auto_map": {"AutoConfig": "configuration_gigachat4.GigaChat4Config"},
            },
        )
        tokenizer_config = _backport_tokenizer_config(tmp_path)
        assert tokenizer_config is not None
        assert tokenizer_config["trust_remote_code"] is False

        tokenizer = AutoTokenizer.from_pretrained(str(tmp_path), **tokenizer_config)
        assert tokenizer.convert_tokens_to_ids("hi") == 2
        assert not (tmp_path / "EXECUTED").exists()

    def test_other_architectures_keep_the_default(self, tmp_path):
        from applerum.engine.model_load_utils import _backport_tokenizer_config

        self._write_repo(
            tmp_path,
            {
                "model_type": "qwen3",
                "auto_map": {"AutoConfig": "configuration_gigachat4.GigaChat4Config"},
            },
        )
        assert _backport_tokenizer_config(tmp_path) is None

    def test_backport_without_auto_map_keeps_the_default(self, tmp_path):
        from applerum.engine.model_load_utils import _backport_tokenizer_config

        self._write_repo(tmp_path, dict(_TINY_CONFIG))
        assert _backport_tokenizer_config(tmp_path) is None

    def test_loader_applies_it(self, tmp_path, monkeypatch):
        from applerum.engine import model_load_utils

        self._write_repo(
            tmp_path,
            {
                **_TINY_CONFIG,
                "auto_map": {"AutoConfig": "configuration_gigachat4.GigaChat4Config"},
            },
        )
        seen = {}

        class _FakeMlxLm:
            @staticmethod
            def load(path, **kwargs):
                seen.update(kwargs)
                return object(), object()

        monkeypatch.setattr(
            model_load_utils, "_ensure_tokenizer_eos_in_stops", lambda tok: None
        )
        monkeypatch.setattr(
            model_load_utils, "_materialize_module_buffers", lambda model: None
        )
        model_load_utils._load_with_model_type_fallback(_FakeMlxLm, tmp_path)
        assert seen["tokenizer_config"]["trust_remote_code"] is False
        assert "config" in seen["tokenizer_config"]

        # A caller's own tokenizer_config keeps its other keys, but can't
        # switch repo code back on.
        seen.clear()
        model_load_utils._load_with_model_type_fallback(
            _FakeMlxLm,
            tmp_path,
            tokenizer_config={"trust_remote_code": True, "use_fast": True},
        )
        assert seen["tokenizer_config"]["trust_remote_code"] is False
        assert "config" in seen["tokenizer_config"]
        assert seen["tokenizer_config"]["use_fast"] is True


class TestCheckpointPersistence:
    def test_layout_takes_the_checkpoint_path(self, model):
        from applerum.engine.cache_capabilities import (
            _cache_supports_checkpoint_persistence,
            _cache_supports_persistence,
            _cache_supports_trim,
        )

        cache = model.make_cache()
        assert _cache_supports_checkpoint_persistence(cache)
        # Not the flat path: the Gated DeltaNet state can't be trimmed back.
        assert not _cache_supports_trim(cache)
        assert not _cache_supports_persistence(cache)

    def test_cachelist_with_an_unknown_member_is_refused(self):
        from mlx_lm.models.cache import CacheList, KVCache

        from applerum.engine.cache_capabilities import (
            _cache_supports_checkpoint_persistence,
        )

        class MysteryCache(KVCache):
            pass

        assert not _cache_supports_checkpoint_persistence(
            [CacheList(KVCache(), MysteryCache())]
        )
        assert _cache_supports_checkpoint_persistence([CacheList(KVCache(), KVCache())])

    def test_resumed_snapshot_matches_one_forward(self, model):
        from applerum.engine.prompt_cache.checkpoint import (
            snapshot_cache_for_persistence,
        )

        toks = _tokens(40)
        full = model(toks, cache=model.make_cache())

        cache = model.make_cache()
        model(toks[:, :24], cache=cache)
        snapshot = snapshot_cache_for_persistence(cache, eager_eval=True)
        # The live cache moves on; the snapshot must not move with it.
        model(toks[:, 24:], cache=cache)

        for _ in range(2):  # a stored snapshot is resumed more than once
            resumed = snapshot_cache_for_persistence(snapshot, eager_eval=True)
            tail = model(toks[:, 24:], cache=resumed)
            assert mx.allclose(full[:, 24:], tail, atol=1e-4).item()

    def test_layout_survives_the_disk_round_trip(self, model, tmp_path):
        """Disk spill writes with mlx-lm's ``save_prompt_cache``. A
        ``CacheList`` (and the indexer's zero-width values) must come back
        as the same state, or a spilled checkpoint could not be read."""
        from mlx_lm.models.cache import load_prompt_cache, save_prompt_cache

        from applerum.engine.cache_capabilities import _is_serializable_cache

        toks = _tokens(40)
        full = model(toks, cache=model.make_cache())
        cache = model.make_cache()
        model(toks[:, :24], cache=cache)
        assert _is_serializable_cache(cache)

        path = str(tmp_path / "cache.safetensors")
        save_prompt_cache(path, cache)
        loaded = load_prompt_cache(path)
        assert [type(c).__name__ for c in loaded] == [type(c).__name__ for c in cache]
        tail = model(toks[:, 24:], cache=loaded)
        assert mx.allclose(full[:, 24:], tail, atol=1e-4).item()

    def test_snapshot_pins_the_members_of_a_cachelist(self, model):
        from applerum.engine.prompt_cache.checkpoint import (
            snapshot_cache_for_persistence,
        )

        cache = model.make_cache()
        model(_tokens(24), cache=cache)
        snapshot = snapshot_cache_for_persistence(cache, eager_eval=True)
        for layer in snapshot:
            if type(layer).__name__ != "CacheList":
                continue
            for member in layer.caches:
                # Trimmed to the offset, so ``.state`` returns the buffers
                # themselves instead of building a slice on each access.
                assert member.keys.shape[2] == member.offset == 24
                assert member.state[0] is member.keys

    def test_snapshot_resumes_on_another_thread(self):
        """Snapshot on one thread, continue on another, on the default
        device: a lazy leaf bound to the first thread's stream would raise
        ``There is no Stream`` here (mlx thread-local streams, #499)."""
        from applerum.engine.prompt_cache.checkpoint import (
            snapshot_cache_for_persistence,
        )

        out: dict = {}

        def build():
            try:
                with mx.stream(mx.default_device()):
                    model = _tiny_model()
                    toks = _tokens(40)
                    cache = model.make_cache()
                    model(toks[:, :24], cache=cache)
                    out["snapshot"] = snapshot_cache_for_persistence(
                        cache, eager_eval=True
                    )
                    out["model"], out["toks"] = model, toks
            except Exception as exc:  # pragma: no cover - surfaced below
                out["error"] = exc

        def resume():
            try:
                with mx.stream(mx.default_device()):
                    cache = snapshot_cache_for_persistence(
                        out["snapshot"], eager_eval=True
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
        assert out["shape"] == (1, 16, _TINY_CONFIG["vocab_size"])
