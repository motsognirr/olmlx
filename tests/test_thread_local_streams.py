"""Semantics gates for mlx >= 0.31.2 thread-local streams (#499).

These tests pin the exact behaviors the sync-in-worker migration relies on:

1. ``mx.new_thread_local_stream`` exists and its proxy is usable from any
   thread (resolving to that thread's own underlying stream).
2. mlx-lm's and mlx-vlm's module-level ``generation_stream`` are such
   proxies (mlx-lm >= 0.31.3 / mlx-vlm >= 0.5.0).
3. A *plain* stream created on one thread still cannot be adopted by
   another thread. This constraint is why the checkpoint-prefill drive had
   to move into the generation worker thread — if this test ever FAILS
   (adoption becomes legal), that design constraint may have been lifted;
   revisit before deleting the test.
4. Materialized arrays may cross threads and feed ops built on the
   consuming thread.

Metal-gated: stream-thread affinity is enforced by the Metal backend; the
CPU backend used under APPLERUM_TESTS_CPU_DEVICE=1 does not exercise it.
"""

import threading

import mlx.core as mx
import pytest


def _run_in_thread(fn):
    """Run fn() on a fresh thread; return {'value': ...} or {'error': exc}."""
    result: dict = {}

    def _target():
        try:
            result["value"] = fn()
        except Exception as exc:  # noqa: BLE001 — the exception IS the result
            result["error"] = exc

    t = threading.Thread(target=_target)
    t.start()
    t.join(timeout=30)
    assert not t.is_alive(), "worker thread hung"
    return result


@pytest.mark.usefixtures("metal_default_device")
class TestThreadLocalStreamSemantics:
    def test_new_thread_local_stream_api_exists(self):
        assert hasattr(mx, "new_thread_local_stream"), (
            "mx.new_thread_local_stream missing — mlx < 0.31.2?"
        )

    def test_proxy_usable_from_worker_thread(self):
        proxy = mx.new_thread_local_stream(mx.default_device())

        def work():
            with mx.stream(proxy):
                x = mx.ones((32, 32))
                y = x @ x
                mx.eval(y)
            mx.synchronize(proxy)
            return float(y[0, 0].item())

        res = _run_in_thread(work)
        assert res.get("error") is None, f"worker failed: {res.get('error')!r}"
        assert res["value"] == 32.0

    def test_mlx_lm_generation_stream_usable_from_worker(self):
        from mlx_lm.generate import generation_stream

        def work():
            with mx.stream(generation_stream):
                x = mx.ones((8, 8))
                mx.eval(x @ x)
            mx.synchronize(generation_stream)
            return True

        res = _run_in_thread(work)
        assert res.get("error") is None, (
            f"mlx-lm generation_stream not worker-usable: {res.get('error')!r} "
            "— mlx-lm < 0.31.3 (module-level plain stream)?"
        )

    def test_mlx_vlm_generation_stream_usable_from_worker(self):
        from mlx_vlm.generate import generation_stream

        def work():
            with mx.stream(generation_stream):
                x = mx.ones((8, 8))
                mx.eval(x @ x)
            mx.synchronize(generation_stream)
            return True

        res = _run_in_thread(work)
        assert res.get("error") is None, (
            f"mlx-vlm generation_stream not worker-usable: {res.get('error')!r} "
            "— mlx-vlm < 0.5.0 (module-level plain stream)?"
        )

    def test_foreign_plain_stream_rejected_in_worker(self):
        s = mx.new_stream(mx.default_device())  # plain, owned by this thread

        def work():
            with mx.stream(s):
                mx.eval(mx.ones((4, 4)) * 2)
            return True

        res = _run_in_thread(work)
        assert res.get("error") is not None, (
            "a plain stream was adopted by a foreign thread — mlx may have "
            "made streams thread-portable; the deferred-drive design "
            "constraint (#499) may be liftable. Investigate before deleting."
        )

    def test_materialized_arrays_cross_threads(self):
        x = mx.random.normal((64, 64))
        mx.eval(x)  # materialize on this thread

        def work():
            y = x @ x  # new op on the worker, consuming materialized input
            mx.eval(y)
            return float(y.sum().item())

        res = _run_in_thread(work)
        assert res.get("error") is None, f"worker failed: {res.get('error')!r}"


def _yarn_rope_model():
    """A minimal module tree carrying a scaled-RoPE ``_freqs`` buffer.

    Mirrors mlx-lm's ``Qwen3_5``/``Qwen3Next`` attention layout: each attention
    submodule owns a ``YarnRoPE`` whose ``self._freqs`` is a *lazy* array built
    in ``__init__`` (no ``with mx.stream``), bound to the constructing thread's
    default stream. Because the key is underscore-prefixed, it is NOT part of
    ``nn.Module.parameters()`` — so mlx-lm's load-time ``mx.eval(parameters())``
    never materializes it.
    """
    import mlx.nn as nn
    from mlx_lm.models.rope_utils import YarnRoPE

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.rope = YarnRoPE(
                dims=32,
                max_position_embeddings=1048576,
                scaling_factor=4.0,
                original_max_position_embeddings=262144,
            )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Attn(), Attn()]

    return Model()


def _rope_forward_on_worker(model):
    """Run ``model.layers[0].rope`` on a fresh thread; return _run_in_thread result."""

    def work():
        x = mx.random.normal((1, 4, 8, 32))
        mx.eval(model.layers[0].rope(x))
        return True

    return _run_in_thread(work)


@pytest.mark.usefixtures("metal_default_device")
class TestScaledRopeBufferMaterialization:
    """Regression gate for the Yarn/longrope ``_freqs`` cross-thread crash.

    A 1M-context model (e.g. Qwen3.5 hybrid ``empero-ai/Qwythos-9B``) uses a
    scaled RoPE whose ``_freqs`` buffer is not reached by
    ``mx.eval(model.parameters())``. Loaded on one worker thread and generated
    on another, the first forward eval raised "There is no Stream(gpu, 0) in
    current thread". ``_materialize_module_buffers`` closes that gap by eager-
    evaluating the non-parameter buffers on the load thread.
    """

    def test_lazy_rope_freqs_crashes_cross_thread_without_fix(self):
        # Negative control: reproduces the reported crash. Locks in the fact
        # that mx.eval(parameters()) is insufficient, so a future refactor that
        # drops _materialize_module_buffers can't silently pass.
        model = _yarn_rope_model()
        mx.eval(model.parameters())  # mimic mlx-lm load (misses _freqs)

        res = _rope_forward_on_worker(model)
        assert res.get("error") is not None, (
            "expected the load-thread-bound lazy _freqs to crash on the worker "
            "thread — if this passes, scaled-RoPE buffers no longer stay lazy "
            "and the fix may be unnecessary"
        )
        assert "Stream" in str(res["error"])

    def test_materialize_module_buffers_fixes_cross_thread(self):
        from applerum.engine.model_manager import _materialize_module_buffers

        model = _yarn_rope_model()
        mx.eval(model.parameters())
        _materialize_module_buffers(model)  # the fix, on the load thread

        res = _rope_forward_on_worker(model)
        assert res.get("error") is None, (
            f"scaled-RoPE _freqs not materialized cross-thread: {res.get('error')!r}"
        )
        assert res["value"] is True


@pytest.mark.usefixtures("metal_default_device")
class TestScaledRopeBufferMaterializationWiring:
    """The three loader chokepoints materialize buffers on the load thread.

    Text goes through ``_load_with_model_type_fallback``; every mlx-vlm load
    (main VLM, lm-then-vlm fallback, flash / flash-MoE VLM fallback) through
    ``load_vlm``; the flash dense path through
    ``load_model_with_strict_fallback``. Each is monkeypatched to return a
    scaled-RoPE model so the wiring is exercised without a real model load.
    """

    def test_load_vlm_materializes_buffers(self, monkeypatch):
        import mlx_vlm

        from applerum.engine.vlm_load import load_vlm

        model = _yarn_rope_model()
        mx.eval(model.parameters())  # load-time param eval (misses _freqs)
        monkeypatch.setattr(mlx_vlm, "load", lambda *a, **k: (model, object()))

        out_model, _ = load_vlm("fake/path", lazy=True)
        assert out_model is model
        res = _rope_forward_on_worker(out_model)
        assert res.get("error") is None, (
            f"load_vlm left scaled-RoPE _freqs lazy: {res.get('error')!r}"
        )

    def test_strict_fallback_materializes_buffers(self, monkeypatch):
        import mlx_lm

        from applerum.engine.flash.prepare import load_model_with_strict_fallback

        model = _yarn_rope_model()
        mx.eval(model.parameters())
        monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (model, object()))

        out_model, _ = load_model_with_strict_fallback("fake/path", lazy=False)
        assert out_model is model
        res = _rope_forward_on_worker(out_model)
        assert res.get("error") is None, (
            f"strict-fallback load left scaled-RoPE _freqs lazy: {res.get('error')!r}"
        )

    def test_text_fallback_materializes_buffers(self, monkeypatch):
        import mlx_lm

        from applerum.engine import model_load_utils

        model = _yarn_rope_model()
        mx.eval(model.parameters())
        monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (model, object()))
        monkeypatch.setattr(
            model_load_utils, "_ensure_tokenizer_eos_in_stops", lambda tok: None
        )

        out_model, _ = model_load_utils._load_with_model_type_fallback(
            mlx_lm, "/nonexistent/fake/path"
        )
        assert out_model is model
        res = _rope_forward_on_worker(out_model)
        assert res.get("error") is None, (
            f"text load left scaled-RoPE _freqs lazy: {res.get('error')!r}"
        )

    def test_gemma4_unified_text_materializes_buffers(self, monkeypatch):
        # mlx-community gemma4_unified checkpoints (gemma-4-12B-it-4bit) take an
        # early-return branch of _load_with_model_type_fallback. Their
        # full-attention layers use ProportionalRoPE, whose lazy ``_freqs``
        # crashed the first forward with "There is no Stream(gpu, 0) in
        # current thread" when the branch skipped buffer materialization.
        import mlx_lm

        from applerum.engine import model_load_utils

        model = _yarn_rope_model()
        mx.eval(model.parameters())
        monkeypatch.setattr(
            model_load_utils,
            "_maybe_load_gemma4_unified_text",
            lambda path: (model, object()),
        )

        out_model, _ = model_load_utils._load_with_model_type_fallback(
            mlx_lm, "/nonexistent/fake/path"
        )
        assert out_model is model
        res = _rope_forward_on_worker(out_model)
        assert res.get("error") is None, (
            f"gemma4_unified load left scaled-RoPE _freqs lazy: {res.get('error')!r}"
        )


def _whisper_buffer_model():
    """A minimal module tree carrying mlx_whisper's two lazy underscore buffers.

    Mirrors ``mlx_whisper.whisper``: ``AudioEncoder.__init__`` sets
    ``self._positional_embedding = sinusoids(...).astype(dtype)`` and
    ``TextDecoder.__init__`` sets ``self._mask =
    create_additive_causal_mask(...).astype(dtype)`` — both *lazy* arrays built
    in ``__init__`` and stored under underscore keys, so they are NOT part of
    ``nn.Module.parameters()``. ``mlx_whisper.load_models.load_model``'s
    ``mx.eval(model.parameters())`` therefore never materializes them, leaving
    them bound to the load thread's stream.
    """
    import mlx.nn as nn
    from mlx_whisper.whisper import sinusoids

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Linear(8, 8, bias=False)  # a real parameter
            self._positional_embedding = sinusoids(16, 8).astype(mx.float16)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self._mask = nn.MultiHeadAttention.create_additive_causal_mask(16).astype(
                mx.float16
            )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder()
            self.decoder = Decoder()

    return Model()


def _whisper_buffers_on_worker(model):
    """Consume both underscore buffers via new ops on a fresh thread."""

    def work():
        mx.eval(model.encoder._positional_embedding + 0.0)
        mx.eval(model.decoder._mask + 0.0)
        return True

    return _run_in_thread(work)


@pytest.mark.usefixtures("metal_default_device")
class TestWhisperBufferMaterialization:
    """Regression gate for the whisper cross-thread crash (issue #651).

    ``mlx_whisper.load_models.load_model`` runs ``mx.eval(model.parameters())``,
    which skips the underscore-keyed ``_positional_embedding`` / ``_mask``
    buffers. Loaded on one ``asyncio.to_thread`` pool thread and run on another
    (whisper *load* vs. *transcribe* land on different pool threads once prior
    traffic has rotated the executor), the first forward that evaluates them
    raised the uncatchable ``libc++abi ... There is no Stream(gpu, N) in current
    thread`` process abort. Same class as the scaled-RoPE ``_freqs`` gap.
    """

    def test_whisper_lazy_buffers_crash_cross_thread_without_fix(self):
        # Negative control: reproduces the reported crash so a future refactor
        # that drops _materialize_module_buffers on the whisper path can't
        # silently pass. Mirrors the scaled-RoPE negative control.
        model = _whisper_buffer_model()
        mx.eval(model.parameters())  # mimic mlx_whisper.load_model (misses them)

        res = _whisper_buffers_on_worker(model)
        assert res.get("error") is not None, (
            "expected the load-thread-bound lazy whisper buffers to crash on the "
            "worker thread — if this passes, mlx_whisper's _positional_embedding/"
            "_mask no longer stay lazy and the fix may be unnecessary"
        )
        assert "Stream" in str(res["error"])

    def test_materialize_module_buffers_fixes_whisper(self):
        from applerum.engine.model_manager import _materialize_module_buffers

        model = _whisper_buffer_model()
        mx.eval(model.parameters())
        _materialize_module_buffers(model)  # the fix, on the load thread

        res = _whisper_buffers_on_worker(model)
        assert res.get("error") is None, (
            f"whisper buffers not materialized cross-thread: {res.get('error')!r}"
        )
        assert res["value"] is True


@pytest.mark.usefixtures("metal_default_device")
class TestWhisperTtsLoaderWiring:
    """The whisper and TTS loader chokepoints materialize buffers at load.

    ``ModelManager._load_model_whisper`` (whisper STT) and ``_load_model_tts``
    (Kokoro etc.) both return a model whose non-parameter buffers must be
    materialized on the load thread — otherwise a cross-thread forward aborts
    the process. Each underlying loader is monkeypatched to return a model with
    lazy underscore buffers so the wiring is exercised without a real load.
    """

    def test_load_model_whisper_materializes_buffers(self, monkeypatch):
        import mlx_whisper.load_models as whisper_loader

        from applerum.engine.model_manager import ModelManager

        model = _whisper_buffer_model()
        mx.eval(model.parameters())  # load-time param eval (misses the buffers)
        monkeypatch.setattr(whisper_loader, "load_model", lambda *a, **k: model)

        out_model, tokenizer, is_vlm, _caps, decoder = ModelManager._load_model_whisper(
            "fake/path"
        )
        assert out_model is model
        assert tokenizer is None and is_vlm is False and decoder is None
        res = _whisper_buffers_on_worker(out_model)
        assert res.get("error") is None, (
            f"_load_model_whisper left buffers lazy: {res.get('error')!r}"
        )

    def test_load_model_tts_materializes_buffers(self, monkeypatch):
        tts_utils = pytest.importorskip("mlx_audio.tts.utils")

        from applerum.engine.model_manager import ModelManager

        model = _whisper_buffer_model()  # stands in for a TTS model w/ lazy bufs
        mx.eval(model.parameters())
        monkeypatch.setattr(tts_utils, "load_model", lambda *a, **k: model)

        # _load_model_tts ignores self; a bare instance avoids full construction.
        mgr = ModelManager.__new__(ModelManager)
        out_model, tokenizer, is_vlm, _caps, decoder = mgr._load_model_tts(
            "fake/hf", "fake/path"
        )
        assert out_model is model
        assert tokenizer is None and is_vlm is False and decoder is None
        res = _whisper_buffers_on_worker(out_model)
        assert res.get("error") is None, (
            f"_load_model_tts left buffers lazy: {res.get('error')!r}"
        )


# ---------------------------------------------------------------------------
# Speculative draft loaders (dflash / eagle) — draft weights must be
# materialized on the load thread
# ---------------------------------------------------------------------------


_TINY_DRAFT_DIMS = {
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "intermediate_size": 16,
    "vocab_size": 32,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 2048,
    # Deliberately yarn, not the default RoPE: ``initialize_rope`` only builds
    # a scaled variant (here ``YarnRoPE``) when a ``scaling_config`` is
    # present, and only those variants precompute a lazy ``_freqs`` under an
    # underscore key that ``parameters()`` skips. Without this the wiring
    # tests below are satisfied by ``mx.eval(parameters())`` alone and the
    # ``_materialize_module_buffers`` half of ``_materialize_draft_model``
    # goes untested. Both loaders read ``rope_scaling`` off the top-level
    # draft config and pass it to ``initialize_rope``.
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 1024,
    },
}


def _spec_target(vocab_size=32, hidden_size=8, num_layers=2):
    """Minimal mlx-lm-shaped target for the dflash/eagle decoders.

    Mirrors ``tests/test_dflash.py``'s ``_Target`` (``.model.layers``,
    ``.model.embed_tokens``, ``.lm_head``) plus an ``args`` namespace so the
    loaders' vocab/hidden compatibility probes resolve.
    """
    from types import SimpleNamespace

    import mlx.nn as nn

    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = 1
            self.n_kv_heads = 1
            self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def __call__(self, x, mask=None, cache=None):
            if cache is not None:
                k = v = x.reshape(x.shape[0], 1, -1, x.shape[-1])
                cache.update_and_fetch(k, v)
            return self.proj(x)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _Attn()

        def __call__(self, x, mask=None, cache=None):
            return x + self.self_attn(x, mask=mask, cache=cache)

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.layers = [_Layer() for _ in range(num_layers)]
            self.norm = nn.RMSNorm(hidden_size)

    class _Target(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.args = SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size)

        @property
        def layers(self):
            return self.model.layers

        def __call__(self, input_ids, cache=None):
            h = self.model.embed_tokens(input_ids)
            for i, layer in enumerate(self.model.layers):
                h = layer(h, cache=cache[i] if cache is not None else None)
            return self.lm_head(self.model.norm(h))

    target = _Target()
    mx.eval(target.parameters())
    return target


def _write_draft_dir(tmp_path, donor, config: dict):
    """Save *donor*'s parameters + *config* as an on-disk draft checkpoint."""
    import json

    from mlx.utils import tree_flatten

    mx.eval(donor.parameters())
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(donor.parameters()))
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def _underscore_array_leaves(model):
    """Collect the model's underscore-keyed ``mx.array`` leaves.

    A probe, not a reimplementation of ``_materialize_module_buffers``: these
    are exactly the buffers ``parameters()`` skips (``nn.Module`` is a
    ``dict``, so attributes live in ``.items()``), so evaling *only* the
    parameters can never reach them. The scaled-RoPE ``_freqs`` built from
    ``_TINY_DRAFT_DIMS["rope_scaling"]`` lands here.
    """
    leaves = []
    for _, module in model.named_modules():
        for key, value in module.items():
            if key.startswith("_") and isinstance(value, mx.array):
                leaves.append(value)
    return leaves


def _eval_draft_on_worker(decoder):
    """Eval the decoder's draft parameters *and* buffers from a fresh thread.

    Both halves matter: ``parameters()`` covers the ``load_weights`` result
    (the reported dflash crash), the underscore leaves cover the lazy
    scaled-RoPE ``_freqs`` that ``parameters()`` traversal misses. Production
    pulls both on the first draft forward.
    """
    draft = decoder._draft
    buffers = _underscore_array_leaves(draft)
    assert buffers, (
        "no underscore-keyed array buffers on the draft — expected a scaled "
        "RoPE _freqs from _TINY_DRAFT_DIMS['rope_scaling']; without one this "
        "test cannot gate the _materialize_module_buffers half of the fix"
    )

    def work():
        mx.eval(draft.parameters())
        mx.eval(buffers)
        return True

    return _run_in_thread(work)


@pytest.mark.usefixtures("metal_default_device")
class TestSpecDraftWeightMaterialization:
    """dflash/eagle draft weights must be materialized on the load thread.

    ``_load_dflash_decoder`` / ``_load_eagle_decoder`` load draft weights via
    ``mx.load`` + ``load_weights`` with no eval at all — every draft weight
    stays a lazy load op bound to the load thread's CPU stream. DFlash prefill
    only runs the *target*, so the first eval that pulls the draft weights is
    ``mx.eval(draft_tokens_arr)`` inside ``step()`` — on the generation worker
    thread, raising "There is no Stream(cpu, N) in current thread". Same
    mechanism as the flash-MoE wrapper param gap; classic drafts dodge it by
    routing through ``_load_with_model_type_fallback``.
    """

    def test_unevaled_loaded_weights_crash_cross_thread_without_fix(self, tmp_path):
        # Negative control: locks in that mx.load-derived weights that are
        # never eval'd stay bound to the loading thread, so a future refactor
        # that drops the loader-side eval can't silently pass.
        import mlx.nn as nn

        from mlx.utils import tree_flatten

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(8, 8, bias=False)

        donor = Tiny()
        mx.eval(donor.parameters())
        wf = tmp_path / "model.safetensors"
        mx.save_safetensors(str(wf), dict(tree_flatten(donor.parameters())))

        model = Tiny()
        model.load_weights(list(mx.load(str(wf)).items()))  # lazy, never eval'd

        res = _run_in_thread(lambda: (mx.eval(model.parameters()), True)[1])
        assert res.get("error") is not None, (
            "expected the load-thread-bound lazy weights to crash on the "
            "worker thread — if this passes, mx.load results no longer stay "
            "lazy and the loader-side eval may be unnecessary"
        )
        assert "Stream" in str(res["error"])

    def test_load_dflash_decoder_materializes_draft_weights(self, tmp_path):
        from applerum.engine.dflash.draft_model import DFlashDraftModel, DraftConfig
        from applerum.engine.registry import SpeculativeConfig
        from applerum.engine.speculative_loaders import SpeculativeLoaderMixin

        donor = DFlashDraftModel(
            DraftConfig(
                **_TINY_DRAFT_DIMS,
                block_size=4,
                num_target_layers=1,
                target_layer_ids=[0],
                mask_token_id=0,
            )
        )
        draft_dir = _write_draft_dir(
            tmp_path,
            donor,
            {
                **_TINY_DRAFT_DIMS,
                "block_size": 4,
                "dflash_config": {
                    "target_layer_ids": [0],
                    "mask_token_id": 0,
                    "dflash_attention_version": 2,
                },
            },
        )

        class _Mgr(SpeculativeLoaderMixin):
            store = None

        decoder = _Mgr()._load_dflash_decoder(
            _spec_target(),
            SpeculativeConfig(
                enabled=True,
                draft_model=str(draft_dir),
                num_tokens=None,
                strategy="dflash",
            ),
        )
        res = _eval_draft_on_worker(decoder)
        assert res.get("error") is None, (
            f"_load_dflash_decoder left draft weights lazy: {res.get('error')!r}"
        )

    def test_load_eagle_decoder_materializes_draft_weights(self, tmp_path):
        from applerum.engine.eagle.draft_model import EagleConfig, EagleDraftModel
        from applerum.engine.registry import SpeculativeConfig
        from applerum.engine.speculative_loaders import SpeculativeLoaderMixin

        donor = EagleDraftModel(EagleConfig(**_TINY_DRAFT_DIMS, block_size=4))
        draft_dir = _write_draft_dir(
            tmp_path,
            donor,
            {
                **_TINY_DRAFT_DIMS,
                "eagle_config": {"block_size": 4, "target_layer_id": 1},
            },
        )

        class _Mgr(SpeculativeLoaderMixin):
            store = None

        decoder = _Mgr()._load_eagle_decoder(
            _spec_target(),
            SpeculativeConfig(
                enabled=True,
                draft_model=str(draft_dir),
                num_tokens=None,
                strategy="eagle",
            ),
        )
        res = _eval_draft_on_worker(decoder)
        assert res.get("error") is None, (
            f"_load_eagle_decoder left draft weights lazy: {res.get('error')!r}"
        )


# ---------------------------------------------------------------------------
# mflux image models (#723) — weights + buffers materialized on the load thread
# ---------------------------------------------------------------------------


def _image_model_class(weights_file):
    """An mflux-shaped model: ``QwenImage21``'s annotated non-underscore
    ``vae``/``transformer``/``text_encoder`` submodules, weights applied via
    ``load_weights`` from ``mx.load`` with no eval (as mflux's WeightApplier
    does), plus a lazy underscore buffer like a precomputed RoPE table."""
    import mlx.nn as nn

    class _Part(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

    class _Transformer(_Part):
        def __init__(self):
            super().__init__()
            self._pos_freqs = mx.arange(16).astype(mx.float16) * 0.5  # lazy

    class FakeQwenImage21(nn.Module):
        def __init__(self, quantize=None, model_path=None, model_config=None):
            super().__init__()
            self.vae = _Part()
            self.transformer = _Transformer()
            self.text_encoder = _Part()
            if weights_file is not None:
                self.load_weights(list(mx.load(str(weights_file)).items()))

    return FakeQwenImage21


def _write_image_weights(tmp_path):
    from mlx.utils import tree_flatten

    donor = _image_model_class(None)()
    mx.eval(donor.parameters())
    wf = tmp_path / "image.safetensors"
    mx.save_safetensors(str(wf), dict(tree_flatten(donor.parameters())))
    return wf


def _eval_image_model_on_worker(model):
    buffers = _underscore_array_leaves(model)
    assert buffers, "fake image model lost its underscore buffer"

    def work():
        mx.eval(model.parameters())
        mx.eval([b + 0 for b in buffers])
        return True

    return _run_in_thread(work)


@pytest.mark.usefixtures("metal_default_device")
class TestImageModelMaterialization:
    """mflux applies weights with no eval, and was developed as a
    single-threaded CLI where load and forward share a thread — so a
    load-thread-bound lazy weight is masked upstream. applerum loads on one
    ``asyncio.to_thread`` worker and generates on another."""

    def test_unmaterialized_image_model_crashes_cross_thread(self, tmp_path):
        # Negative control: without the loader-side eval the first
        # cross-thread eval of the image model fails.
        model = _image_model_class(_write_image_weights(tmp_path))()
        res = _eval_image_model_on_worker(model)
        assert res.get("error") is not None, (
            "expected lazy image-model weights to be load-thread-bound — if "
            "this passes, _materialize_image_model may be unnecessary"
        )
        assert "Stream" in str(res["error"])

    def test_load_model_image_materializes(self, tmp_path, monkeypatch):
        from applerum.engine.model_manager import ModelManager
        from tests.test_images_load import _stub_mflux

        cls = _image_model_class(_write_image_weights(tmp_path))
        _stub_mflux(monkeypatch, qwen21_cls=cls)
        mgr = ModelManager.__new__(ModelManager)
        model, *_ = mgr._load_model_image("Qwen/Qwen-Image-2.1", None, str(tmp_path))
        res = _eval_image_model_on_worker(model)
        assert res.get("error") is None, (
            f"_load_model_image left weights/buffers lazy: {res.get('error')!r}"
        )


def _hqq_quantize_on_thread(quantize):
    """Build + quantize a tiny Linear model on one worker thread (the load
    thread), returning the model for use from another thread."""
    import mlx.nn as nn

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(128, 128)

        def __call__(self, x):
            return self.l(x)

    def _load():
        m = _M()
        mx.eval(m.parameters())
        quantize(m)
        return m

    res = _run_in_thread(_load)
    assert res.get("error") is None, res.get("error")
    return res["value"]


@pytest.mark.usefixtures("metal_default_device")
class TestHqqWeightMaterialization:
    """#757: ``HQQLinear`` keeps its packed weight/scales/biases under
    underscore keys, so ``mx.eval(target.parameters())`` evaluates nothing —
    the quantized weights stay lazy and bound to the load thread, and the
    first forward on the generation thread raises ``no Stream``."""

    @staticmethod
    def _forward_on_worker(model):
        return _run_in_thread(lambda: mx.eval(model(mx.ones((1, 128)))))

    def test_lazy_hqq_linear_crashes_cross_thread(self):
        # Negative control: an HQQLinear built from lazy buffers is invisible
        # to ``parameters()``, so a parameters() eval leaves it load-bound.
        import mlx.nn as nn

        from applerum.engine.hqq.quantize import HQQLinear

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                w = mx.ones((128, 128)) * 0.5
                q, s, b = mx.quantize(w, group_size=64, bits=4)
                self.l = HQQLinear(q, s, b, None, group_size=64, bits=4)

            def __call__(self, x):
                return self.l(x)

        def _load():
            m = _M()
            mx.eval(m.parameters())
            return m

        res = _run_in_thread(_load)
        assert res.get("error") is None, res.get("error")
        res = self._forward_on_worker(res["value"])
        assert res.get("error") is not None, (
            "expected lazy HQQ buffers to be load-thread-bound — if this "
            "passes, the HQQ materialization may be unnecessary"
        )
        assert "Stream" in str(res["error"])

    def test_quantize_model_materializes(self):
        from applerum.engine.hqq.quantize import HQQConfig, quantize_model

        model = _hqq_quantize_on_thread(
            lambda m: quantize_model(m, HQQConfig(bits=4, group_size=64))
        )
        res = self._forward_on_worker(model)
        assert res.get("error") is None, (
            f"quantize_model left HQQ buffers lazy: {res.get('error')!r}"
        )

    def test_quantize_model_materializes_lazy_bias(self):
        from applerum.engine.hqq.quantize import HQQConfig, quantize_model

        def _quantize(m):
            m.l.bias = m.l.bias + 1  # lazy, bound to the load thread
            quantize_model(m, HQQConfig(bits=4, group_size=64))

        res = self._forward_on_worker(_hqq_quantize_on_thread(_quantize))
        assert res.get("error") is None, (
            f"quantize_model left a lazy bias load-bound: {res.get('error')!r}"
        )

    def test_maybe_quantize_model_materializes(self):
        from applerum.engine.model_manager import ModelManager

        model = _hqq_quantize_on_thread(
            lambda m: ModelManager._maybe_quantize_model(m, False, "hqq:4", "x/y")
        )
        res = self._forward_on_worker(model)
        assert res.get("error") is None, (
            f"_maybe_quantize_model left HQQ weights lazy: {res.get('error')!r}"
        )


def _filled_kv_layer(n_tokens: int = 3):
    from mlx_lm.models.cache import KVCache

    layer = KVCache()
    layer.update_and_fetch(
        mx.ones((1, 2, n_tokens, 4), dtype=mx.float16),
        mx.zeros((1, 2, n_tokens, 4), dtype=mx.float16),
    )
    mx.eval(layer.state)
    return layer


def _extend_cache_on_worker(cache):
    """Resume a restored cache on a fresh (generation) thread — the first
    ``update_and_fetch`` + eval that a forward would do."""

    def _work():
        for layer in cache:
            k, v = layer.update_and_fetch(
                mx.ones((1, 2, 1, 4), dtype=mx.float16),
                mx.ones((1, 2, 1, 4), dtype=mx.float16),
            )
            mx.eval(k, v)
        return True

    return _run_in_thread(_work)


@pytest.mark.usefixtures("metal_default_device")
class TestDiskRestoredPromptCacheMaterialization:
    """#757: ``load_prompt_cache`` (``mx.load`` + ``from_state``) runs on an
    ``asyncio.to_thread`` pool thread with no eval, so the restored cache
    holds lazy load ops bound to that thread's stream. The first forward on
    the generation thread then raises ``no Stream`` — after the disk file was
    already unlinked, so the cache is lost and the request fails."""

    async def test_text_store_async_get_restores_materialized(self, tmp_path):
        from applerum.engine.prompt_cache.state import CachedPromptState
        from applerum.engine.prompt_cache.store import PromptCacheStore

        store = PromptCacheStore(max_slots=1, disk_path=tmp_path, model_name="m")
        await store.async_set(
            "a", CachedPromptState(tokens=[1, 2, 3], cache=[_filled_kv_layer()])
        )
        await store.async_set(
            "b", CachedPromptState(tokens=[4, 5, 6], cache=[_filled_kv_layer()])
        )  # spills "a"
        restored = await store.async_get("a")
        assert restored is not None
        res = _extend_cache_on_worker(restored.cache)
        assert res.get("error") is None, (
            f"disk-restored cache left lazy: {res.get('error')!r}"
        )

    async def test_text_store_async_take_restores_materialized(self, tmp_path):
        from applerum.engine.prompt_cache.state import CachedPromptState
        from applerum.engine.prompt_cache.store import PromptCacheStore

        store = PromptCacheStore(max_slots=1, disk_path=tmp_path, model_name="m")
        await store.async_set(
            "a", CachedPromptState(tokens=[1, 2, 3], cache=[_filled_kv_layer()])
        )
        await store.async_set(
            "b", CachedPromptState(tokens=[4, 5, 6], cache=[_filled_kv_layer()])
        )
        restored = await store.async_take("a")
        assert restored is not None
        res = _extend_cache_on_worker(restored.cache)
        assert res.get("error") is None, (
            f"disk-restored cache left lazy: {res.get('error')!r}"
        )

    async def test_vlm_store_async_get_restores_materialized(self, tmp_path):
        from mlx_vlm.generate import PromptCacheState

        from applerum.engine.prompt_cache.vlm_state import VlmPromptCacheStore

        def _state(ids):
            s = PromptCacheState()
            s.update(ids, [_filled_kv_layer(len(ids))])
            return s

        store = VlmPromptCacheStore(
            capacity=1, disk_path=tmp_path, model_name="test-vlm:latest"
        )
        await store.async_insert("a", _state([1, 2, 3]))
        await store.async_insert("b", _state([4, 5, 6]))  # spills "a"
        restored = await store.async_get("a")
        assert restored is not None
        res = _extend_cache_on_worker(restored.cache)
        assert res.get("error") is None, (
            f"disk-restored VLM cache left lazy: {res.get('error')!r}"
        )

    async def test_text_store_restores_arrays_cache_materialized(self, tmp_path):
        """Hybrid (GDN) caches carry an ``ArraysCache`` whose ``state`` is a
        *list*; ``flatten_cache_state`` keeps it nested, so the leaves inside
        must be materialized too (and its ``None`` slots skipped)."""
        from mlx_lm.models.cache import ArraysCache

        from applerum.engine.prompt_cache.state import CachedPromptState
        from applerum.engine.prompt_cache.store import PromptCacheStore

        def _hybrid_cache():
            arrays = ArraysCache(size=2)
            arrays[0] = mx.ones((1, 4, 8))
            arrays[1] = mx.zeros((1, 2, 4, 4))
            mx.eval(arrays.state)
            return [_filled_kv_layer(), arrays]

        store = PromptCacheStore(max_slots=1, disk_path=tmp_path, model_name="m")
        await store.async_set(
            "a", CachedPromptState(tokens=[1, 2, 3], cache=_hybrid_cache())
        )
        await store.async_set(
            "b", CachedPromptState(tokens=[4, 5, 6], cache=_hybrid_cache())
        )
        restored = await store.async_get("a")
        assert restored is not None
        arrays = restored.cache[1]

        res = _run_in_thread(
            lambda: mx.eval([a + 1 for a in arrays.state if a is not None])
        )
        assert res.get("error") is None, (
            f"disk-restored ArraysCache left lazy: {res.get('error')!r}"
        )


def _lazy_conv_state_layout():
    """An Inkling 2 layer cache whose conv window was written lazily on this
    thread: ``CacheList(attention, ArraysCache)``."""
    from mlx_vlm.generate import generation_stream
    from mlx_vlm.models.cache import ArraysCache, CacheList, KVCache

    conv = ArraysCache(2)
    base = mx.ones((1, 3, 8))
    mx.eval(base)
    # mlx-vlm generates on its thread-local generation stream.
    with mx.stream(generation_stream):
        conv[0] = base * 2  # lazy, bound to the constructing thread
    return [CacheList(KVCache(), conv)], conv


@pytest.mark.usefixtures("metal_default_device")
class TestVlmRecurrentStateMaterialization:
    """Inkling 2's short-convolution window is not an input of the step's
    logits, so mlx-vlm's per-token eval leaves the last one lazy. The cache
    stays in mlx-vlm's ``PromptCacheState`` and the next request's worker
    crashed evaluating it (``no Stream``)."""

    def test_lazy_conv_state_crashes_cross_thread_without_fix(self):
        # Built on this (live) thread: a finished thread's stream index can
        # be handed to the next one, which would hide the crash.
        _, conv = _lazy_conv_state_layout()
        res = _run_in_thread(lambda: mx.eval(conv[0] + 1))
        assert res.get("error") is not None
        assert "Stream" in str(res["error"])

    def test_materialize_recurrent_state_fixes_cross_thread(self):
        from applerum.utils.streaming import materialize_recurrent_state

        layout, conv = _lazy_conv_state_layout()
        materialize_recurrent_state(layout)  # on the generating thread
        res = _run_in_thread(lambda: mx.eval(conv[0] + 1))
        assert res.get("error") is None, res.get("error")

    def test_vlm_finalizer_reads_the_cache_mlx_vlm_installs_at_the_end(self):
        """On a cold prefill mlx-vlm puts its new cache in the state only
        when the generation ends, after the wrapper was built."""
        from mlx_vlm.generate import PromptCacheState

        from applerum.utils.streaming import _finalize_vlm_caches

        state = PromptCacheState()
        kwargs = {"prompt_cache_state": state}

        def _gen():
            layout, _ = _lazy_conv_state_layout()
            state.update([1, 2, 3], layout)
            yield "tok"

        list(_finalize_vlm_caches(_gen(), kwargs))
        conv = state.cache[0].caches[1]
        res = _run_in_thread(lambda: mx.eval(conv[0] + 1))
        assert res.get("error") is None, res.get("error")
