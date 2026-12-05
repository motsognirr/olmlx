"""Tests for the updated _probe_cache_capabilities (checkpoint path)."""

import asyncio

import pytest
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

from applerum.engine.model_manager import LoadedModel, ModelManager


def test_loaded_model_defaults_uses_checkpoint_persistence_off():
    lm = LoadedModel(name="x", hf_path="y", model=None, tokenizer=None)
    assert lm.uses_checkpoint_persistence is False


def _fake_cache_with(*layer_types) -> list:
    """Stub: returns a cache list of the given classes (no model needed)."""
    return [t.__new__(t) for t in layer_types]


@pytest.mark.parametrize(
    "layers, expected_ckpt, expected_persist",
    [
        ([KVCache], False, True),  # pure trimmable: flat
        ([RotatingKVCache], True, True),  # sliding-window: ckpt
        ([ArraysCache], True, True),  # SSM: ckpt
        ([KVCache, ArraysCache], True, True),  # Qwen3.5 mix: ckpt
        ([KVCache, RotatingKVCache], True, True),  # Gemma 3 mix: ckpt
        ([RotatingKVCache, ArraysCache], True, True),  # Qwen3-Next mix: ckpt (#396)
    ],
)
def test_probe_sets_uses_checkpoint_for_non_trimmable_only(
    layers, expected_ckpt, expected_persist, monkeypatch
):
    lm = LoadedModel(name="x", hf_path="y", model=None, tokenizer=None)
    cache = _fake_cache_with(*layers)
    # The probe does a local `from mlx_lm.models.cache import make_prompt_cache`
    # inside the try block, so we must patch the source module directly.
    monkeypatch.setattr(
        "mlx_lm.models.cache.make_prompt_cache",
        lambda model: cache,
    )
    mgr = ModelManager.__new__(ModelManager)
    # The probe's finally block checks self._pending_cleanups; set it so the
    # bare __new__ instance doesn't raise AttributeError.  A non-empty dict
    # skips the _flush_metal await — fine here since we have no Metal device.
    mgr._pending_cleanups = {"skip_metal_flush": True}
    asyncio.run(mgr._probe_cache_capabilities(lm))
    assert lm.uses_checkpoint_persistence is expected_ckpt, (
        f"layers={[t.__name__ for t in layers]}: "
        f"want uses_checkpoint={expected_ckpt}, got {lm.uses_checkpoint_persistence}"
    )
    assert lm.supports_cache_persistence is expected_persist, (
        f"layers={[t.__name__ for t in layers]}: "
        f"want supports_persist={expected_persist}, got {lm.supports_cache_persistence}"
    )


def test_probe_excludes_vlm_from_checkpoint_path_regardless_of_layer_layout(
    monkeypatch,
):
    """Regression for aider Finding (9befefb): VLM models must NOT enter
    the checkpoint path. The path's _drive_segmented_prefill calls
    ``model(arr, cache=cache)`` text-only, which crashes mlx-vlm models
    that require image inputs. The probe must gate on lm.is_vlm even
    when the cache-layer composition would otherwise qualify."""
    lm = LoadedModel(
        name="vlm",
        hf_path="y",
        model=None,
        tokenizer=None,
        is_vlm=True,
    )
    # ArraysCache layout would normally enable the checkpoint path.
    cache = _fake_cache_with(ArraysCache)
    monkeypatch.setattr(
        "mlx_lm.models.cache.make_prompt_cache",
        lambda model: cache,
    )
    mgr = ModelManager.__new__(ModelManager)
    mgr._pending_cleanups = {"skip_metal_flush": True}
    asyncio.run(mgr._probe_cache_capabilities(lm))
    assert lm.uses_checkpoint_persistence is False, (
        "VLM must be excluded from the checkpoint path"
    )
    # supports_cache_persistence falls through to the regular flat-path
    # rules — ArraysCache is non-trimmable so the existing #284 fold
    # keeps it non-persistable too.
    assert lm.supports_cache_persistence is False


def _probe_vlm(model_type, layout, monkeypatch, *, outer_vlm=True):
    from types import SimpleNamespace

    model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    if outer_vlm:
        model.language_model = object()
    lm = LoadedModel(
        name="vlm",
        hf_path="y",
        model=model,
        tokenizer=None,
        is_vlm=True,
    )
    monkeypatch.setattr("mlx_lm.models.cache.make_prompt_cache", lambda model: layout)
    mgr = ModelManager.__new__(ModelManager)
    mgr._pending_cleanups = {"skip_metal_flush": True}
    asyncio.run(mgr._probe_cache_capabilities(lm))
    return lm


def test_probe_lets_qwen4_exp_vlms_use_the_checkpoint_path(monkeypatch):
    """#745: mlx-vlm's qwen4_exp language model takes text-only token input,
    so its non-trimmable GDN + QSA layout can checkpoint like a text model."""
    from mlx_vlm.models.cache import ArraysCache as VlmArraysCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    lm = _probe_vlm("qwen4_exp", [VlmArraysCache(size=4), QSAKVCache()], monkeypatch)
    assert lm.uses_checkpoint_persistence is True
    assert lm.supports_cache_persistence is True


def test_probe_needs_the_outer_vlm_for_the_checkpoint_path(monkeypatch):
    """The dense-Flash mlx-vlm fallback serves the bare language model with
    is_vlm=True; the drive needs ``lm.model.language_model``."""
    from mlx_vlm.models.cache import ArraysCache as VlmArraysCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    lm = _probe_vlm(
        "qwen4_exp",
        [VlmArraysCache(size=4), QSAKVCache()],
        monkeypatch,
        outer_vlm=False,
    )
    assert lm.uses_checkpoint_persistence is False


def test_probe_keeps_other_vlms_off_the_checkpoint_path(monkeypatch):
    lm = _probe_vlm("gemma4", _fake_cache_with(RotatingKVCache), monkeypatch)
    assert lm.uses_checkpoint_persistence is False


def test_probe_does_not_exclude_turboquant_from_checkpoint_path(monkeypatch):
    """``TurboQuantKVCache._dequant_dtype`` carries an ``mx.Dtype`` singleton
    that the default ``copy.deepcopy`` walk can't pickle. The cache class
    now overrides ``__deepcopy__`` to share that singleton by reference
    (and eager-eval the private dequant side buffers that ``.state``
    doesn't expose), so the checkpoint path is once again available for
    TurboQuant-quantized models on otherwise-qualifying layouts (e.g.
    Qwen3-Coder-Next with `kv_cache_quant="turboquant:4"`). Pre-fix this
    asserted False to pin the defensive exclusion; the exclusion has been
    removed."""
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=None,
        tokenizer=None,
        kv_cache_quant="turboquant:4",
    )
    cache = _fake_cache_with(ArraysCache)
    monkeypatch.setattr(
        "mlx_lm.models.cache.make_prompt_cache",
        lambda model: cache,
    )
    mgr = ModelManager.__new__(ModelManager)
    mgr._pending_cleanups = {"skip_metal_flush": True}
    asyncio.run(mgr._probe_cache_capabilities(lm))
    assert lm.uses_checkpoint_persistence is True, (
        "TurboQuant no longer blocks the checkpoint path"
    )
    assert lm.supports_cache_persistence is True


def test_probe_does_not_exclude_spectralquant_from_checkpoint_path(monkeypatch):
    """``SpectralQuantKVCache`` deepcopies cleanly via the default walk
    (no ``mx.Dtype`` attribute, no out-of-``state`` side buffers); it was
    excluded by analogy with the (unrelated) disk-save block in
    ``_is_serializable_cache``. That defensive exclusion is gone."""
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=None,
        tokenizer=None,
        kv_cache_quant="spectral:4",
    )
    cache = _fake_cache_with(ArraysCache)
    monkeypatch.setattr(
        "mlx_lm.models.cache.make_prompt_cache",
        lambda model: cache,
    )
    mgr = ModelManager.__new__(ModelManager)
    mgr._pending_cleanups = {"skip_metal_flush": True}
    asyncio.run(mgr._probe_cache_capabilities(lm))
    assert lm.uses_checkpoint_persistence is True
    assert lm.supports_cache_persistence is True
