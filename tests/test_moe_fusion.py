"""Load-time fusion of MoE expert gate/up projections (moe_fusion.py).

mlx-lm's ``SwitchGLU`` runs the routed experts' ``gate_proj`` and ``up_proj``
as two ``gather_qmm`` calls over the same input. Stacking the two weight
tensors along the output axis gives one call whose rows are the same
independent dot products, so the fused block must be bit-identical to the
original, not merely close.
"""

import threading

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchGLU,
    SwitchLinear,
)

from applerum.engine.moe_fusion import (
    FusedSwitchGLU,
    fuse_switch_glu_layers,
    unfuse_switch_glu_layers,
)

D, H, E, K = 128, 64, 8, 2

# sha256 prefix of mlx-lm's SwitchGLU.__call__ source with whitespace removed
# (mlx-lm 0.31.3), the version FusedSwitchGLU.__call__ mirrors.
_SWITCH_GLU_CALL_DIGEST = "9f80721838be4436"


def _glu(*, quantized=True, bias=False, activation=None, bits=4, mode="affine"):
    mx.random.seed(0)
    kwargs = {"bias": bias}
    if activation is not None:
        kwargs["activation"] = activation
    glu = SwitchGLU(D, H, E, **kwargs)
    if bias:
        # Non-zero biases, so a bias that is dropped or misaligned shows up.
        for proj in (glu.gate_proj, glu.up_proj, glu.down_proj):
            proj.bias = mx.random.normal(proj.bias.shape) * 0.1
    if quantized:
        if mode == "affine":
            nn.quantize(glu, group_size=64, bits=bits)
        else:
            nn.quantize(glu, mode=mode)
    mx.eval(glu.parameters())
    return glu


class _Block(nn.Module):
    def __init__(self, glu):
        super().__init__()
        self.switch_mlp = glu


class _Model(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.layers = blocks


def _inputs(tokens):
    x = mx.random.normal((1, tokens, D))
    inds = mx.random.randint(0, E, (1, tokens, K)).astype(mx.uint32)
    mx.eval(x, inds)
    return x, inds


def _fuse_one(glu):
    model = _Model([_Block(glu)])
    n = fuse_switch_glu_layers(model)
    return n, model.layers[0].switch_mlp


def _forward_in_thread(module, x, inds):
    """Run and eval *module* on a fresh thread (as the generation worker does)."""

    def fn():
        y = module(x, inds)
        mx.eval(y)
        return y

    return _run_in_thread(fn)


def _run_in_thread(fn):
    out = {}

    def target():
        try:
            out["value"] = fn()
        except Exception as exc:  # noqa: BLE001 - surfaced to the assertion
            out["error"] = exc

    t = threading.Thread(target=target)
    t.start()
    t.join()
    return out


class TestFusedOutputIsBitIdentical:
    @pytest.mark.parametrize(
        "tokens",
        [1, 40],  # 1 token: decode; 40 tokens x K=2 = 80 routes >= 64: sorted path
        ids=["decode", "prefill-sorted"],
    )
    def test_quantized(self, tokens):
        glu = _glu()
        x, inds = _inputs(tokens)
        ref = glu(x, inds)
        n, fused = _fuse_one(glu)
        assert n == 1
        assert isinstance(fused, FusedSwitchGLU)
        assert mx.array_equal(fused(x, inds), ref).item()

    @pytest.mark.parametrize("tokens", [1, 64], ids=["decode", "prefill-sorted"])
    def test_real_model_shape(self, tokens):
        # Qwen3.6-35B-A3B expert shape (hidden 2048, expert width 512, top-8,
        # 4-bit/64). The fused projection is twice as wide; this pins that
        # MLX still computes each row identically at a production width.
        # Checked on Metal for more shapes (Qwen3-30B, GLM-4.5-Air,
        # DeepSeek-V3, gpt-oss, Mixtral, widths 32..14336): all bit-exact.
        mx.random.seed(0)
        glu = SwitchGLU(2048, 512, 8)
        nn.quantize(glu, group_size=64, bits=4)
        mx.eval(glu.parameters())
        x = mx.random.normal((1, tokens, 2048)).astype(mx.bfloat16)
        inds = mx.random.randint(0, 8, (1, tokens, 8)).astype(mx.uint32)
        ref = glu(x, inds)
        _, fused = _fuse_one(glu)
        assert mx.array_equal(fused(x, inds), ref).item()

    def test_mxfp4_with_bias(self):
        # gpt-oss: mxfp4 experts (no affine biases, uint8 scales) plus
        # per-expert bias vectors.
        glu = _glu(bias=True, mode="mxfp4")
        assert glu.gate_proj.mode == "mxfp4"
        x, inds = _inputs(3)
        ref = glu(x, inds)
        _, fused = _fuse_one(glu)
        assert isinstance(fused, FusedSwitchGLU)
        assert mx.array_equal(fused(x, inds), ref).item()

    def test_unquantized(self):
        glu = _glu(quantized=False)
        x, inds = _inputs(3)
        ref = glu(x, inds)
        _, fused = _fuse_one(glu)
        assert isinstance(fused, FusedSwitchGLU)
        assert mx.array_equal(fused(x, inds), ref).item()

    def test_bias_and_custom_activation_are_kept(self):
        # gpt-oss style: expert biases plus a non-standard activation.
        class ClampedSwiGLU(nn.Module):
            def __call__(self, x, gate):
                return nn.silu(mx.clip(gate, -1.0, 1.0)) * x

        glu = _glu(bias=True, activation=ClampedSwiGLU())
        x, inds = _inputs(3)
        ref = glu(x, inds)
        _, fused = _fuse_one(glu)
        assert isinstance(fused, FusedSwitchGLU)
        assert mx.array_equal(fused(x, inds), ref).item()


class TestFuseSwitchGluLayers:
    def test_replaces_every_block_and_returns_count(self):
        blocks = [_Block(_glu()) for _ in range(3)]
        model = _Model(blocks)
        assert fuse_switch_glu_layers(model) == 3
        assert all(isinstance(b.switch_mlp, FusedSwitchGLU) for b in blocks)

    def test_gate_and_up_are_removed(self):
        _, fused = _fuse_one(_glu())
        assert "gate_proj" not in fused and "up_proj" not in fused

    def test_skips_switch_glu_subclass(self):
        # A subclass may override __call__ with different semantics.
        class CustomGLU(SwitchGLU):
            pass

        glu = CustomGLU(D, H, E)
        model = _Model([_Block(glu)])
        assert fuse_switch_glu_layers(model) == 0
        assert model.layers[0].switch_mlp is glu

    def test_skips_mismatched_quantization(self):
        glu = _glu()
        up8 = _glu(bits=8).up_proj
        glu.up_proj = up8
        model = _Model([_Block(glu)])
        assert fuse_switch_glu_layers(model) == 0
        assert model.layers[0].switch_mlp is glu

    def test_non_module_is_a_noop(self):
        assert fuse_switch_glu_layers(object()) == 0

    def test_fused_weights_are_usable_from_another_thread(self):
        # The fusion runs on the model-load worker thread and generation runs
        # on another one. A lazy concatenate would stay bound to the load
        # thread's stream (mlx thread-local streams, #499) and crash the first
        # forward with "There is no Stream(...) in current thread".
        glu = _glu()
        x, inds = _inputs(1)
        ref = glu(x, inds)
        mx.eval(ref)
        _, fused = _fuse_one(glu)
        res = _forward_in_thread(fused, x, inds)
        assert res.get("error") is None, res.get("error")
        assert mx.array_equal(res["value"], ref).item()


class TestFusionMemory:
    """Fusing must not hold a second copy of the expert gate/up weights.

    On a dense-loaded MoE the gate/up weights are about two thirds of the
    model (~22 GB for Qwen3.6-35B-A3B at 8 bits), so keeping the originals
    alive, or leaving their freed buffers in MLX's cache (which
    ``memory_utils.get_metal_memory`` counts as used), can OOM a load or trip
    the post-load memory check.
    """

    def test_each_original_block_is_released_before_the_next_is_fused(
        self, monkeypatch
    ):
        import weakref

        from applerum.engine import moe_fusion

        blocks = [_Block(_glu()) for _ in range(4)]
        originals = [weakref.ref(b.switch_mlp) for b in blocks]
        alive_at_each_fuse = []
        real_fuse = moe_fusion._fuse

        def spy(glu):
            # Originals already replaced by earlier calls must be gone.
            alive_at_each_fuse.append(
                sum(r() is not None for r in originals) - 1  # minus this one
            )
            return real_fuse(glu)

        monkeypatch.setattr(moe_fusion, "_fuse", spy)
        model = _Model(blocks)
        del blocks
        assert fuse_switch_glu_layers(model) == 4
        # Before fusing block i, only the not-yet-fused blocks i+1.. survive.
        assert alive_at_each_fuse == [3, 2, 1, 0]

    def test_clear_cache_hook_runs_once_per_fused_block(self):
        # The caller supplies the clear, so the model manager can serialize
        # it with its other Metal cache clears (mx.clear_cache is global).
        calls = []
        model = _Model([_Block(_glu()) for _ in range(3)])
        assert fuse_switch_glu_layers(model, clear_cache=lambda: calls.append(1)) == 3
        assert len(calls) == 3

    @pytest.mark.skipif(not mx.metal.is_available(), reason="Metal allocator")
    def test_peak_and_cache_stay_within_one_block(self):
        n = 6
        model = _Model([_Block(SwitchGLU(512, 512, 32)) for _ in range(n)])
        mx.eval(model.parameters())
        block = (
            sum(
                b.switch_mlp.gate_proj.weight.nbytes
                + b.switch_mlp.up_proj.weight.nbytes
                for b in model.layers
            )
            / n
        )
        mx.clear_cache()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        assert fuse_switch_glu_layers(model) == n
        assert mx.get_peak_memory() - base <= 2.5 * block
        assert mx.get_cache_memory() <= 0.5 * block


class TestUpstreamDrift:
    def test_switch_glu_call_is_the_version_fused_switch_glu_mirrors(self):
        # FusedSwitchGLU.__call__ mirrors mlx-lm's SwitchGLU.__call__ step
        # for step (sort threshold, training stop_gradient, activation
        # argument order). The bit-identity tests only notice output changes
        # on the shapes they exercise, so pin the upstream source: when an
        # mlx-lm bump changes it, re-check FusedSwitchGLU and update the hash.
        import hashlib
        import inspect

        src = "".join(inspect.getsource(SwitchGLU.__call__).split())
        digest = hashlib.sha256(src.encode()).hexdigest()[:16]
        assert digest == _SWITCH_GLU_CALL_DIGEST, (
            f"mlx-lm SwitchGLU.__call__ changed (digest {digest}); verify "
            "applerum.engine.moe_fusion.FusedSwitchGLU.__call__ still mirrors it"
        )

    def test_fusion_survives_missing_private_mlx_lm_helpers(self):
        # _gather_sort / _scatter_unsort are private mlx-lm helpers. If an
        # mlx-lm release renames them, fusion must keep working (with local
        # copies), not silently turn itself off for every model.
        import subprocess
        import sys

        code = (
            "import mlx.core as mx, mlx.nn as nn\n"
            "import mlx_lm.models.switch_layers as sl\n"
            "class B(nn.Module):\n"
            "    def __init__(self, g):\n"
            "        super().__init__(); self.switch_mlp = g\n"
            "mx.random.seed(0)\n"
            "g = sl.SwitchGLU(128, 64, 8); mx.eval(g.parameters())\n"
            "x = mx.random.normal((1, 40, 128))\n"
            "i = mx.random.randint(0, 8, (1, 40, 2)).astype(mx.uint32)\n"
            "ref = g(x, i); mx.eval(ref)  # upstream needs the helpers\n"
            "del sl._gather_sort, sl._scatter_unsort\n"
            "from applerum.engine.moe_fusion import fuse_switch_glu_layers\n"
            "b = B(g)\n"
            "assert fuse_switch_glu_layers(b) == 1, 'fusion disabled'\n"
            "assert mx.array_equal(b.switch_mlp(x, i), ref).item()\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr[-2000:]


class TestUnfuse:
    def test_restores_switch_glu_with_identical_output(self):
        glu = _glu()
        x, inds = _inputs(3)
        ref = glu(x, inds)
        model = _Model([_Block(glu)])
        assert fuse_switch_glu_layers(model) == 1
        assert unfuse_switch_glu_layers(model) == 1
        restored = model.layers[0].switch_mlp
        assert type(restored) is SwitchGLU
        assert type(restored.gate_proj) is QuantizedSwitchLinear
        assert type(restored.up_proj) is QuantizedSwitchLinear
        assert mx.array_equal(restored(x, inds), ref).item()

    def test_restored_projections_match_original_parameters(self):
        # LoRA adapters address switch_mlp.gate_proj / up_proj by name and
        # shape; full fine-tunes replace those weights outright.
        glu = _glu(quantized=False)
        gate_w = glu.gate_proj.weight
        up_w = glu.up_proj.weight
        model = _Model([_Block(glu)])
        assert fuse_switch_glu_layers(model) == 1
        assert unfuse_switch_glu_layers(model) == 1
        restored = model.layers[0].switch_mlp
        assert type(restored.gate_proj) is SwitchLinear
        assert mx.array_equal(restored.gate_proj.weight, gate_w).item()
        assert mx.array_equal(restored.up_proj.weight, up_w).item()

    def test_unfuse_never_clears_the_metal_cache(self, monkeypatch):
        # Unfusing frees nothing (views), and it runs on an adapter-load
        # worker while the base may be generating: a global mx.clear_cache()
        # there would be pointless and race live inference.
        from applerum.engine import moe_fusion

        model = _Model([_Block(_glu()) for _ in range(2)])
        assert fuse_switch_glu_layers(model, clear_cache=lambda: None) == 2
        calls = []
        monkeypatch.setattr(moe_fusion.mx, "clear_cache", lambda: calls.append(1))
        assert unfuse_switch_glu_layers(model) == 2
        assert calls == []

    @pytest.mark.parametrize("quantized", [False, True], ids=["fp32", "q4"])
    def test_restored_projections_share_the_fused_buffers(self, quantized):
        # An adapter on an MoE base would otherwise duplicate the whole
        # expert gate/up weight set (multi-GB). If MLX ever starts copying
        # basic slices, this must fail rather than silently use the memory.
        import numpy as np

        model = _Model([_Block(_glu(quantized=quantized))])
        assert fuse_switch_glu_layers(model) == 1
        fused_w = model.layers[0].switch_mlp.gate_up_proj.weight
        assert unfuse_switch_glu_layers(model) == 1
        restored = model.layers[0].switch_mlp
        for proj in (restored.gate_proj, restored.up_proj):
            assert np.shares_memory(np.asarray(fused_w), np.asarray(proj.weight))

    def test_restored_projections_are_usable_from_another_thread(self):
        glu = _glu()
        x, inds = _inputs(1)
        ref = glu(x, inds)
        mx.eval(ref)
        model = _Model([_Block(glu)])
        assert fuse_switch_glu_layers(model) == 1
        assert unfuse_switch_glu_layers(model) == 1
        restored = model.layers[0].switch_mlp
        res = _forward_in_thread(restored, x, inds)
        assert res.get("error") is None, res.get("error")
        assert mx.array_equal(res["value"], ref).item()


class TestAdapterOnFusedBase:
    """LoRA adapters address switch_mlp.gate_proj / up_proj by name.

    ``load_adapters`` loads with ``strict=False``, so on a fused base an
    adapter's expert weights would be dropped without any error.
    ``_build_adapter_model`` must hand the adapter the unfused layout.
    """

    def _write_switch_adapter(self, base, adapter_dir):
        import json

        from mlx.utils import tree_flatten
        from mlx_lm.tuner.utils import linear_to_lora_layers

        from applerum.engine.loaded_model import structural_copy

        lora_params = {
            "rank": 4,
            "scale": 10.0,
            "dropout": 0.0,
            "keys": ["switch_mlp.gate_proj"],
        }
        donor = structural_copy(base)
        linear_to_lora_layers(donor, 1, lora_params)
        mx.random.seed(1)
        trained = {
            k: mx.random.normal(v.shape) * 0.05
            for k, v in tree_flatten(donor.trainable_parameters())
        }
        assert any("switch_mlp.gate_proj.lora_b" in k for k in trained)
        adapter_dir.mkdir()
        mx.save_safetensors(str(adapter_dir / "adapters.safetensors"), trained)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "fine_tune_type": "lora",
                    "num_layers": 1,
                    "lora_parameters": lora_params,
                }
            )
        )

    def test_expert_lora_applies_on_fused_base(self, tmp_path):
        from mlx_lm.tuner.utils import load_adapters

        from applerum.engine.loaded_model import structural_copy
        from applerum.engine.model_manager import ModelManager

        base = _Model([_Block(_glu())])
        adapter_dir = tmp_path / "adapter"
        self._write_switch_adapter(base, adapter_dir)
        x, inds = _inputs(3)
        base_out = base.layers[0].switch_mlp(x, inds)
        expected_model = load_adapters(structural_copy(base), str(adapter_dir))
        expected = expected_model.layers[0].switch_mlp(x, inds)
        assert not mx.array_equal(expected, base_out).item(), "adapter is a no-op"

        assert fuse_switch_glu_layers(base) == 1
        adapter_model = ModelManager._build_adapter_model(base, str(adapter_dir))

        got = adapter_model.layers[0].switch_mlp(x, inds)
        assert mx.array_equal(got, expected).item()
        # The base keeps serving fused and unchanged.
        assert isinstance(base.layers[0].switch_mlp, FusedSwitchGLU)
        assert mx.array_equal(base.layers[0].switch_mlp(x, inds), base_out).item()
