"""Tests for the single-token Qwen4 hyper-connection fusion (qwen4_decode_fusion)."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

mlx_vlm = pytest.importorskip("mlx_vlm")

import mlx_vlm.models.qwen4_exp.language as language  # noqa: E402

from applerum.config import settings  # noqa: E402
from applerum.engine import qwen4_decode_fusion  # noqa: E402

FORWARD_CLASS = language.Qwen4ExpBatchInvariantForward
FORWARD = language._QWEN4_BATCH_INVARIANT_FORWARD
# mlx-vlm defines the method on the Qwen4 class itself. Taken at import, so
# it is the shipped version even if another test loaded a Qwen4 model first.
ORIGINAL_HYPER_CONNECTION = getattr(
    FORWARD_CLASS, "_applerum_hyper_fusion_original", FORWARD_CLASS._hyper_connection
)


def _quantized(output_dims, input_dims, bits=4, group_size=32, seed=0):
    weight = mx.random.uniform(
        shape=(output_dims, input_dims), dtype=mx.float32
    ) * mx.array(seed + 1)
    linear = nn.QuantizedLinear(
        input_dims, output_dims, bias=False, group_size=group_size, bits=bits
    )
    linear.weight, linear.scales, linear.biases = mx.quantize(
        weight.astype(mx.float16), group_size=group_size, bits=bits, mode="affine"
    )
    return linear


def _residual(
    hidden=64, hc=2, lowrank=32, group_size=32, quantized=True, use_combine=True
):
    """A real Qwen4 hyper-connection; the defaults are small enough to run anywhere."""
    config = SimpleNamespace(
        hc_count=hc, hidden_size=hidden, hc_lowrank=lowrank, rms_norm_eps=1e-6
    )
    module = language.Qwen4ExpGatedResidual(config, use_combine=use_combine)
    width = hc * hidden
    if not quantized:
        return module
    for index, (name, out) in enumerate(
        (
            ("input_mix_weight_down", lowrank),
            ("input_mix_weight_up", width),
            ("block_inject_weight", hc),
        )
    ):
        if name not in module:
            continue
        inputs = lowrank if name == "input_mix_weight_up" else width
        setattr(
            module, name, _quantized(out, inputs, group_size=group_size, seed=index)
        )
    return module


def _hidden(module, batch=1, length=1):
    width = module.hc_count * module.hidden_size
    h = mx.random.uniform(shape=(batch, length, width)).astype(mx.float16)
    mx.eval(h)
    return h


def _base(module, hidden):
    """The forward mlx-vlm ships, unwrapped."""
    return ORIGINAL_HYPER_CONNECTION(FORWARD, module, hidden)


@pytest.fixture
def matmul_counter(monkeypatch):
    calls = []
    real = mx.quantized_matmul

    def counting(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(mx, "quantized_matmul", counting)
    return calls


def _install_once():
    if not getattr(FORWARD_CLASS, "_applerum_hyper_fusion_installed", False):
        assert qwen4_decode_fusion.install_qwen4_decode_fusion(nn.Module()) == 0


def test_merged_rows_are_one_projection_with_identical_rows():
    first, second = _quantized(16, 128, seed=1), _quantized(2, 128, seed=2)
    pack = qwen4_decode_fusion.merge_quantized_rows(first, second)
    assert pack is not None
    weights, scales, biases, rows, group_size, bits, mode, sources = pack
    assert sources[0]() is first and sources[1]() is second
    assert (rows, group_size, bits, mode) == (16, 32, 4, "affine")
    assert weights.shape[0] == first.weight.shape[0] + second.weight.shape[0]
    # The rows are moved, not re-quantized.
    assert mx.array_equal(weights[:rows], first.weight)
    assert mx.array_equal(weights[rows:], second.weight)
    assert mx.array_equal(scales[rows:], second.scales)
    assert mx.array_equal(biases[:rows], first.biases)


@pytest.mark.parametrize(
    "case",
    [
        "float",
        "bias",
        "bits",
        "group",
        "width",
        "non_affine",
        "no_biases",
    ],
)
def test_pairs_that_would_change_the_arithmetic_are_left_alone(case):
    first, second = _quantized(16, 128), _quantized(2, 128, seed=2)
    if case == "float":
        second = nn.Linear(128, 2, bias=False)
    elif case == "bias":
        first = nn.QuantizedLinear(128, 16, bias=True, group_size=32, bits=4)
        first.weight, first.scales, first.biases = mx.quantize(
            mx.random.uniform(shape=(16, 128)).astype(mx.float16),
            group_size=32,
            bits=4,
            mode="affine",
        )
    elif case == "bits":
        second = _quantized(2, 128, bits=8, seed=2)
    elif case == "group":
        second = _quantized(2, 128, group_size=64, seed=2)
    elif case == "width":
        second = _quantized(2, 64, seed=2)
    elif case == "non_affine":
        weight = mx.random.uniform(shape=(2, 128)).astype(mx.float16)
        second = nn.QuantizedLinear(
            128, 2, bias=False, group_size=16, bits=4, mode="nvfp4"
        )
        second.weight, second.scales, *rest = mx.quantize(
            weight, group_size=16, bits=4, mode="nvfp4"
        )
        second.biases = rest[0] if rest else None
        if second.biases is None:
            return  # noqa: B012  (the format has no affine bias; nothing to stack)
    elif case == "no_biases":
        second.biases = None
    assert qwen4_decode_fusion.merge_quantized_rows(first, second) is None


#: Qwen4-35B-A3B's hyper-connection: a 260-row pack against a 4-row
#: injection gate, so the merged matmul has another width than either
#: original and MLX may pick another kernel for it.
PRODUCTION_DIMS = dict(hidden=2048, hc=4, lowrank=256, group_size=64)


@pytest.mark.parametrize("dims", [dict(), PRODUCTION_DIMS], ids=["toy", "qwen4-35b"])
def test_single_token_output_is_bit_identical_and_uses_fewer_matmuls(
    matmul_counter, dims
):
    _install_once()
    module = _residual(**dims)
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(_holder(module)) == 1
    hidden = _hidden(module)

    matmul_counter.clear()
    expected = _base(module, hidden)
    mx.eval(*expected)
    assert len(matmul_counter) == 3

    matmul_counter.clear()
    mixed, hyper, injection = FORWARD._hyper_connection(module, hidden)
    mx.eval(mixed, hyper, injection)
    assert len(matmul_counter) == 2
    assert mixed.shape == expected[0].shape
    assert injection.shape == expected[2].shape
    assert mx.array_equal(mixed, expected[0])
    assert mx.array_equal(injection, expected[2])
    assert hyper is expected[1] or mx.array_equal(hyper, expected[1])


def test_multi_token_and_batched_inputs_use_the_original_forward(matmul_counter):
    _install_once()
    module = _residual()
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(_holder(module)) == 1
    for batch, length in ((1, 4), (2, 1)):
        hidden = _hidden(module, batch, length)
        matmul_counter.clear()
        expected = _base(module, hidden)
        mx.eval(*expected)
        # The shipped forward routes these shapes away from quantized_matmul
        # (to its batch kernels); the fused path would issue two calls.
        base_calls = len(matmul_counter)

        matmul_counter.clear()
        actual = FORWARD._hyper_connection(module, hidden)
        mx.eval(*actual)
        assert len(matmul_counter) == base_calls
        assert all(mx.array_equal(a, e) for a, e in zip(actual, expected))


def test_final_mixer_without_injection_gate_is_untouched():
    _install_once()
    module = _residual(use_combine=False)
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(_holder(module)) == 0
    hidden = _hidden(module)
    actual = FORWARD._hyper_connection(module, hidden)
    expected = _base(module, hidden)
    assert isinstance(actual, mx.array)
    assert mx.array_equal(actual, expected)


def test_replaced_source_layers_fall_back_to_the_shipped_forward(matmul_counter):
    """A layer swapped in after the merge must not be served from the old copy."""
    _install_once()
    module = _residual()
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(_holder(module)) == 1
    module.input_mix_weight_down = _quantized(32, 128, seed=7)
    hidden = _hidden(module)

    matmul_counter.clear()
    expected = _base(module, hidden)
    mx.eval(*expected)
    assert len(matmul_counter) == 3

    matmul_counter.clear()
    actual = FORWARD._hyper_connection(module, hidden)
    mx.eval(*actual)
    assert len(matmul_counter) == 3
    assert all(mx.array_equal(a, e) for a, e in zip(actual, expected))


def test_pack_tracks_the_layers_it_was_built_from():
    module = _residual()
    pack = qwen4_decode_fusion.merge_quantized_rows(
        module.input_mix_weight_down, module.block_inject_weight
    )
    assert qwen4_decode_fusion.pack_is_current(pack, module)
    other = _residual()
    assert not qwen4_decode_fusion.pack_is_current(pack, other)


def test_pack_keeps_working_under_an_underscore_wrapped_model(matmul_counter):
    """Flash-MoE serving wraps the loaded model under ``_model`` after load.

    The packs were built in ``load_vlm``, on the unwrapped model, and the
    forward is patched on its class, so the fusion must survive the wrap.
    """
    _install_once()
    module = _residual()
    base = _holder(module)
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(base) == 1

    wrapper = nn.Module()
    setattr(wrapper, "_model", base)

    hidden = _hidden(module)
    matmul_counter.clear()
    mixed, _, injection = FORWARD._hyper_connection(module, hidden)
    mx.eval(mixed, injection)
    assert len(matmul_counter) == 2


def _holder(*modules):
    holder = nn.Module()
    holder.blocks = list(modules)
    return holder


def test_install_builds_evaluated_packs_once_and_is_idempotent():
    _install_once()
    module = _residual()
    holder = _holder(module)
    wrapped = FORWARD_CLASS._hyper_connection

    assert qwen4_decode_fusion.install_qwen4_decode_fusion(holder) == 1
    pack = module._applerum_hyper_fusion
    assert isinstance(pack, tuple) and len(pack) == qwen4_decode_fusion._PACK_LENGTH

    # A pack is a tuple, so mlx does not register it as a module parameter.
    assert not any("hyper_fusion" in name for name in module.parameters())

    # Built on the installing thread: the rows are no longer lazy graphs.
    for array in pack[:3]:
        mx.eval(array)

    assert qwen4_decode_fusion.install_qwen4_decode_fusion(holder) == 1
    assert module._applerum_hyper_fusion is pack
    assert FORWARD_CLASS._hyper_connection is wrapped


def test_unquantized_model_is_left_alone():
    _install_once()
    module = _residual(quantized=False)
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(_holder(module)) == 0
    assert not hasattr(module, "_applerum_hyper_fusion")
    hidden = _hidden(module)
    actual = FORWARD._hyper_connection(module, hidden)
    expected = _base(module, hidden)
    assert all(mx.array_equal(a, e) for a, e in zip(actual, expected))


def test_install_skips_models_mlx_vlm_cannot_fuse(monkeypatch):
    monkeypatch.setattr(qwen4_decode_fusion, "_language_module", lambda: None)
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(_holder(_residual())) == 0


def test_load_vlm_installs_the_fusion(monkeypatch):
    import applerum.engine.vlm_load as vlm_load

    module = _residual()
    monkeypatch.setattr(mlx_vlm, "load", lambda path, **kw: (_holder(module), object()))
    monkeypatch.setattr(settings, "qwen4_decode_fusion", True)
    model, _ = vlm_load.load_vlm("/nonexistent/model")
    assert getattr(model.blocks[0], "_applerum_hyper_fusion", None) is not None


def test_load_vlm_respects_the_setting(monkeypatch):
    import applerum.engine.vlm_load as vlm_load

    module = _residual()
    monkeypatch.setattr(mlx_vlm, "load", lambda path, **kw: (_holder(module), object()))
    monkeypatch.setattr(settings, "qwen4_decode_fusion", False)
    model, _ = vlm_load.load_vlm("/nonexistent/model")
    assert not hasattr(model.blocks[0], "_applerum_hyper_fusion")


def test_load_vlm_serves_the_model_when_the_install_fails(monkeypatch):
    import applerum.engine.vlm_load as vlm_load

    module = _residual()
    monkeypatch.setattr(mlx_vlm, "load", lambda path, **kw: (_holder(module), object()))
    monkeypatch.setattr(settings, "qwen4_decode_fusion", True)

    def broken(_model):
        raise RuntimeError("mlx-vlm drifted")

    monkeypatch.setattr(qwen4_decode_fusion, "install_qwen4_decode_fusion", broken)
    model, _ = vlm_load.load_vlm("/nonexistent/model")
    assert not hasattr(model.blocks[0], "_applerum_hyper_fusion")


def test_a_merge_that_raises_skips_that_module_and_the_rest_are_fused(
    monkeypatch, caplog
):
    _install_once()
    bad, good = _residual(), _residual()
    holder = _holder(bad, good)
    real = qwen4_decode_fusion.merge_quantized_rows

    def flaky(first, second):
        if second is bad.block_inject_weight:
            raise ValueError("unexpected layout")
        return real(first, second)

    monkeypatch.setattr(qwen4_decode_fusion, "merge_quantized_rows", flaky)
    assert qwen4_decode_fusion.install_qwen4_decode_fusion(holder) == 1
    assert not hasattr(bad, "_applerum_hyper_fusion")
    assert getattr(good, "_applerum_hyper_fusion", None) is not None
    assert "1 hyper-connections could not be merged" in caplog.text
