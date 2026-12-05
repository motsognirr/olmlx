"""Single-token decode fusion of Qwen4's hyper-connection projections.

Qwen4 (``qwen4_moe``, ``qwen4_exp``) surrounds every attention and MoE branch
with a hyper-connection. mlx-vlm's batch-invariant decode forward projects its
normalized input through two quantized matrices that share an input:
``input_mix_weight_down`` (the stream mix) and ``block_inject_weight`` (the
injection gate). On a 35B-A3B model that is 80 extra ``quantized_matmul`` per
token.

Stacking the two along the output axis makes it one matmul. Every output row
is the same independent dot product over the same input, so the result is
bit-identical, not merely close: this is the same row concatenation mlx-vlm's
own ``_decode_quantized_linears_fused`` uses for the Gated DeltaNet projections.

Only the single-token path is fused (batch 1, one token, as in ordinary
decode). Everything else, multi-token speculative verification and batches,
calls the original forward. Prefill is GPU-bound and does not change.

The merged arrays are built at load on the load thread and evaluated there, so
they are materialized leaves that any worker thread can read (see the
thread-local stream notes in CLAUDE.md). They are kept in a tuple under an
underscore attribute: a bare array would be registered as a module parameter.
The pack also holds weak references to the two source layers, and the fused
path is skipped as soon as the module no longer holds exactly those layers.

Measured on Qwen4-35B-A3B-4bit (M4 Pro, 64 GB): about 4% faster decode at short
context. The gain shrinks relative to the per-token cost as the context grows.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

#: Positions in a merged pack, for readers of ``module._applerum_hyper_fusion``.
#: The last entry holds weak references to the two source layers.
_PACK_WEIGHTS = 0
_PACK_SCALES = 1
_PACK_BIASES = 2
_PACK_DOWN_ROWS = 3
_PACK_GROUP_SIZE = 4
_PACK_BITS = 5
_PACK_MODE = 6
_PACK_SOURCES = 7

_PACK_LENGTH = 8


def merge_quantized_rows(first: Any, second: Any) -> tuple | None:
    """Stack two affine ``QuantizedLinear`` layers into one packed projection.

    Returns ``(weights, scales, biases, rows of ``first``, group_size, bits,
    mode)``, or ``None`` when the pair can't be merged without changing the
    arithmetic: a different layer type, quantization or layout, or an
    unquantized ``bias``.
    """
    for linear in (first, second):
        if type(linear) is not nn.QuantizedLinear:
            return None
        if linear.mode != "affine" or "bias" in linear:
            return None
        if linear.biases is None or linear.scales is None:
            return None
    if first.bits != second.bits or first.group_size != second.group_size:
        return None
    if first.weight.ndim != 2 or second.weight.ndim != 2:
        return None
    if first.weight.shape[1] != second.weight.shape[1]:
        return None
    if (
        first.weight.dtype != second.weight.dtype
        or first.scales.dtype != second.scales.dtype
        or first.biases.dtype != second.biases.dtype
        or first.scales.shape[1] != second.scales.shape[1]
        or first.biases.shape[1] != second.biases.shape[1]
    ):
        return None
    weights = mx.concatenate([first.weight, second.weight], axis=0)
    scales = mx.concatenate([first.scales, second.scales], axis=0)
    biases = mx.concatenate([first.biases, second.biases], axis=0)
    # Materialize on the calling (load) thread: a lazy concatenate would stay
    # bound to it and crash when a generation worker first evaluates it.
    mx.eval(weights, scales, biases)
    return (
        weights,
        scales,
        biases,
        first.weight.shape[0],
        first.group_size,
        first.bits,
        first.mode,
        (weakref.ref(first), weakref.ref(second)),
    )


def pack_is_current(pack: tuple, module: Any) -> bool:
    """True while ``module`` still holds the two layers the pack was built from.

    A layer replaced in place after the merge (an adapter wrapping it, a
    re-quantization) must not be served from the merged copy of the old
    weights. Weak references keep the pack from owning the layers, so a
    structural copy of the module just falls back to the shipped forward.
    """
    sources = pack[_PACK_SOURCES]
    return (
        sources[0]() is module.input_mix_weight_down
        and sources[1]() is module.block_inject_weight
    )


def fused_hyper_connection(
    forward: Any,
    module: Any,
    hidden_states: mx.array,
    pointwise: Any,
):
    """``_hyper_connection`` for a module that carries a merged pack.

    ``forward`` is the batch-invariant forward instance (for ``_linear``);
    ``pointwise`` is mlx-vlm's ``_qwen4_hyper_pointwise``, resolved once by
    the installer. The caller has already checked the input is one token of
    one sequence and that ``module._applerum_hyper_fusion`` holds a current pack.
    """
    pack = module._applerum_hyper_fusion
    activate, mix_streams, injection_gate = pointwise(
        module.hc_count, module.hidden_size
    )
    normed = module.hc_norm(hidden_states)
    both = mx.quantized_matmul(
        normed,
        pack[_PACK_WEIGHTS],
        scales=pack[_PACK_SCALES],
        biases=pack[_PACK_BIASES],
        transpose=True,
        group_size=pack[_PACK_GROUP_SIZE],
        bits=pack[_PACK_BITS],
        mode=pack[_PACK_MODE],
    )
    down_rows = pack[_PACK_DOWN_ROWS]
    mixed = mix_streams(
        forward._linear(module.input_mix_weight_up, activate(both[..., :down_rows])),
        normed,
    )
    return mixed, hidden_states, injection_gate(both[..., down_rows:])


def _language_module():
    """mlx-vlm's qwen4_exp language module, or ``None`` if this release lacks it."""
    try:
        import mlx_vlm.models.qwen4_exp.language as language  # pyright: ignore[reportPrivateImportUsage]
    except Exception:  # pragma: no cover - depends on the installed mlx-vlm
        return None
    if not hasattr(language, "Qwen4ExpBatchInvariantForward"):
        return None
    if not hasattr(language, "Qwen4ExpGatedResidual"):
        return None
    if not hasattr(language, "_qwen4_hyper_pointwise"):
        return None
    return language


def _is_single_token(hidden_states: Any) -> bool:
    return (
        isinstance(hidden_states, mx.array)
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and hidden_states.shape[1] == 1
    )


def install_qwen4_decode_fusion(model: Any) -> int:
    """Fuse every hyper-connection of a loaded Qwen4 model for single-token decode.

    Returns the number of hyper-connections that carry a merged projection; a
    model mlx-vlm can't fuse (no Qwen4 forward, unquantized or mismatched
    weights) is left untouched and returns 0. Safe to call more than once.
    """
    language = _language_module()
    if language is None or not isinstance(model, nn.Module):
        return 0
    forward_class = language.Qwen4ExpBatchInvariantForward
    residual_class = language.Qwen4ExpGatedResidual
    if not hasattr(forward_class, "_hyper_connection"):
        return 0
    # Resolved here, not per call: this runs on the decode hot path, 80 times
    # per token on a 40-layer model, and must not fail mid-generation.
    pointwise = language._qwen4_hyper_pointwise  # pyright: ignore[reportPrivateImportUsage, reportPrivateUsage]

    if not getattr(forward_class, "_applerum_hyper_fusion_installed", False):
        original = forward_class._hyper_connection

        def _hyper_connection(self, module, hidden_states):
            pack = getattr(module, "_applerum_hyper_fusion", None)
            if (
                pack is None
                or not _is_single_token(hidden_states)
                or not pack_is_current(pack, module)
            ):
                return original(self, module, hidden_states)
            return fused_hyper_connection(self, module, hidden_states, pointwise)

        setattr(forward_class, "_hyper_connection", _hyper_connection)
        setattr(forward_class, "_applerum_hyper_fusion_installed", True)
        # Kept for tests that compare against the shipped forward.
        setattr(forward_class, "_applerum_hyper_fusion_original", original)

    fused = 0
    unmergeable = 0
    for module in model.modules():
        if module.__class__ is not residual_class:
            continue
        if "block_inject_weight" not in module:
            # The final stream mixer has no injection gate: one projection.
            continue
        pack = getattr(module, "_applerum_hyper_fusion", None)
        if pack is not None and pack_is_current(pack, module):
            fused += 1
            continue
        # An optional speed-up must never fail a load: if a release changes a
        # layer so the merge raises, serve that model unfused.
        try:
            pack = merge_quantized_rows(
                module.input_mix_weight_down, module.block_inject_weight
            )
        except Exception:
            pack = None
            unmergeable += 1
        if pack is None:
            if "_applerum_hyper_fusion" in module:
                delattr(module, "_applerum_hyper_fusion")
            continue
        setattr(module, "_applerum_hyper_fusion", pack)
        fused += 1
    if unmergeable:
        logger.warning(
            "qwen4 decode fusion: %d hyper-connections could not be merged and "
            "are served unfused",
            unmergeable,
        )
    return fused
