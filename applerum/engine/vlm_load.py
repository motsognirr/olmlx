"""Single chokepoint for loading models through mlx-vlm.

Every ``mlx_vlm.load`` call in applerum goes through :func:`load_vlm` so that
load-time workarounds for upstream regressions are applied exactly once and
structurally — a new call site cannot forget them.
``tests/test_vlm_load.py`` enforces the invariant with a source grep.
"""

from __future__ import annotations

import logging
from typing import Any

from applerum.config import settings

logger = logging.getLogger(__name__)


def load_vlm(path: str, **kwargs: Any) -> tuple[Any, Any]:
    """``mlx_vlm.load`` with applerum's load-time workarounds applied.

    Returns ``(model, processor)`` exactly like ``mlx_vlm.load``.
    """
    import mlx_vlm

    # Function-local import: model_manager imports this module (lazily), so a
    # top-level import back would form a cycle. Matches flash.prepare's pattern.
    from applerum.engine.model_manager import _materialize_module_buffers

    from applerum.engine.qwen4_exp_ple import (
        ensure_external_ple_view,
        install_mlx_vlm_hook,
        uses_external_ple,
    )

    # Qwen4-Exp: serve the ~30 GiB n-gram (PLE) tables by mmap row lookup
    # instead of wiring them as parameters (see engine/qwen4_exp_ple.py).
    view = ensure_external_ple_view(path)
    if view is not None:
        path = str(view)
    # 8-bit views are served by applerum's own table, not mlx-vlm's. Checked on
    # the final path so a view directory loaded directly is covered too.
    if uses_external_ple(path):
        install_mlx_vlm_hook()
    # mlx-vlm reuses a stale ``CacheList`` cache untrimmed (Inkling 2), and on
    # a prefix hit misaligns Gemma 4 E2B/E4B's per-layer token embeddings.
    from applerum.engine.mlx_vlm_fixes import (
        install_gemma4_per_layer_guard,
        install_prefix_trim_guard,
    )

    install_prefix_trim_guard()
    install_gemma4_per_layer_guard()
    # Qwen4 checkpoints converted with mlx-lm (the plain mlx-community
    # ``Qwen4-35B-A3B-Nbit`` repos) use another weight layout than mlx-vlm reads.
    from applerum.engine.qwen4_mlx_lm_layout import install_qwen4_mlx_lm_layout_hook

    install_qwen4_mlx_lm_layout_hook()
    # Converted Edge0 packs: FP8 n-gram table hook + a non-strict load (their
    # routed experts live in the pack's experts.bin, not the safetensors).
    from applerum.engine.edge0.loader import prepare_mlx_vlm_load

    kwargs = {**prepare_mlx_vlm_load(path), **kwargs}
    model, processor = mlx_vlm.load(path, **kwargs)  # pyright: ignore[reportPrivateImportUsage]
    # Materialize non-parameter buffers (scaled-RoPE ``_freqs``, ...) on THIS
    # (load) thread. mlx-vlm's parameter eval — like mlx-lm's — skips underscore
    # buffers, so left lazy they crash when first evaluated on the generation
    # worker thread (#499). Only touches small computed constants, never the
    # (possibly intentionally-lazy) weights. Covers the main VLM path plus the
    # lm-then-vlm / flash / flash-MoE VLM fallbacks that all route through here.
    _materialize_module_buffers(model)
    # Qwen4: one projection instead of two per hyper-connection on the
    # single-token decode path (engine/qwen4_decode_fusion.py). The merged
    # weights are built and evaluated here, on the load thread.
    if settings.qwen4_decode_fusion is True:
        from applerum.engine.qwen4_decode_fusion import install_qwen4_decode_fusion

        # Optional speed-up: nothing here may fail the load.
        try:
            fused = install_qwen4_decode_fusion(model)
        except Exception:  # pragma: no cover - guards against mlx-vlm drift
            logger.warning(
                "qwen4 decode fusion: could not be installed; the model is "
                "served unfused",
                exc_info=True,
            )
        else:
            if fused:
                logger.info("qwen4 decode fusion: %d hyper-connections fused", fused)
    return model, processor
