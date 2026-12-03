"""Workarounds for mlx-vlm bugs that corrupt output, applied at VLM load."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from olmlx.engine.prompt_cache.checkpoint import leaf_cache_layers

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_original_trim_amount: Callable[[list[Any], int], int | None] | None = None


def _leaf_cached_len(kv_cache: list[Any]) -> int:
    """Tokens the cache holds, read from the layers inside each ``CacheList``."""
    longest = 0
    for layer in leaf_cache_layers(kv_cache):
        offset = getattr(layer, "offset", 0)
        if isinstance(offset, int):
            longest = max(longest, offset)
    return longest


def _guarded_trim_amount(kv_cache: list[Any], prefix_len: int) -> int | None:
    """mlx-vlm's ``_prefix_cache_trim_amount``, also correct for ``CacheList``.

    mlx-vlm (through 0.8.2) reads the cached length from each top-level
    entry's ``offset``. A ``CacheList`` has none, so a layout made only of
    them (Inkling 2: attention plus conv state per layer visit) reads as
    empty and "needs no trim". mlx-vlm then appends the new prompt's suffix
    to the whole previous conversation, and the model answers from both.
    """
    assert _original_trim_amount is not None
    result = _original_trim_amount(kv_cache, prefix_len)
    if result != 0:
        return result
    n_drop = max(0, _leaf_cached_len(kv_cache) - prefix_len)
    if not n_drop:
        return 0
    from mlx_vlm.generate.dispatch import _cache_fully_retained

    if not all(c.is_trimmable() and _cache_fully_retained(c) for c in kv_cache):
        return None
    return n_drop


def install_prefix_trim_guard() -> None:
    """Route mlx-vlm's prefix-reuse decision through :func:`_guarded_trim_amount`.

    ``stream_generate`` calls the function through its module global, so
    replacing that name is enough. Idempotent.
    """
    global _original_trim_amount
    try:
        from mlx_vlm.generate import dispatch

        original = dispatch._prefix_cache_trim_amount
        dispatch._cache_fully_retained  # noqa: B018 - the guard needs it too
    except (ImportError, AttributeError):
        logger.warning(
            "mlx-vlm's prefix-reuse helpers moved; the CacheList guard is not "
            "installed and prompt-cache reuse on such models may be wrong"
        )
        return
    with _lock:
        if original is _guarded_trim_amount:
            return
        _original_trim_amount = original
        dispatch._prefix_cache_trim_amount = _guarded_trim_amount  # pyright: ignore[reportPrivateImportUsage]
