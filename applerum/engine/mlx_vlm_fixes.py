"""Workarounds for mlx-vlm bugs that corrupt output, applied at VLM load."""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Callable
from typing import Any

from applerum.engine.prompt_cache.checkpoint import leaf_cache_layers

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


_gemma4_original_call: Callable[..., Any] | None = None
_PLI_SPAN_ATTR = "_applerum_per_layer_span"


def _cache_offset(cache: Any) -> int:
    """The token count mlx-vlm's Gemma 4 reads from a cache list."""
    for layer in cache or ():
        if layer is not None and hasattr(layer, "offset"):
            return int(layer.offset)
    return 0


def _gemma4_guarded_call(
    self: Any,
    inputs: Any = None,
    inputs_embeds: Any = None,
    mask: Any = None,
    cache: Any = None,
    per_layer_inputs: Any = None,
    **kwargs: Any,
) -> Any:
    """``Gemma4TextModel.__call__`` with the per-layer inputs sliced correctly.

    Gemma 4 E2B/E4B add a per-layer token embedding to every layer. mlx-vlm
    computes them once per prompt and each prefill chunk slices its rows out,
    starting at ``min(cache offset, rows - chunk length)``. That assumes row 0
    is prompt position 0. On a prefix hit the rows cover only the new suffix,
    so the start comes out as 1 and every prompt token after the shared
    prefix is given the next token's embedding ("23C" was read back as "3C").

    Row 0 belongs to the position the cache was at when the array was first
    seen, so remember that and slice from there. The array is held by a
    weak reference: it is as long as the prompt.
    """
    assert _gemma4_original_call is not None
    if per_layer_inputs is not None:
        length = (inputs if inputs_embeds is None else inputs_embeds).shape[1]
        if per_layer_inputs.shape[1] != length:
            offset = _cache_offset(cache)
            span = self.get(_PLI_SPAN_ATTR)
            if span is None or span[0]() is not per_layer_inputs:
                span = (weakref.ref(per_layer_inputs), offset)
                self[_PLI_SPAN_ATTR] = span
            start = offset - span[1]
            if 0 <= start and start + length <= per_layer_inputs.shape[1]:
                per_layer_inputs = per_layer_inputs[:, start : start + length]
    return _gemma4_original_call(
        self,
        inputs=inputs,
        inputs_embeds=inputs_embeds,
        mask=mask,
        cache=cache,
        per_layer_inputs=per_layer_inputs,
        **kwargs,
    )


def install_gemma4_per_layer_guard() -> None:
    """Route mlx-vlm's Gemma 4 text model through :func:`_gemma4_guarded_call`.
    Idempotent."""
    global _gemma4_original_call
    try:
        from mlx_vlm.models.gemma4.language import Gemma4TextModel
    except ImportError:
        logger.debug("mlx-vlm has no gemma4 text model; per-layer guard not installed")
        return
    with _lock:
        if Gemma4TextModel.__call__ is _gemma4_guarded_call:
            return
        _gemma4_original_call = Gemma4TextModel.__call__
        Gemma4TextModel.__call__ = _gemma4_guarded_call  # pyright: ignore[reportAttributeAccessIssue]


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
