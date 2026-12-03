"""Message-boundary checkpoint primitives for the prompt cache."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

import mlx.core as mx

SegmentRole = Literal["system", "user", "assistant", "tool", "developer"]


@dataclass(frozen=True)
class Segment:
    """One contiguous run of tokens belonging to a single chat message."""

    tokens: list[int]
    role: SegmentRole


@dataclass(frozen=True)
class SegmentedPrompt:
    """A prompt split into per-message segments, in submission order.

    ``trailing_tokens`` counts the template tokens after the final message's
    end-of-message marker (the generation prompt, e.g. Qwen's
    ``\\n<|im_start|>assistant\\n``). They are part of the last segment so
    ``flatten()`` equals the full prompt, but the next turn replaces them
    with the reply, so the end of the final message is the deepest point a
    follow-up request shares with this one. A prompt ending inside an open
    model turn (Gemma 4 after a tool call) has no generation prompt; the next
    request extends it verbatim, so it records the one token the drive leaves
    to ``stream_generate`` instead.
    """

    segments: list[Segment]
    trailing_tokens: int = 0

    def final_message_end(self) -> int | None:
        """Offset just past the final message's end-of-message marker, or
        ``None`` when nothing follows it (no generation prompt detected)."""
        if self.trailing_tokens <= 0 or not self.segments:
            return None
        return self.total_tokens - self.trailing_tokens

    def snapshot_points(
        self, already_covered: int = 0, *, include_first_segment: bool = True
    ) -> list[tuple[int, SegmentRole]]:
        """Offsets to snapshot the cache at while prefilling past
        ``already_covered``, shallowest first, each with the role of the
        segment it ends. Both prefill drives (plain and speculative) use it.

        When a generation prompt follows the final message, the deepest point
        is the end of that message: the next turn keeps it verbatim and only
        replaces the generation prompt with the reply, so a snapshot there
        leaves just the reply and the new message to prefill. A cold start
        (``already_covered == 0``) then also keeps the end of the first
        segment, the system prompt or template-injected tools block that every
        new conversation with the same setup shares, unless
        ``include_first_segment`` is False (a trimmable cache can serve that
        prefix from any deeper snapshot).

        With no generation prompt detected, the only point is the deepest
        interior message boundary (the pre-#780 rule), and
        ``include_first_segment`` has no effect. Offsets are always strictly
        inside ``(already_covered, total_tokens)``.
        """
        total = self.total_tokens
        boundaries = self.boundary_offsets()
        end = self.final_message_end()
        if end is not None and already_covered < end < total:
            points: list[tuple[int, SegmentRole]] = []
            first_end = boundaries[0]
            if include_first_segment and already_covered == 0 and first_end < end:
                points.append((first_end, self.segments[0].role))
            points.append((end, self.segments[-1].role))
            return points
        interior: tuple[int, SegmentRole] | None = None
        for boundary, seg in zip(boundaries, self.segments, strict=True):
            if already_covered < boundary < total:
                interior = (boundary, seg.role)
        return [interior] if interior is not None else []

    @property
    def total_tokens(self) -> int:
        return sum(len(s.tokens) for s in self.segments)

    def flatten(self) -> list[int]:
        out: list[int] = []
        for s in self.segments:
            out.extend(s.tokens)
        return out

    def boundary_offsets(self) -> list[int]:
        """Cumulative end-offset for each segment.

        Empty list when there are no segments. The last value equals
        ``total_tokens``.
        """
        out: list[int] = []
        running = 0
        for s in self.segments:
            running += len(s.tokens)
            out.append(running)
        return out


def leaf_cache_layers(cache: list[Any]) -> list[Any]:
    """The cache objects that hold state, with each ``CacheList`` expanded.

    mlx-lm wraps several caches for one layer in a ``CacheList`` (DeepSeek
    V3.2 and GigaChat 4 attention: the MLA latents plus the sparse indexer's
    keys). Matched by class name like the allowlists, so a mock can't match.
    """
    leaves: list[Any] = []
    for layer in cache:
        if type(layer).__name__ == "CacheList":
            leaves.extend(leaf_cache_layers(list(layer.caches)))
        else:
            leaves.append(layer)
    return leaves


def flatten_cache_state(cache: list[Any]) -> list[Any]:
    """Return the flat list of state arrays across all cache layers.

    Most mlx-lm cache classes expose ``.state`` as a tuple ``(keys, values)``;
    ``ArraysCache`` exposes it as a list. Flattening is needed because
    ``mx.eval`` on a list-of-tuples-of-arrays would walk the PyTree as a
    generic container — fine in current MLX but brittle if a layer ever
    exposes a non-list/tuple container (dict, dataclass) whose internal
    arrays mx.eval would silently skip.

    Used by ``snapshot_cache_for_persistence`` and by callers that need
    to ``mx.eval`` the cache state in-place (e.g. mid-prefill flushes).
    """
    states: list[Any] = []
    for layer in cache:
        state = layer.state
        if isinstance(state, tuple):
            states.extend(state)
        else:
            states.append(state)
    return states


def materialize_restored_cache(cache: list[Any]) -> None:
    """Eager-eval a cache freshly read by ``load_prompt_cache`` (#757).

    ``mx.load`` + ``from_state`` leave lazy load ops bound to the reading
    thread's stream (an ``asyncio.to_thread`` pool thread). The first forward
    on the generation thread would raise ``no Stream`` after the disk file was
    already unlinked, losing the cache and failing the request. Materialized
    leaves carry no stream binding, so they are safe on any thread.
    ``flatten_cache_state`` keeps an ``ArraysCache``'s list-valued state
    nested, so walk lists/tuples down to the ``mx.array`` leaves (skipping its
    ``None`` slots).
    """
    leaves: list[mx.array] = []

    def _collect(value: Any) -> None:
        if isinstance(value, mx.array):
            leaves.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                _collect(item)

    _collect(flatten_cache_state(cache))
    if leaves:
        mx.eval(leaves)


def snapshot_cache_for_persistence(
    cache: list[Any],
    *,
    eager_eval: bool,
) -> list[Any]:
    """Return a thread-safe deep copy of a prompt cache.

    When ``eager_eval`` is True, all layer state arrays are materialized
    via ``mx.eval`` before the deep copy. This closes issue #284: the
    ``gated_delta_kernel`` outputs in ``ArraysCache`` carry a lazy graph
    bound to the originating worker thread's Metal stream. Evaluating
    eagerly produces concrete arrays whose evaluation is thread-independent,
    so the snapshot can be reused from any worker thread on a later request.

    Args:
        cache: List of mlx-lm cache layer objects (one per model layer).
        eager_eval: If True, materialize each layer's ``state`` before copy.
            Set this for caches whose layers include ``ArraysCache`` or
            other types known to produce lazy outputs bound to a Metal stream.
            For pure ``KVCache``/``QuantizedKVCache`` layouts the deep copy
            alone is sufficient and ``eager_eval=False`` saves the eval cost.
    """
    if eager_eval:
        states = flatten_cache_state(cache)
        if states:
            mx.eval(states)
    snapshot = copy.deepcopy(cache)
    if eager_eval:
        _pin_snapshot_state(snapshot)
    return snapshot


def _pin_snapshot_state(snapshot: list[Any]) -> None:
    """Materialize each layer's ``.state`` on THIS thread and pin it so a
    later ``.state`` access — possibly from a different worker thread —
    returns already-materialized arrays instead of rebuilding a lazy slice.

    Under mlx's thread-local streams (mlx >= 0.31.2, #499), evaluating a
    lazy graph requires the stream of the thread that *built* the graph.
    A step-based cache layer (``KVCache``, ``QuantizedKVCache``, ...)
    over-allocates in ``step``-sized chunks, so its ``.state`` property
    rebuilds a fresh ``[..., :offset, :]`` slice op on *every* access
    whenever ``offset`` doesn't exactly fill the buffer — even if the
    buffer itself is fully materialized. Evaluating that fresh slice on a
    thread other than the one that built it reproduces the #284 hazard
    this function exists to close, so it isn't enough to eval before the
    deepcopy: the deepcopy's ``.state`` must also be pre-built here, once,
    on the creating thread.

    For layer types with a working ``state`` setter (the ``KVCache``
    family), writing the evaluated, exact-length tuple back trims the
    backing buffer to ``offset`` — the property's own fast path
    (``offset == keys.shape[2]``) then returns the raw, already-
    materialized arrays on every later access, building no op at all.
    ``TurboQuantKVCache`` deliberately rejects ``state`` writes (it does
    not support restoration), so it exposes ``_pin_state_to_offset``
    instead to trim its packed buffers the same way.
    """
    # Pin the leaves: a ``CacheList``'s own state is a list of fresh slices
    # of its members' buffers, and it has nothing to pin them on.
    for layer in leaf_cache_layers(snapshot):
        state = layer.state
        if not state:
            continue
        if isinstance(state, tuple):
            mx.eval(state)
            offset = getattr(layer, "offset", None)
            try:
                layer.state = state
            except NotImplementedError:
                pass
            else:
                # mlx-vlm's ``AttentionSinkKVCache`` (Inkling 2) sets
                # ``offset`` to the number of rows written back. For a
                # windowed layer that is the window, not the tokens seen.
                if isinstance(offset, int) and getattr(layer, "offset", None) != offset:
                    layer.offset = offset
        else:
            mx.eval(state)
            pin = getattr(layer, "_pin_state_to_offset", None)
            if pin is not None:
                pin()
