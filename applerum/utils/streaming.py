import asyncio
import logging
import threading
import time
import traceback
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Callable, cast

logger = logging.getLogger(__name__)


# NOTE: the streaming thinking-block stripper that used to live here moved to
# ``applerum/routers/thinking_split.py`` (issue #471) — one state machine now
# backs the Ollama splitter, the OpenAI stripper, and the Anthropic
# content-block emitter.


async def safe_ndjson_stream(
    source, format_chunk, format_error, log, log_prefix="streaming"
):
    """Wrap an async source with error handling and guaranteed cleanup.

    Args:
        source: Async iterator to consume (must support aclose()).
        format_chunk: Callable(item) -> ``str | list[str] | None`` for each
            yielded item.  Return ``None`` to skip an item; return a list to
            emit multiple NDJSON lines for a single source item (the
            terminal done chunk on the Ollama chat path uses this to flush a
            trailing thinking-detect buffer alongside the done marker).
        format_error: Callable(Exception) -> str for error formatting.
        log: Logger instance for error reporting.
        log_prefix: Prefix for error log messages.
    """
    try:
        async for item in source:
            # Note: format_chunk exceptions are also caught below.  This is
            # intentional — once streaming has started the HTTP status is 200,
            # so the best we can do is emit an error payload and log it.
            formatted = format_chunk(item)
            if formatted is None:
                continue
            if isinstance(formatted, list):
                for line in formatted:
                    # Defensive: drop ``None`` items even though the
                    # documented element type is ``str``.  Cheap to filter
                    # here so a future caller returning ``[None, "ok"]``
                    # doesn't propagate ``None`` into Starlette's writer.
                    if line is not None:
                        yield line
            else:
                yield formatted
    except Exception as exc:
        log.error("Error during %s: %s", log_prefix, exc, exc_info=True)
        try:
            yield format_error(exc)
        except Exception:
            log.error(
                "format_error raised during %s error handling",
                log_prefix,
                exc_info=True,
            )
    finally:
        # When called via aclose() (client disconnect), GeneratorExit is
        # swallowed after this cleanup completes — the intended behaviour.
        await source.aclose()


@dataclass
class StreamToken:
    text: str
    token: int | None
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    finish_reason: str | None = None


_SENTINEL = object()
_ERROR_KEY = "__error__"
_QUEUE_PUT_TIMEOUT = 10.0  # seconds
_has_prefill_callback: bool | None = None


class CancellableStream:
    """Async iterable wrapping a sync generator in a background thread.

    Provides cancellation via a threading.Event and drain_and_join() to wait
    for the background thread to finish (ensuring Metal operations complete
    before releasing locks).
    """

    def __init__(
        self,
        gen_factory: Callable[[threading.Event], Generator],
        is_vlm: bool = False,
        trace_context: Any = None,
    ):
        """
        Args:
            gen_factory: Called with a cancel_event; should return a generator
                         that yields response objects with text/token/etc attrs.
            is_vlm: Whether the model is a VLM (affects which generation_stream to sync).
            trace_context: Optional captured OTel context to re-attach inside the
                worker thread so spans opened there (e.g. flash weight loads) nest
                under the request trace. ``None`` (the default / tracing-off) is a
                no-op.
        """
        self._gen_factory = gen_factory
        self._is_vlm = is_vlm
        self._trace_context = trace_context
        self._cancel_event = threading.Event()
        self._stream_done = threading.Event()
        # Queue items are one of: a StreamToken, an error dict, or _SENTINEL.
        self._queue: asyncio.Queue[StreamToken | dict[str, Any] | object] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def start(self):
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=32)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def cancel(self):
        self._cancel_event.set()

    def _run(self):
        from applerum.utils import tracing as _tracing

        # Re-attach the request's OTel context (captured on the calling
        # coroutine) so any spans opened in this worker thread nest under the
        # request trace. No-op when tracing is off or no context was passed.
        _trace_token = _tracing.attach_context(self._trace_context)
        gen = None
        try:
            gen = self._gen_factory(self._cancel_event)
            for resp in gen:
                if self._cancel_event.is_set():
                    break
                tok = StreamToken(
                    text=resp.text,
                    token=getattr(resp, "token", None),
                    prompt_tokens=resp.prompt_tokens,
                    generation_tokens=resp.generation_tokens,
                    prompt_tps=resp.prompt_tps,
                    generation_tps=resp.generation_tps,
                    finish_reason=getattr(resp, "finish_reason", None),
                )
                try:
                    asyncio.run_coroutine_threadsafe(
                        self._queue.put(tok), self._loop
                    ).result(timeout=_QUEUE_PUT_TIMEOUT)
                except Exception:
                    # The consumer/event loop is gone (e.g. client disconnect
                    # mid-stream) or the put timed out. Stop generating; the
                    # finally block below still runs clean GPU teardown. Logged
                    # at debug since this is a routine teardown path, not an error.
                    logger.debug(
                        "CancellableStream: queue put failed, ending generation",
                        exc_info=True,
                    )
                    break
        except Exception as exc:
            tb = traceback.format_exc()
            try:
                asyncio.run_coroutine_threadsafe(
                    self._queue.put(
                        {
                            _ERROR_KEY: str(exc),
                            "__exc_type__": type(exc).__name__,
                            "__traceback__": tb,
                        }
                    ),
                    self._loop,
                ).result(timeout=_QUEUE_PUT_TIMEOUT)
            except Exception:
                pass
        finally:
            # Explicitly close the generator FIRST — this triggers
            # wired_limit.__exit__ inside mlx_lm/mlx_vlm which calls
            # mx.synchronize(generation_stream), ensuring all GPU work on
            # the generation stream completes before we signal done.
            if gen is not None:
                try:
                    gen.close()
                except Exception:
                    pass
                gen = None

            # Release the factory closure which captures model, tokenizer,
            # and prompt — these can be large and should not be pinned by
            # the stream object after the thread exits.
            self._gen_factory = None

            # Sync this thread's generation stream and default stream. Under
            # mlx >= 0.31.2 ``generation_stream`` is a ThreadLocalStream
            # proxy resolving per-thread — importing and syncing it HERE, on
            # the worker thread that ran all the GPU work, fences exactly
            # the stream that work was enqueued on. This worker-side sync
            # plus the thread join in drain_and_join are the only completion
            # barrier; the event-loop thread never syncs generation streams
            # (#499).
            try:
                import mlx.core as mx

                if self._is_vlm:
                    from mlx_vlm.generate import generation_stream
                else:
                    from mlx_lm.generate import generation_stream
                mx.synchronize(generation_stream)
                mx.synchronize()  # default stream too
            except Exception:
                try:
                    import mlx.core as mx

                    mx.synchronize()
                except Exception:
                    pass

            # Signal completion before posting sentinel
            self._stream_done.set()

            try:
                asyncio.run_coroutine_threadsafe(
                    self._queue.put(_SENTINEL), self._loop
                ).result(timeout=_QUEUE_PUT_TIMEOUT)
            except Exception:
                pass

            # Detach the OTel context last, after all worker-thread work.
            _tracing.detach_context(_trace_token)

    async def drain_and_join(self, timeout: float = 60.0):
        """Drain remaining items from the queue and wait for the thread to finish.

        IMPORTANT: This must wait for the thread to truly finish before returning,
        otherwise Metal operations from the dying thread can overlap with a new
        inference, causing '[_MTLCommandBuffer addCompletedHandler:] failed assertion'.

        Args:
            timeout: Maximum total seconds to wait across drain loop and thread join.
                     If exceeded, logs an error and returns (potential GPU resource leak).
        """
        self._cancel_event.set()
        deadline = time.monotonic() + timeout

        # If the stream already finished (sentinel posted), skip queue draining.
        # This avoids the 10s timeout when the sentinel was already consumed
        # by the async for loop (causing StopAsyncIteration).
        if not self._stream_done.is_set() and self._queue is not None:
            # Drain the queue until we see the sentinel.
            # Keep waiting as long as the background thread is alive and time remains.
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self._thread is not None and self._thread.is_alive():
                        logger.warning(
                            "drain_and_join: drain loop timed out after %.1fs, "
                            "thread still alive — proceeding to join",
                            timeout,
                        )
                    else:
                        logger.debug(
                            "drain_and_join: drain timed out but thread already exited"
                        )
                    break
                try:
                    wait_time = min(10.0, remaining)
                    item = await asyncio.wait_for(self._queue.get(), timeout=wait_time)
                    if item is _SENTINEL:
                        break
                except asyncio.TimeoutError:
                    if self._thread is None or not self._thread.is_alive():
                        break
                    # Thread still running (e.g. long prefill) — keep waiting
                    logger.debug(
                        "drain_and_join: thread still alive, continuing to wait"
                    )
                    continue

        if self._thread is not None:
            remaining = deadline - time.monotonic()
            join_attempted = remaining > 0
            if join_attempted:
                try:
                    await asyncio.to_thread(self._thread.join, remaining)
                except Exception:
                    pass
            if self._thread.is_alive():
                if join_attempted:
                    logger.error(
                        "drain_and_join: thread still alive after %.1fs timeout — "
                        "potential GPU resource leak. The background inference thread "
                        "could not be stopped, which may cause Metal errors on the "
                        "next inference.",
                        timeout,
                    )
                else:
                    logger.error(
                        "drain_and_join: drain loop exhausted %.1fs budget, join skipped "
                        "— thread still alive, potential GPU resource leak.",
                        timeout,
                    )

    def __aiter__(self):
        return self

    async def __anext__(self) -> StreamToken:
        assert self._queue is not None
        item = await self._queue.get()
        if item is _SENTINEL:
            raise StopAsyncIteration
        if isinstance(item, dict) and _ERROR_KEY in item:
            exc_type = item.get("__exc_type__", "RuntimeError")
            tb = item.get("__traceback__", "")
            if tb:
                logger.error(
                    "Inference error (%s): %s\n%s", exc_type, item[_ERROR_KEY], tb
                )
            raise RuntimeError(f"{exc_type}: {item[_ERROR_KEY]}")
        return cast(StreamToken, item)


def _make_prefill_progress(
    cancel_event: threading.Event,
    memory_limit: int = 0,
    mx_module: Any = None,
) -> Callable[[float], bool]:
    """Create a prefill progress callback that checks cancellation and memory.

    Note: when the callback aborts prefill by returning False, mlx_lm stops
    early and the client receives a truncated (likely empty) 200 response.
    The bool return contract doesn't allow surfacing an error. The pre-flight
    check in inference.py handles the common case with a clean 503; this
    callback is a last-resort safety net for inaccurate estimates.

    Args:
        cancel_event: Threading event to signal cancellation.
        memory_limit: Metal memory limit in bytes. 0 disables memory checking.
        mx_module: The mlx.core module (injectable for testing).

    Returns:
        Callback that returns False to abort prefill.
    """
    # Resolve mx once at creation time, not per-callback invocation
    if mx_module is None and memory_limit > 0:
        import mlx.core as mx_module
    last_check_progress = -0.05  # trigger check on first callback invocation

    def _prefill_progress(progress: float) -> bool:
        nonlocal last_check_progress
        if cancel_event.is_set():
            return False
        # Check memory periodically (every ~5% progress)
        if memory_limit > 0 and progress - last_check_progress >= 0.05:
            last_check_progress = progress
            try:
                current = mx_module.get_active_memory() + mx_module.get_cache_memory()
                if current > memory_limit:
                    logger.warning(
                        "Aborting prefill at %.0f%%: Metal memory %.1f GB exceeds limit %.1f GB",
                        progress * 100,
                        current / 1024**3,
                        memory_limit / 1024**3,
                    )
                    return False
            except Exception:
                logger.debug(
                    "Prefill memory check failed at %.0f%%",
                    progress * 100,
                    exc_info=True,
                )
        return True

    return _prefill_progress


def materialize_lazy_cache_state(cache: Any) -> None:
    """Force-evaluate any lazy, thread-bound packed state in a prompt cache.

    Duck-typed dispatcher: calls ``ensure_state_materialized`` on every cache
    layer that exposes it (only ``TurboQuantKVCache`` does — its packed buffers
    are write-only during generation and stay bound to the generating worker
    thread's Metal stream; see ``TurboQuantKVCache.ensure_state_materialized``).
    Must be called ON the generation worker thread, after generation, before
    the cache can be stored and reused from another thread. Plain KVCache /
    Spectral / Shard / ArraysCache layers lack the method and are skipped —
    their fetch path already reads (and thus materializes) their packed state.

    Mirrors ``_shed_transient_buffers``'s duck-typed dispatch (store.py).
    """
    for layer in cache or ():
        fn = getattr(layer, "ensure_state_materialized", None)
        if callable(fn):
            fn()


def _cache_needs_materialize(cache: Any) -> bool:
    """True iff any cache layer exposes ``ensure_state_materialized``.

    Lets ``gen_factory`` skip wrapping the generator (and its per-token frame
    overhead) for the common case of a plain, non-lazy cache or no cache.
    """
    return any(
        callable(getattr(layer, "ensure_state_materialized", None))
        for layer in cache or ()
    )


def generation_caches(gen_kwargs: dict[str, Any]) -> list[Any]:
    """The caches a ``stream_generate`` call may generate into.

    The passed ``prompt_cache``, plus — for mlx-vlm — the cache held by
    ``prompt_cache_state``, which mlx-vlm swaps in (and trims) instead on a
    prefix hit. Both are finalized after generation.
    """
    state = gen_kwargs.get("prompt_cache_state")
    return [gen_kwargs.get("prompt_cache"), getattr(state, "cache", None)]


def release_transient_cache_buffers(cache: Any) -> None:
    """Drop recoverable full-precision side buffers (TurboQuant/KVarN).

    The text store does this at its insert chokepoint
    (``_shed_transient_buffers``); mlx-vlm's ``PromptCacheState`` has none, so
    the VLM path sheds at end of generation instead. The next
    ``update_and_fetch`` rebuilds the buffers from the packed state. Must run
    after ``materialize_lazy_cache_state``. Duck-typed like it.
    """
    for layer in cache or ():
        fn = getattr(layer, "release_dequant_buffers", None)
        if callable(fn):
            fn()


def finalize_generation_caches(caches: list[Any], *, shed: bool) -> None:
    """Materialize (and, when ``shed``, drop the side buffers of) ``caches``.

    Runs on the generating worker after generation — including after a
    failure, since a cache mlx-vlm reused in place stays in its store.
    """
    for cache in caches:
        materialize_lazy_cache_state(cache)
        if shed:
            release_transient_cache_buffers(cache)


def materialize_recurrent_state(cache: Any) -> None:
    """Eval the ``ArraysCache`` state of a VLM cache, also inside a ``CacheList``.

    Inkling 2 keeps each layer's short-convolution window there. The window a
    step writes is not an input of that step's logits, so the per-token eval
    leaves the last one lazy and bound to the generating worker. mlx-vlm keeps
    the cache in its ``PromptCacheState`` and resumes it on the next request's
    worker, where evaluating it raises ``no Stream``. Must run on the
    generating worker. Key/value arrays are left alone: they feed the logits,
    and evaluating their ``state`` slices would copy the whole cache.
    """
    import mlx.core as mx

    from applerum.engine.prompt_cache.checkpoint import leaf_cache_layers

    leaves: list[Any] = []

    def _collect(value: Any) -> None:
        if isinstance(value, mx.array):
            leaves.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                _collect(item)

    for layer in leaf_cache_layers(list(cache or ())):
        if type(layer).__name__ == "ArraysCache":
            _collect(layer.state)
    if leaves:
        mx.eval(leaves)


def finalize_vlm_generation_caches(gen_kwargs: dict[str, Any]) -> None:
    """Finalize the caches an mlx-vlm generation left behind.

    Reads ``generation_caches`` now, not before generating: on a cold
    prefill mlx-vlm builds a new cache and only puts it in the
    ``PromptCacheState`` when the generation ends.
    """
    caches = generation_caches(gen_kwargs)
    finalize_generation_caches(caches, shed=True)
    for cache in caches:
        materialize_recurrent_state(cache)


def _finalize_vlm_caches(gen: Any, gen_kwargs: dict[str, Any]) -> Any:
    """Wrap ``gen`` so :func:`finalize_vlm_generation_caches` runs when it ends,
    on the generating worker, on exhaustion and on ``gen.close()`` alike.

    Returns ``gen`` unwrapped when the request carries no cache to finalize.
    Which layers the cache will have can't be asked here: on a cold prefill
    mlx-vlm builds it during the generation.
    """
    if (
        gen_kwargs.get("prompt_cache") is None
        and gen_kwargs.get("prompt_cache_state") is None
    ):
        return gen

    def _finalizing():
        try:
            yield from gen
        finally:
            finalize_vlm_generation_caches(gen_kwargs)

    return _finalizing()


def _finalize_lazy_caches(gen: Any, caches: list[Any], *, shed: bool) -> Any:
    """Wrap ``gen`` so lazy-state ``caches`` are finalized when it ends.

    The wrapper's ``finally`` runs on the generating worker on both exhaustion
    and ``gen.close()`` (cancel), and ``mx.eval`` blocks until done, so the
    buffers are materialized leaves before the worker returns. Returns ``gen``
    unwrapped (no per-token frame overhead) when no cache needs it.
    """
    caches = [c for c in caches if _cache_needs_materialize(c)]
    if not caches:
        return gen

    def _finalizing():
        try:
            yield from gen
        finally:
            finalize_generation_caches(caches, shed=shed)

    return _finalizing()


def async_mlx_stream(
    model: Any,
    tokenizer: Any,
    prompt: str | list[int],
    max_tokens: int = 512,
    is_vlm: bool = False,
    images: list[str] | None = None,
    audio: list[str] | None = None,
    memory_limit: int = 0,
    trace_context: Any = None,
    deferred_prefill: Callable[[threading.Event | None], None] | None = None,
    **kwargs: Any,
) -> CancellableStream:
    """Bridge sync mlx_lm/mlx_vlm stream_generate into an async iterable.

    Returns a CancellableStream (started and ready to iterate).
    """

    # Cache the signature check on the event loop thread (not the background
    # inference thread where gen_factory runs) to avoid any GIL ambiguity.
    if not is_vlm:
        global _has_prefill_callback
        if _has_prefill_callback is None:
            import inspect

            import mlx_lm

            _has_prefill_callback = (
                "prompt_progress_callback"
                in inspect.signature(mlx_lm.stream_generate).parameters
            )
    # VLMs excluded: mlx_vlm.stream_generate doesn't support prompt_progress_callback.
    # VLMs still get the pre-flight check in inference.py before streaming starts.
    use_prefill_callback = not is_vlm and _has_prefill_callback

    def gen_factory(cancel_event: threading.Event):
        from applerum.engine.inference import _apply_seed

        _apply_seed(kwargs, consume=not is_vlm)

        if is_vlm:
            import mlx_vlm

            if deferred_prefill is not None:
                # Checkpoint path on a VLM (#745): the drive fills the
                # ``prompt_cache_state`` mlx-vlm then resumes from, on this
                # worker for the same thread-local stream as decode.
                deferred_prefill(cancel_event)
                if cancel_event is not None and cancel_event.is_set():
                    # Only a prefix was prefilled: don't decode from it (#761).
                    return _finalize_vlm_caches(iter(()), kwargs)

            gen = mlx_vlm.stream_generate(  # pyright: ignore[reportPrivateImportUsage]
                model,
                tokenizer,
                prompt=prompt,
                image=images,
                audio=audio,
                max_tokens=max_tokens,
                **kwargs,
            )
            # A ``kv_cache_quant`` VLM generates into a lazy-state cache too:
            # the fresh ``prompt_cache``, or on a prefix hit the cache mlx-vlm
            # reuses from ``prompt_cache_state`` (see ``generation_caches``).
            # Shed here: the VLM store has no shed-on-insert chokepoint.
            # Recurrent (conv) state is evaluated here too.
            return _finalize_vlm_caches(gen, kwargs)
        else:
            import mlx_lm

            if deferred_prefill is not None:
                # Checkpoint-path prefill, deferred from cache setup (event
                # loop) to here (generation worker) so prefill and decode
                # share this thread's thread-local generation_stream
                # (#284/#499).
                deferred_prefill(cancel_event)

            gen_kwargs = dict(prompt=prompt, max_tokens=max_tokens, **kwargs)
            gen_kwargs.pop("prompt_progress_callback", None)  # we control this below

            if (
                deferred_prefill is not None
                and cancel_event is not None
                and cancel_event.is_set()
            ):
                # Cancelled mid-prefill: the cache covers only a prefix of the
                # prompt, so don't decode from it (#761). Still finalize the
                # lazy-state caches on this worker.
                return _finalize_lazy_caches(
                    iter(()), generation_caches(gen_kwargs), shed=False
                )

            if use_prefill_callback:
                gen_kwargs["prompt_progress_callback"] = _make_prefill_progress(
                    cancel_event, memory_limit=memory_limit
                )

            gen = mlx_lm.stream_generate(model, tokenizer, **gen_kwargs)
            # Flat-path lazy-state caches (TurboQuant) leave their packed
            # buffers as a lazy graph bound to THIS worker thread's Metal
            # stream — ``update_and_fetch`` returns from a dequant side buffer,
            # so the packed writes never enter mlx-lm's per-token ``mx.eval``.
            # Materialize them on the generating worker before the cache is
            # stored and reused by a different worker thread (which would
            # otherwise crash: "no Stream(gpu, N) in current thread").
            # Not shed: the text store sheds at insert, after its store-time
            # trim (which needs no side buffer either way).
            return _finalize_lazy_caches(gen, generation_caches(gen_kwargs), shed=False)

    stream = CancellableStream(gen_factory, is_vlm=is_vlm, trace_context=trace_context)
    stream.start()
    return stream
