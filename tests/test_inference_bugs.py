"""Tests for inference engine bug fixes (#118, #119, #120, #123, #124, #125)."""

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

import applerum.engine.inference as _inf_mod
from applerum.engine.inference import (
    estimate_kv_cache_bytes,
    _inference_ref,
)
from applerum.engine.model_manager import LoadedModel


# ---------------------------------------------------------------------------
# Bug #118: active_refs race condition
# ---------------------------------------------------------------------------
class TestActiveRefsLock:
    """active_refs increments/decrements must be protected by a lock."""

    def test_inference_ref_uses_lock(self):
        """_inference_ref should use a threading.Lock, not bare +=/-=."""
        # Verify LoadedModel has _active_refs_lock
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        assert hasattr(real_lm, "_active_refs_lock"), (
            "LoadedModel must have _active_refs_lock (Bug #118)"
        )
        assert isinstance(real_lm._active_refs_lock, type(threading.Lock()))

        # Verify _inference_ref works with the lock
        with patch("applerum.engine.inference.parse_keep_alive", return_value=300.0):
            with _inference_ref(real_lm):
                assert real_lm.active_refs == 1
        assert real_lm.active_refs == 0

    def test_lock_excluded_from_equality_and_repr(self):
        """_active_refs_lock must not affect equality or repr."""
        from dataclasses import fields

        lock_field = next(
            f for f in fields(LoadedModel) if f.name == "_active_refs_lock"
        )
        assert lock_field.compare is False, "_active_refs_lock must have compare=False"
        assert lock_field.repr is False, "_active_refs_lock must have repr=False"
        # Lock should not appear in repr
        lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        assert "_active_refs_lock" not in repr(lm)

    def test_concurrent_inference_ref_no_race(self):
        """Concurrent _inference_ref calls must not lose increments/decrements."""
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        errors = []
        barrier = threading.Barrier(10)

        def worker():
            try:
                barrier.wait(timeout=5)
                with patch(
                    "applerum.engine.inference.parse_keep_alive", return_value=300.0
                ):
                    with _inference_ref(real_lm):
                        time.sleep(0.01)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"Errors in concurrent inference_ref: {errors}"
        assert real_lm.active_refs == 0, (
            f"active_refs should be 0 after all refs released, got {real_lm.active_refs}"
        )


# ---------------------------------------------------------------------------
# Bug #124: Token count and embeddings skip _inference_ref
# ---------------------------------------------------------------------------
class TestTokenCountUsesInferenceRef:
    """Anthropic token count endpoint must use _inference_ref, not manual active_refs."""

    @pytest.mark.asyncio
    async def test_anthropic_count_tokens_uses_inference_ref(self):
        """Token count endpoint should use _inference_ref context manager."""
        import applerum.routers.anthropic as anthropic_mod

        # Check that the source code does NOT contain manual active_refs manipulation
        import inspect

        source = inspect.getsource(anthropic_mod.anthropic_count_tokens)
        assert "lm.active_refs += 1" not in source, (
            "Token count endpoint must use _inference_ref, not manual active_refs += 1 (Bug #124)"
        )
        assert "lm.active_refs -= 1" not in source, (
            "Token count endpoint must use _inference_ref, not manual active_refs -= 1 (Bug #124)"
        )


class TestEmbeddingsUseInferenceRef:
    """generate_embeddings must use _inference_ref to prevent model eviction."""

    @pytest.mark.asyncio
    async def test_embeddings_uses_inference_ref(self):
        """generate_embeddings should wrap with _inference_ref."""
        import inspect

        source = inspect.getsource(_inf_mod.generate_embeddings)
        assert "_inference_ref" in source, (
            "generate_embeddings must use _inference_ref to prevent eviction (Bug #124)"
        )


# ---------------------------------------------------------------------------
# Bug #119: deferred cleanup task global state race
# ---------------------------------------------------------------------------
class TestDeferredCleanupLock:
    """_schedule_deferred_inference_cleanup and _await_deferred_cleanup must be synchronized."""

    def test_deferred_cleanup_lock_exists(self):
        """Module should have a deferred cleanup lock getter for synchronization."""
        assert hasattr(_inf_mod, "_get_deferred_cleanup_lock"), (
            "Module must have _get_deferred_cleanup_lock (Bug #119)"
        )

    @pytest.mark.asyncio
    async def test_schedule_deferred_cleanup_is_async(self):
        """_schedule_deferred_inference_cleanup should be async to use the lock."""
        import inspect

        assert inspect.iscoroutinefunction(
            _inf_mod._schedule_deferred_inference_cleanup
        ), (
            "_schedule_deferred_inference_cleanup must be async to use asyncio.Lock (Bug #119)"
        )

    @pytest.mark.asyncio
    async def test_await_deferred_cleanup_uses_lock(self):
        """_await_deferred_cleanup should acquire _deferred_cleanup_lock."""
        import inspect

        source = inspect.getsource(_inf_mod._await_deferred_cleanup)
        assert "_get_deferred_cleanup_lock" in source, (
            "_await_deferred_cleanup must use _get_deferred_cleanup_lock (Bug #119)"
        )


# ---------------------------------------------------------------------------
# Bug #243: _deferred_cleanup_lock cached globally — breaks across event loops
# ---------------------------------------------------------------------------
class TestDeferredCleanupLockPerLoop:
    """_get_deferred_cleanup_lock must return a lock bound to the running loop.

    The multi-loop test is deliberately ``def``, not ``async def`` — its whole
    point is to exercise two separate ``asyncio.new_event_loop()`` instances,
    which cannot be done from inside a single running loop.  Each test pops
    its own entries from the module dicts explicitly: the loop locals stay
    alive until the test returns, and WeakKeyDictionary only collects entries
    once the key goes out of scope, so ``loop.close()`` alone isn't sufficient.
    """

    def test_separate_locks_for_separate_loops(self):
        """A fresh event loop must receive a lock bound to itself, not a stale one."""
        import asyncio

        loop_a = asyncio.new_event_loop()
        try:
            lock_a = loop_a.run_until_complete(self._get_lock())
        finally:
            # Explicit pop so loop_a's entry doesn't persist for the rest of
            # this test while ``loop_a`` is still in scope (WeakKeyDictionary
            # holds weak refs to *keys*; a live local variable keeps the key
            # alive).  Matches ``test_stale_locked_lock_not_inherited`` and
            # ``test_separate_tasks_for_separate_loops``.
            _inf_mod._deferred_cleanup_locks.pop(loop_a, None)
            loop_a.close()

        loop_b = asyncio.new_event_loop()
        try:
            lock_b = loop_b.run_until_complete(self._get_lock())
            # The acquire must succeed on loop B's own lock; if we leaked
            # loop A's lock, this would raise "attached to a different loop".
            loop_b.run_until_complete(self._acquire_and_release(lock_b))
        finally:
            _inf_mod._deferred_cleanup_locks.pop(loop_b, None)
            loop_b.close()

        assert lock_a is not lock_b, (
            "Each event loop must receive its own lock (Bug #243)"
        )

    @staticmethod
    async def _get_lock():
        return _inf_mod._get_deferred_cleanup_lock()

    @staticmethod
    async def _acquire_and_release(lock):
        async with lock:
            pass

    @pytest.mark.asyncio
    async def test_same_loop_returns_same_lock(self):
        """Within a single event loop, repeated calls must return the same lock."""
        import asyncio

        try:
            lock1 = _inf_mod._get_deferred_cleanup_lock()
            lock2 = _inf_mod._get_deferred_cleanup_lock()
            assert lock1 is lock2, (
                "Repeated calls on the same loop must return the same lock"
            )
        finally:
            # Explicit cleanup matches the sibling tests in this class;
            # the autouse ``_reset_inference_state`` fixture would also
            # handle this, but being explicit keeps the pattern uniform.
            _inf_mod._deferred_cleanup_locks.pop(asyncio.get_running_loop(), None)

    def test_separate_tasks_for_separate_loops(self):
        """A task registered on loop A must be invisible to loop B.

        ``_await_deferred_cleanup`` only observes the calling loop's task.
        If ``_deferred_cleanup_tasks`` were a single global like pre-fix,
        loop B would try to ``asyncio.wait`` on loop A's foreign task and
        raise ``RuntimeError: Task is attached to a different loop``.
        """
        import asyncio

        async def register_task_and_abandon():
            async def never():
                await asyncio.sleep(999)

            _inf_mod._deferred_cleanup_tasks[asyncio.get_running_loop()] = (
                asyncio.create_task(never())
            )

        loop_a = asyncio.new_event_loop()
        try:
            loop_a.run_until_complete(register_task_and_abandon())
        finally:
            # Drain the pending ``never()`` task to avoid leaking it on a
            # closed loop (ResourceWarning under Py 3.12+ filterwarnings=error).
            pending = asyncio.all_tasks(loop_a)
            for t in pending:
                t.cancel()
            if pending:
                loop_a.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            _inf_mod._deferred_cleanup_tasks.pop(loop_a, None)
            loop_a.close()

        async def await_cleanup_on_fresh_loop():
            # Loop B has no task registered.  _await_deferred_cleanup must
            # return immediately (task for this loop is None) rather than
            # touching loop A's orphaned task.
            await _inf_mod._await_deferred_cleanup()

        loop_b = asyncio.new_event_loop()
        try:
            loop_b.run_until_complete(
                asyncio.wait_for(await_cleanup_on_fresh_loop(), timeout=0.5)
            )
        finally:
            # ``_await_deferred_cleanup`` called ``_get_deferred_cleanup_lock``
            # which created an entry for loop_b.  Pop explicitly to keep the
            # class-wide cleanup pattern uniform.
            _inf_mod._deferred_cleanup_locks.pop(loop_b, None)
            loop_b.close()

    def test_stale_locked_lock_not_inherited(self):
        """A lock acquired on a closed loop must not block a fresh loop.

        This is the actual Bug #243 failure mode: if loop A acquires the
        deferred cleanup lock and closes without releasing it, a pre-fix
        module would cache that locked instance and loop B would deadlock
        on its next acquire.  The fix keys locks by loop, so loop B gets
        a fresh, unlocked lock.
        """
        import asyncio

        async def acquire_no_release():
            lock = _inf_mod._get_deferred_cleanup_lock()
            await lock.acquire()  # intentionally never released

        loop_a = asyncio.new_event_loop()
        try:
            loop_a.run_until_complete(acquire_no_release())
        finally:
            # Explicit pop for consistency with
            # ``test_separate_tasks_for_separate_loops``; WeakKeyDictionary
            # would also GC the entry when loop_a is collected, but being
            # explicit avoids a latent dependency on GC timing.
            _inf_mod._deferred_cleanup_locks.pop(loop_a, None)
            loop_a.close()  # closed with the lock still "held"

        async def acquire_with_timeout():
            lock = _inf_mod._get_deferred_cleanup_lock()
            # Pre-fix: inherits loop A's locked instance → times out.
            # Post-fix: loop B gets a fresh unlocked lock → returns immediately.
            await asyncio.wait_for(lock.acquire(), timeout=0.5)
            lock.release()

        loop_b = asyncio.new_event_loop()
        try:
            loop_b.run_until_complete(acquire_with_timeout())
        finally:
            _inf_mod._deferred_cleanup_locks.pop(loop_b, None)
            loop_b.close()

    @pytest.mark.asyncio
    async def test_reset_consumes_and_logs_done_task_exception(self, caplog):
        """``_reset_inference_state`` must consume + log a stored exception
        on the ``done and not cancelled`` branch.

        Covers the ``elif task.done() and not task.cancelled()`` path that
        otherwise leaks "Task exception was never retrieved" warnings to
        stderr at GC time and silently swallows fixture-level failures.
        """
        import asyncio
        import logging

        loop = asyncio.get_running_loop()

        async def boom():
            raise RuntimeError("synthetic cleanup failure")

        task = asyncio.create_task(boom())
        # Let it run + transition to done with a stored exception.
        try:
            await task
        except RuntimeError as exc:
            assert str(exc) == "synthetic cleanup failure", (
                f"unexpected error from test fixture: {exc}"
            )
        assert task.done() and not task.cancelled()

        _inf_mod._deferred_cleanup_tasks[loop] = task
        with caplog.at_level(logging.WARNING, logger="applerum.engine.inference"):
            await _inf_mod._reset_inference_state()

        assert _inf_mod._deferred_cleanup_tasks.get(loop) is None, (
            "reset must remove the loop's entry"
        )
        assert any(
            "Deferred cleanup task raised during reset" in r.message
            and "synthetic cleanup failure" in str(r.exc_info[1])
            for r in caplog.records
            if r.exc_info is not None
        ), "reset must log the stored exception with exc_info"

    @pytest.mark.asyncio
    async def test_reset_surfaces_cancel_masked_exception(self, caplog):
        """When ``_reset_inference_state`` cancels a task whose body raised
        and whose finally block awaits, ``CancelledError`` carries the
        original exception as ``__context__``.  The reset path must surface
        that masked exception so it isn't silently lost.
        """
        import asyncio
        import logging

        loop = asyncio.get_running_loop()
        body_started = asyncio.Event()
        finally_blocker = asyncio.Event()

        async def cleanup_with_masked_error():
            try:
                body_started.set()
                raise RuntimeError("real cleanup failure")
            finally:
                # Block here so reset can deliver CancelledError into the
                # finally — the original RuntimeError becomes __context__.
                await finally_blocker.wait()

        task = asyncio.create_task(cleanup_with_masked_error())
        _inf_mod._deferred_cleanup_tasks[loop] = task
        await body_started.wait()

        with caplog.at_level(logging.WARNING, logger="applerum.engine.inference"):
            await _inf_mod._reset_inference_state()

        assert _inf_mod._deferred_cleanup_tasks.get(loop) is None
        assert any(
            "masked by cancellation" in r.message
            and "real cleanup failure" in str(r.exc_info[1])
            for r in caplog.records
            if r.exc_info is not None
        ), "reset must surface the __context__ exception under cancellation"

    @pytest.mark.asyncio
    async def test_await_deferred_cleanup_logs_task_exception(self, caplog):
        """``_await_deferred_cleanup`` must log the stored exception of a
        task that finished with a non-cancel error.  Without the log, the
        exception is silently dropped after ``asyncio.wait`` returns and
        the next request runs on potentially dirty Metal state with no
        operator signal.
        """
        import asyncio
        import logging

        async def boom():
            raise RuntimeError("cleanup exploded")

        loop = asyncio.get_running_loop()
        task = asyncio.create_task(boom())
        _inf_mod._deferred_cleanup_tasks[loop] = task
        try:
            with caplog.at_level(logging.ERROR, logger="applerum.engine.inference"):
                await _inf_mod._await_deferred_cleanup()

            assert any(
                "Deferred inference cleanup" in r.message
                and "cleanup exploded" in str(r.exc_info[1])
                for r in caplog.records
                if r.exc_info is not None
            ), "_await_deferred_cleanup must log the task's exception at ERROR"
        finally:
            _inf_mod._deferred_cleanup_tasks.pop(loop, None)
            _inf_mod._deferred_cleanup_locks.pop(loop, None)

    @pytest.mark.asyncio
    async def test_reset_cleans_up_after_cleanup_finally_recancelled(self):
        """If ``_cleanup``'s ``async with _get_deferred_cleanup_lock()`` in
        the finally block is itself interrupted by a second cancel, the
        task entry is left behind and the cleanup's own pop is skipped.
        ``_reset_inference_state`` must still leave both module dicts clean.
        """
        import asyncio

        loop = asyncio.get_running_loop()

        # Simulate ``_cleanup``'s state at the point its finally is about to
        # run: the dict has the task entry, and the lock dict has an entry
        # (because the finally would have called ``_get_deferred_cleanup_lock``).
        # We insert a "task" that's already done, then a stale lock entry,
        # then call reset and assert both are cleared.
        async def already_done():
            return None

        task = asyncio.create_task(already_done())
        await task  # let it transition to done
        _inf_mod._deferred_cleanup_tasks[loop] = task
        _ = _inf_mod._get_deferred_cleanup_lock()  # populates _deferred_cleanup_locks

        await _inf_mod._reset_inference_state()

        assert _inf_mod._deferred_cleanup_tasks.get(loop) is None, (
            "reset must remove the task entry"
        )
        assert _inf_mod._deferred_cleanup_locks.get(loop) is None, (
            "reset must remove the lock entry even if cleanup's own pop was skipped"
        )


# ---------------------------------------------------------------------------
# Bug #120: GPU memory not freed on client disconnect during long prefill
# ---------------------------------------------------------------------------
class TestDrainAndJoinBlocksNewInference:
    """When drain_and_join times out with thread alive, new inference must be blocked."""

    @pytest.mark.asyncio
    async def test_kv_cache_eviction_calls_synchronize(self):
        """After KV cache eviction mx.clear_cache(), mx.synchronize() must follow."""
        import inspect

        # Check both _stream_completion and extracted helpers for eviction sites
        sources = [
            ("_stream_completion", inspect.getsource(_inf_mod._stream_completion)),
            ("_setup_prompt_cache", inspect.getsource(_inf_mod._setup_prompt_cache)),
            (
                "_kv_cache_preflight_check",
                inspect.getsource(_inf_mod._kv_cache_preflight_check),
            ),
        ]
        total_eviction_sites = 0
        for func_name, source in sources:
            lines = source.split("\n")
            eviction_indices = [
                i
                for i, line in enumerate(lines)
                if "evict_all_to_disk" in line and not line.lstrip().startswith("#")
            ]
            total_eviction_sites += len(eviction_indices)
            for idx, start in enumerate(eviction_indices):
                end = (
                    eviction_indices[idx + 1]
                    if idx + 1 < len(eviction_indices)
                    else len(lines)
                )
                block = "\n".join(lines[start:end])
                if "clear_cache" in block:
                    assert "synchronize" in block or "_safe_sync" in block, (
                        f"mx.synchronize() or _safe_sync() must follow mx.clear_cache() "
                        f"in {func_name} eviction path at source line {start} (Bug #120)"
                    )
        assert total_eviction_sites >= 1, (
            "Expected at least one evict_all_to_disk call across completion functions"
        )

    def test_eviction_uses_safe_sync_not_lock_boundary_sync(self):
        """Eviction and deferred-cleanup paths must use _safe_sync (unconditional)
        — not _lock_boundary_sync.

        _lock_boundary_sync honors per-model/global sync_mode and can be
        'none', which would silently skip the post-eviction sync needed to
        reclaim freed Metal buffers (Bug #120). The deferred cleanup path
        holds the inference lock while the worker thread may still be using
        the GPU and *must* sync before releasing the lock. Guard against a
        future edit that unifies the call sites.

        Uses bytecode-level name introspection rather than source text so
        nested helpers, refactors, or docstring references to the names
        don't produce false positives/negatives.
        """

        def names_referenced(fn):
            """Return the set of names referenced in fn's bytecode, including
            any nested (closure / inner-function) code objects.

            Note: CPython-specific. ``co_names`` contains names used by
            LOAD_GLOBAL / LOAD_ATTR bytecode instructions — it catches
            direct references like ``_safe_sync(...)`` but not aliases
            (e.g. ``sync_fn = _safe_sync; sync_fn(...)``). Good enough
            for the patterns this guard is intended to catch.
            """
            seen = set()
            stack = [fn.__code__]
            while stack:
                code = stack.pop()
                seen.update(code.co_names)
                for const in code.co_consts:
                    if hasattr(const, "co_names"):
                        stack.append(const)
            return seen

        funcs = [
            ("_setup_prompt_cache", _inf_mod._setup_prompt_cache),
            ("_kv_cache_preflight_check", _inf_mod._kv_cache_preflight_check),
            (
                "_schedule_deferred_inference_cleanup",
                _inf_mod._schedule_deferred_inference_cleanup,
            ),
        ]
        for func_name, fn in funcs:
            names = names_referenced(fn)
            assert "_safe_sync" in names, (
                f"{func_name}: must reference _safe_sync (Bug #120 / "
                f"deferred-cleanup correctness)"
            )
            assert "_lock_boundary_sync" not in names, (
                f"{func_name}: must NOT reference _lock_boundary_sync — "
                f"that helper honors sync_mode='none' and would silently skip "
                f"the Metal sync needed here"
            )

    @pytest.mark.asyncio
    async def test_eviction_still_syncs_under_sync_mode_none(self, mock_manager):
        """Integration guard: under lm.sync_mode='none' (where lock-boundary
        syncs are skipped), the memory-pressure eviction path must still
        call mx.synchronize() via _safe_sync. This complements the static
        bytecode test by exercising the code path functionally — catches
        regressions like aliasing or indirect dispatch that bytecode
        introspection would miss.
        """
        from unittest.mock import AsyncMock, patch
        from applerum.engine.inference import generate_chat
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.sync_mode = "none"
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])
        lm.prompt_cache_store.set(
            "", CachedPromptState(tokens=[10, 20, 30], cache=[MagicMock()])
        )

        # Minimal stream so generate_chat returns.
        from applerum.utils.streaming import CancellableStream, StreamToken

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None
        token_iter = iter(
            [
                StreamToken(
                    text="hi",
                    token=1,
                    prompt_tokens=3,
                    generation_tokens=1,
                    prompt_tps=100.0,
                    generation_tps=50.0,
                )
            ]
        )

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                MagicMock(return_value=[MagicMock()]),
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch("applerum.utils.memory.is_memory_pressure_high", return_value=True),
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"  # per-model "none" still wins
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for _ in gen:
                pass

        # Eviction must have run (memory pressure → clear_cache call)
        mock_mx.clear_cache.assert_called()
        # And despite sync_mode="none" skipping the lock-boundary sync, the
        # eviction path's _safe_sync() must still have produced a
        # synchronize() call.
        assert mock_mx.synchronize.call_count >= 1, (
            "eviction path under sync_mode='none' must still sync (Bug #120)"
        )


# ---------------------------------------------------------------------------
# Bug #123: Prompt cache state corruption on mid-stream disconnect
# ---------------------------------------------------------------------------
class TestPromptCacheRemoveBeforeMutation:
    """Cache must be removed from store before mutation to avoid corruption (Bug #123)."""

    @pytest.mark.asyncio
    async def test_cache_removed_from_store_before_mutation(self):
        """Cache setup must remove cache from store before trimming/passing to generator."""
        import inspect

        # Bug #123 fix now lives in _setup_prompt_cache (extracted helper)
        source = inspect.getsource(_inf_mod._setup_prompt_cache)
        assert "prompt_cache_store.remove" in source, (
            "Prompt cache must be removed from store before mutation (Bug #123)"
        )

    def test_finally_block_removes_cache_on_incomplete_generation(self):
        """The finally block in _stream_completion must call remove on incomplete generation."""
        import inspect

        source = inspect.getsource(_inf_mod._stream_completion)
        # The finally block should invalidate cache when generation_complete is False
        assert "not generation_complete" in source, (
            "_stream_completion must check generation_complete in finally block"
        )
        assert "prompt_cache_store.remove" in source, (
            "_stream_completion must remove cache on incomplete generation"
        )


# ---------------------------------------------------------------------------
# Bug #125: KV cache memory estimate lacks safety margin
# ---------------------------------------------------------------------------
class TestKVCacheMemorySafetyFactor:
    """KV cache memory estimate must include a safety margin."""

    def test_safety_factor_constant_exists(self):
        """Module should define MEMORY_SAFETY_FACTOR."""
        assert hasattr(_inf_mod, "MEMORY_SAFETY_FACTOR"), (
            "Module must define MEMORY_SAFETY_FACTOR constant (Bug #125)"
        )
        assert _inf_mod.MEMORY_SAFETY_FACTOR >= 1.2, (
            f"MEMORY_SAFETY_FACTOR should be >= 1.2, got {_inf_mod.MEMORY_SAFETY_FACTOR}"
        )

    def test_estimate_includes_safety_margin(self):
        """estimate_kv_cache_bytes should include MEMORY_SAFETY_FACTOR multiplier."""
        model = MagicMock()
        model.args.num_hidden_layers = 32
        model.args.num_attention_heads = 32
        model.args.num_key_value_heads = 8
        model.args.head_dim = 128
        model.args.hidden_size = 4096

        result = estimate_kv_cache_bytes(model, 1000)
        # Raw estimate: 32 layers * 2 * 8 heads * 128 dim * 1000 tokens * 2 bytes
        raw = 32 * 2 * 8 * 128 * 1000 * 2
        expected = int(raw * _inf_mod.MEMORY_SAFETY_FACTOR)
        assert result == expected, (
            f"Expected {expected} (raw {raw} * {_inf_mod.MEMORY_SAFETY_FACTOR}), got {result}"
        )

    def test_estimate_zero_tokens_unchanged(self):
        """Zero tokens should still return 0."""
        model = MagicMock()
        assert estimate_kv_cache_bytes(model, 0) == 0


# ---------------------------------------------------------------------------
# Bug #338: _inference_ref expiry refresh ignores per-request keep_alive
# ---------------------------------------------------------------------------
class TestInferenceRefKeepAlive:
    """_inference_ref must honour per-request keep_alive (fix #338)."""

    # The multi-threaded test above (test_concurrent_inference_ref_no_race)
    # patches parse_keep_alive concurrently in 10 threads.  unittest.mock.patch
    # is not thread-safe for the same target — a thread may restore another
    # thread's mock as the "original", leaking the mock into subsequent tests.
    # Work around by restoring the real function before each test.
    @staticmethod
    def setup_method() -> None:
        import applerum.engine.model_manager as _mm

        _inf_mod.parse_keep_alive = _mm.parse_keep_alive  # type: ignore[attr-defined]

    def test_uses_per_request_keep_alive(self):
        """_inference_ref(keep_alive='1s') should set expiry to ~1 second."""
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        with _inference_ref(real_lm, keep_alive="1s"):
            pass

        assert real_lm.expires_at is not None
        assert real_lm.expires_at <= time.time() + 2, (
            f"expires_at should be ~1s from now, got {real_lm.expires_at - time.time():.1f}s"
        )

    def test_uses_zero_keep_alive(self):
        """_inference_ref(keep_alive='0') should set expiry to now."""
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        with _inference_ref(real_lm, keep_alive="0"):
            pass

        assert real_lm.expires_at is not None
        assert real_lm.expires_at <= time.time() + 1, (
            f"expires_at should be ~0s from now, got {real_lm.expires_at - time.time():.1f}s"
        )

    def test_never_expire_keep_alive(self):
        """_inference_ref(keep_alive='-1') should set expires_at to None."""
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        real_lm.expires_at = time.time() + 300
        with _inference_ref(real_lm, keep_alive="-1"):
            pass

        assert real_lm.expires_at is None, (
            f"expires_at should be None for keep_alive=-1, got {real_lm.expires_at}"
        )

    def test_falls_back_to_default_keep_alive(self):
        """_inference_ref() without keep_alive should use settings.default_keep_alive."""
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        with patch.object(_inf_mod.settings, "default_keep_alive", "2m"):
            with _inference_ref(real_lm):
                pass

        assert real_lm.expires_at is not None
        assert 110 <= (real_lm.expires_at - time.time()) <= 130, (
            f"expires_at should be ~120s (2m) from now, "
            f"got {real_lm.expires_at - time.time():.1f}s"
        )

    def test_none_setting_default_regression(self):
        """_inference_ref() with no per-request keep_alive falls back to settings.default_keep_alive.

        Patches default to "0" so expiry is set to approximately now.
        """
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        with patch.object(_inf_mod.settings, "default_keep_alive", "0"):
            with _inference_ref(real_lm):
                pass

        assert real_lm.expires_at is not None
        assert real_lm.expires_at <= time.time() + 1, (
            f"expires_at should be ~0s from now, got {real_lm.expires_at - time.time():.1f}s"
        )

    def test_speculative_refresh_does_not_overwrite_never(self):
        """When keep_alive='-1', _inference_ref should not overwrite with default.

        Regression test: before #338, _inference_ref would clobber expires_at=None
        with the global default even when the request asked for -1.
        """
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        real_lm.expires_at = None

        with patch.object(_inf_mod.settings, "default_keep_alive", "5m"):
            with _inference_ref(real_lm, keep_alive="-1"):
                pass

        assert real_lm.expires_at is None, (
            "keep_alive='-1' must keep expires_at=None even when default_keep_alive=5m"
        )

    def test_request_keep_alive_overrides_default(self):
        """Per-request keep_alive='1s' must override settings.default_keep_alive='5m'"""
        real_lm = LoadedModel(
            name="test",
            hf_path="test/test",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        with patch.object(_inf_mod.settings, "default_keep_alive", "5m"):
            with _inference_ref(real_lm, keep_alive="1s"):
                pass

        assert real_lm.expires_at is not None
        assert real_lm.expires_at <= time.time() + 2, (
            f"Per-request keep_alive='1s' must win over default '5m', "
            f"got {real_lm.expires_at - time.time():.1f}s"
        )


# ---------------------------------------------------------------------------
# Bug #604: stop-sequence hit stores a live, still-mutating prompt cache
# ---------------------------------------------------------------------------
class TestStopSequenceCachePoisoning:
    """On a stop-sequence hit, the streaming path must cancel the worker thread
    and NOT store the still-mutating prompt cache by reference (issue #604)."""

    @pytest.mark.asyncio
    async def test_stop_cancels_worker_and_skips_cache_store(self, mock_manager):
        from unittest.mock import AsyncMock, patch
        from applerum.engine.inference import generate_chat
        from applerum.utils.streaming import CancellableStream, StreamToken

        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        lm.tokenizer.bos_token = None
        lm.tokenizer.encode = MagicMock(return_value=[10, 20, 30])

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None
        # Worker emits two real tokens, the stop marker, then a buffered-ahead
        # token it had already decoded into the shared cache before cancel.
        tokens = [
            StreamToken(
                text="hel",
                token=1,
                prompt_tokens=3,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
            StreamToken(
                text="lo ",
                token=2,
                prompt_tokens=3,
                generation_tokens=2,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
            StreamToken(
                text="STOP",
                token=3,
                prompt_tokens=3,
                generation_tokens=3,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
            StreamToken(
                text=" past",
                token=4,
                prompt_tokens=3,
                generation_tokens=4,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
        ]
        token_iter = iter(tokens)

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        store_spy = AsyncMock()
        remove_spy = MagicMock(wraps=lm.prompt_cache_store.remove)
        lm.prompt_cache_store.remove = remove_spy

        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
            patch(
                "applerum.engine.inference.make_prompt_cache",
                MagicMock(return_value=[MagicMock()]),
            ),
            patch(
                "applerum.engine.inference._store_prompt_cache_after_generation",
                store_spy,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.default_keep_alive = "5m"
            mock_settings.inference_timeout = None
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"

            chunks = []
            gen = await generate_chat(
                mock_manager,
                "qwen3",
                [{"role": "user", "content": "hi"}],
                options={"stop": ["STOP"]},
                stream=True,
                enable_thinking=False,
            )
            async for chunk in gen:
                chunks.append(chunk)

        # The worker must be cancelled the moment the stop sequence matched, so
        # it stops decoding past-stop tokens into the shared cache.
        mock_stream.cancel.assert_called()
        # The still-mutating cache must NOT be persisted by reference (#604) —
        # in the buggy code this store WAS awaited on stop.
        store_spy.assert_not_awaited()
        # Any stale/shared entry for this cache_id is dropped instead.
        remove_spy.assert_called()
        # The done chunk still reports the stop reason.
        done = chunks[-1]
        assert done.get("done") is True
        assert done.get("done_reason") == "stop"
