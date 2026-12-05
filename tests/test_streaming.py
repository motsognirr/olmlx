"""Tests for applerum.utils.streaming."""

import logging
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

import applerum.utils.streaming as streaming_mod
from applerum.utils.streaming import (
    CancellableStream,
    StreamToken,
    async_mlx_stream,
    materialize_lazy_cache_state,
)


class TestMaterializeLazyCacheState:
    def test_calls_ensure_state_materialized_on_lazy_layers(self):
        calls = []

        class _Lazy:
            def ensure_state_materialized(self):
                calls.append(self)

        layers = [_Lazy(), _Lazy()]
        materialize_lazy_cache_state(layers)
        assert calls == layers

    def test_skips_layers_without_the_method(self):
        # Plain KVCache-style layers (no ensure_state_materialized) and None
        # entries must be tolerated without raising.
        materialize_lazy_cache_state([object(), None])

    def test_none_cache_is_noop(self):
        materialize_lazy_cache_state(None)


class TestStreamToken:
    def test_defaults(self):
        tok = StreamToken(
            text="hi",
            token=1,
            prompt_tokens=5,
            generation_tokens=1,
            prompt_tps=100.0,
            generation_tps=50.0,
        )
        assert tok.text == "hi"
        assert tok.finish_reason is None

    def test_with_finish_reason(self):
        tok = StreamToken(
            text="",
            token=None,
            prompt_tokens=5,
            generation_tokens=10,
            prompt_tps=100.0,
            generation_tps=50.0,
            finish_reason="stop",
        )
        assert tok.finish_reason == "stop"


class TestAsyncMlxStream:
    @pytest.fixture(autouse=True)
    def _reset_callback_cache(self):
        """Reset the cached _has_prefill_callback between tests."""
        streaming_mod._has_prefill_callback = None
        yield
        streaming_mod._has_prefill_callback = None

    @pytest.mark.asyncio
    async def test_text_model_stream(self):
        mock_responses = [
            MagicMock(
                text="Hello",
                token=1,
                prompt_tokens=5,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=50.0,
                finish_reason=None,
            ),
            MagicMock(
                text=" world",
                token=2,
                prompt_tokens=5,
                generation_tokens=2,
                prompt_tps=100.0,
                generation_tps=50.0,
                finish_reason="stop",
            ),
        ]

        mock_mlx_lm = MagicMock()
        mock_mlx_lm.stream_generate = MagicMock(return_value=iter(mock_responses))

        with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=False,
            )
            tokens = []
            async for tok in stream:
                tokens.append(tok)

        assert len(tokens) == 2
        assert tokens[0].text == "Hello"
        assert tokens[1].text == " world"

    @pytest.mark.asyncio
    async def test_vlm_stream(self):
        mock_responses = [
            MagicMock(
                text="Description",
                token=None,
                prompt_tokens=10,
                generation_tokens=1,
                prompt_tps=50.0,
                generation_tps=30.0,
            ),
        ]

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.stream_generate = MagicMock(return_value=iter(mock_responses))

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=True,
                images=["img.jpg"],
            )
            tokens = []
            async for tok in stream:
                tokens.append(tok)

        assert len(tokens) == 1
        assert tokens[0].text == "Description"

    @pytest.mark.asyncio
    async def test_lazy_cache_state_materialized_after_generation(self):
        """After the text stream is exhausted, the worker must finalize any
        lazy-state (TurboQuant) cache layer so its packed buffers stop being
        bound to the generation worker thread — otherwise the next request's
        worker crashes with "no Stream(gpu, N)" on the first forward.
        """
        mock_responses = [
            MagicMock(
                text="hi",
                token=1,
                prompt_tokens=5,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=50.0,
                finish_reason="stop",
            ),
        ]
        mock_mlx_lm = MagicMock()
        mock_mlx_lm.stream_generate = MagicMock(return_value=iter(mock_responses))

        materialize_calls: list[int] = []

        class _RecordingCacheLayer:
            def ensure_state_materialized(self):
                materialize_calls.append(1)

        cache = [_RecordingCacheLayer()]

        with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=False,
                prompt_cache=cache,
            )
            async for _ in stream:
                pass

        assert materialize_calls, (
            "ensure_state_materialized was never called on the lazy-state cache "
            "layer after generation — the worker-side finalization is not wired in"
        )

    @pytest.mark.asyncio
    async def test_vlm_lazy_cache_state_materialized_after_generation(self):
        """The VLM stream must finalize a lazy-state (KVarN/TurboQuant) cache on
        the generating worker too — mlx-vlm stores it in the PromptCacheState
        and the next turn's worker would otherwise crash on its packed buffers.
        """
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.stream_generate = MagicMock(
            return_value=iter([MagicMock(text="hi", finish_reason="stop")])
        )
        calls: list[str] = []

        class _Lazy:
            def __init__(self, name):
                self.name = name

            def ensure_state_materialized(self):
                calls.append(self.name)

        # mlx-vlm generates into the state's cache instead of ``prompt_cache``
        # on a prefix hit, so both must be finalized.
        state = MagicMock()
        state.cache = [_Lazy("reused")]

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=True,
                prompt_cache=[_Lazy("fresh")],
                prompt_cache_state=state,
            )
            async for _ in stream:
                pass

        assert sorted(calls) == ["fresh", "reused"]

    @pytest.mark.asyncio
    async def test_vlm_quant_cache_sheds_dequant_buffers_after_materialize(self):
        """mlx-vlm keeps the cache in the VLM store, which (unlike the text
        store) has no shed-on-insert chokepoint — so the VLM finalizer drops
        the TurboQuant/KVarN full-precision side buffer itself, after the
        packed state is materialized. Without it a stored quantized VLM
        conversation is larger than an fp16 one."""
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.stream_generate = MagicMock(
            return_value=iter([MagicMock(text="hi", finish_reason="stop")])
        )
        events: list[str] = []

        class _Quant:
            def ensure_state_materialized(self):
                events.append("materialize")

            def release_dequant_buffers(self):
                events.append("release")

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=True,
                prompt_cache=[_Quant()],
            )
            async for _ in stream:
                pass

        assert events == ["materialize", "release"]

    @pytest.mark.asyncio
    async def test_text_finalizer_keeps_dequant_buffers(self):
        """The text path sheds at its store's insert chokepoint (after the
        store-time trim), so its finalizer must not shed early."""
        mock_mlx_lm = MagicMock()
        mock_mlx_lm.stream_generate = MagicMock(
            return_value=iter([MagicMock(text="hi", finish_reason="stop")])
        )
        events: list[str] = []

        class _Quant:
            def ensure_state_materialized(self):
                events.append("materialize")

            def release_dequant_buffers(self):
                events.append("release")

        with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=False,
                prompt_cache=[_Quant()],
            )
            async for _ in stream:
                pass

        assert events == ["materialize"]

    @pytest.mark.asyncio
    async def test_error_propagation(self):
        mock_mlx_lm = MagicMock()
        mock_mlx_lm.stream_generate = MagicMock(
            side_effect=RuntimeError("GPU error"),
        )

        with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=False,
            )
            with pytest.raises(RuntimeError, match="GPU error"):
                async for _ in stream:
                    pass


def _fake_generator(count=10, delay=0.01):
    """A generator that yields count items with a small delay."""
    for i in range(count):
        time.sleep(delay)
        yield type(
            "Resp",
            (),
            {
                "text": f"tok{i}",
                "token": i,
                "prompt_tokens": 5,
                "generation_tokens": i + 1,
                "prompt_tps": 100.0,
                "generation_tps": 50.0,
                "finish_reason": "stop" if i == count - 1 else None,
            },
        )()


class TestCancellableStream:
    @pytest.mark.asyncio
    async def test_cancel_event_stops_generation(self):
        """Cancelling the stream should stop the background thread early."""
        tokens = []
        stream = CancellableStream(
            lambda cancel_event: (
                tok
                for tok in _fake_generator(100, delay=0.01)
                if not cancel_event.is_set()
            ),
        )
        stream.start()

        count = 0
        async for token in stream:
            tokens.append(token)
            count += 1
            if count >= 3:
                stream.cancel()
                break

        await stream.drain_and_join()
        assert len(tokens) <= 10

    @pytest.mark.asyncio
    async def test_drain_and_join_completes(self):
        """After drain_and_join, the background thread should be dead."""
        stream = CancellableStream(
            lambda cancel_event: _fake_generator(5, delay=0.001),
        )
        stream.start()

        async for token in stream:
            stream.cancel()
            break

        await stream.drain_and_join()
        assert not stream._thread.is_alive()

    @pytest.mark.asyncio
    async def test_normal_completion_still_works(self):
        """Happy path: all tokens are yielded without cancellation."""
        stream = CancellableStream(
            lambda cancel_event: _fake_generator(5, delay=0.001),
        )
        stream.start()

        tokens = []
        async for token in stream:
            tokens.append(token)

        assert len(tokens) == 5
        assert tokens[0].text == "tok0"
        assert tokens[-1].text == "tok4"
        assert tokens[-1].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_drain_after_normal_completion(self):
        """drain_and_join is safe to call after normal completion."""
        stream = CancellableStream(
            lambda cancel_event: _fake_generator(3, delay=0.001),
        )
        stream.start()

        async for _ in stream:
            pass

        await stream.drain_and_join()
        assert not stream._thread.is_alive()

    @pytest.mark.asyncio
    async def test_error_propagated(self):
        """Errors from the generator should propagate as RuntimeError."""

        def failing_gen(cancel_event):
            yield type(
                "Resp",
                (),
                {
                    "text": "ok",
                    "token": 0,
                    "prompt_tokens": 1,
                    "generation_tokens": 1,
                    "prompt_tps": 0,
                    "generation_tps": 0,
                    "finish_reason": None,
                },
            )()
            raise ValueError("boom")

        stream = CancellableStream(failing_gen)
        stream.start()

        with pytest.raises(RuntimeError, match="boom"):
            async for _ in stream:
                pass


def _blocking_generator(block_event: threading.Event):
    """A generator factory that blocks until block_event is set."""

    def gen(cancel_event):
        # Yield one token then block
        yield type(
            "Resp",
            (),
            {
                "text": "tok0",
                "token": 0,
                "prompt_tokens": 5,
                "generation_tokens": 1,
                "prompt_tps": 100.0,
                "generation_tps": 50.0,
                "finish_reason": None,
            },
        )()
        # Simulate GPU deadlock — block until explicitly released
        block_event.wait()

    return gen


class TestDrainAndJoinTimeout:
    @pytest.mark.asyncio
    async def test_drain_and_join_returns_within_timeout_on_stuck_thread(self):
        """drain_and_join with a stuck thread should return within the timeout, not hang."""
        block_event = threading.Event()
        stream = CancellableStream(_blocking_generator(block_event))
        stream.start()

        # Consume the one token
        async for _ in stream:
            break

        start = time.monotonic()
        await stream.drain_and_join(timeout=0.5)
        elapsed = time.monotonic() - start

        # Should return within timeout + some slack, not hang forever
        assert elapsed < 2.0

        # Clean up: unblock the thread so it can exit
        block_event.set()
        stream._thread.join(timeout=5)

    @pytest.mark.asyncio
    async def test_drain_and_join_logs_error_on_timeout(self, caplog):
        """drain_and_join should log an error when the thread won't exit."""
        block_event = threading.Event()
        stream = CancellableStream(_blocking_generator(block_event))
        stream.start()

        # Consume the one token
        async for _ in stream:
            break

        with caplog.at_level(logging.ERROR, logger="applerum.utils.streaming"):
            await stream.drain_and_join(timeout=0.5)

        assert any("GPU resource leak" in record.message for record in caplog.records)

        # Clean up
        block_event.set()
        stream._thread.join(timeout=5)

    @pytest.mark.asyncio
    async def test_drain_and_join_respects_timeout_value(self):
        """drain_and_join should respect different timeout values."""
        block_event = threading.Event()
        stream = CancellableStream(_blocking_generator(block_event))
        stream.start()

        async for _ in stream:
            break

        start = time.monotonic()
        await stream.drain_and_join(timeout=0.3)
        elapsed = time.monotonic() - start

        # Should be close to the timeout, not 60s default or infinite
        assert elapsed < 1.5

        block_event.set()
        stream._thread.join(timeout=5)

    @pytest.mark.asyncio
    async def test_drain_and_join_normal_completion_unaffected_by_timeout(self):
        """Normal completion should still work quickly with timeout parameter."""
        stream = CancellableStream(
            lambda cancel_event: _fake_generator(3, delay=0.001),
        )
        stream.start()

        async for _ in stream:
            pass

        start = time.monotonic()
        await stream.drain_and_join(timeout=30.0)
        elapsed = time.monotonic() - start

        # Normal completion should be fast, well under the timeout
        assert elapsed < 5.0
        assert not stream._thread.is_alive()


def _fake_stream_generate(
    model,
    tokenizer,
    *,
    prompt=None,
    max_tokens=512,
    prompt_progress_callback=None,
    **kwargs,
):
    """Fake stream_generate with prompt_progress_callback in its signature."""
    return iter([])


class TestPrefillCancelCallback:
    @pytest.fixture(autouse=True)
    def _reset_callback_cache(self):
        """Reset the cached _has_prefill_callback between tests."""
        streaming_mod._has_prefill_callback = None
        yield
        streaming_mod._has_prefill_callback = None

    @pytest.mark.asyncio
    async def test_callback_returns_false_when_cancel_set(self):
        """The actual prompt_progress_callback should return False when cancel_event is set."""
        captured = {}

        def capturing_stream_generate(
            model,
            tokenizer,
            *,
            prompt=None,
            max_tokens=512,
            prompt_progress_callback=None,
            **kwargs,
        ):
            captured["prompt_progress_callback"] = prompt_progress_callback
            return iter([])

        mock_mlx_lm = MagicMock()
        mock_mlx_lm.stream_generate = capturing_stream_generate

        with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=False,
            )
            async for _ in stream:
                pass

        callback = captured["prompt_progress_callback"]
        assert callback is not None

        # Not cancelled → returns True
        assert callback(0.5) is True

        # Set the cancel event via the stream's internal event
        stream._cancel_event.set()
        assert callback(0.5) is False

    @pytest.mark.asyncio
    async def test_callback_not_passed_when_unsupported(self):
        """When mlx_lm.stream_generate lacks prompt_progress_callback, it is not passed."""
        mock_mlx_lm = MagicMock()
        # No spec — MagicMock signature won't include prompt_progress_callback
        mock_mlx_lm.stream_generate = MagicMock(return_value=iter([]))

        with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=False,
            )
            async for _ in stream:
                pass

        assert (
            "prompt_progress_callback"
            not in mock_mlx_lm.stream_generate.call_args.kwargs
        )

    @pytest.mark.asyncio
    async def test_prompt_progress_callback_not_passed_for_vlm(self):
        """async_mlx_stream should NOT pass prompt_progress_callback for VLM models."""
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.stream_generate = MagicMock(return_value=iter([]))

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                "prompt",
                max_tokens=10,
                is_vlm=True,
            )
            async for _ in stream:
                pass

        call_kwargs = mock_mlx_vlm.stream_generate.call_args
        assert "prompt_progress_callback" not in call_kwargs.kwargs

    @pytest.mark.asyncio
    async def test_async_mlx_stream_forwards_audio_to_mlx_vlm(self):
        """async_mlx_stream should forward audio= to mlx_vlm.stream_generate."""
        captured = {}

        def fake_stream_generate(model, tokenizer, **kwargs):
            captured.update(kwargs)
            return iter(())

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.stream_generate = fake_stream_generate

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            stream = async_mlx_stream(
                MagicMock(),
                MagicMock(),
                prompt="hi",
                max_tokens=4,
                is_vlm=True,
                images=["i.png"],
                audio=["a.wav"],
            )
            # Drain the worker so gen_factory runs on the background thread.
            async for _ in stream:
                pass

        assert captured.get("audio") == ["a.wav"]
        assert captured.get("image") == ["i.png"]


class TestSafeNdjsonStream:
    """Tests for the safe_ndjson_stream helper."""

    @pytest.mark.asyncio
    async def test_normal_completion(self):
        """Source yields 3 items, all formatted and yielded, source closed."""
        from applerum.utils.streaming import safe_ndjson_stream

        closed = False

        async def source():
            nonlocal closed
            try:
                yield "a"
                yield "b"
                yield "c"
            finally:
                closed = True

        src = source()
        chunks = []
        async for chunk in safe_ndjson_stream(
            src,
            format_chunk=lambda x: f"[{x}]",
            format_error=lambda e: f"ERR:{e}",
            log=logging.getLogger("test"),
        ):
            chunks.append(chunk)

        assert chunks == ["[a]", "[b]", "[c]"]
        assert closed is True

    @pytest.mark.asyncio
    async def test_error_formats_and_closes(self):
        """Source raises mid-stream, error is formatted and yielded, source closed."""
        from applerum.utils.streaming import safe_ndjson_stream

        closed = False

        async def source():
            nonlocal closed
            try:
                yield "ok"
                raise RuntimeError("boom")
            finally:
                closed = True

        src = source()
        chunks = []
        async for chunk in safe_ndjson_stream(
            src,
            format_chunk=lambda x: f"[{x}]",
            format_error=lambda e: f"ERR:{e}",
            log=logging.getLogger("test"),
        ):
            chunks.append(chunk)

        assert chunks == ["[ok]", "ERR:boom"]
        assert closed is True

    @pytest.mark.asyncio
    async def test_generator_exit_closes_source(self):
        """Consumer breaks early (GeneratorExit), source still closed."""
        from applerum.utils.streaming import safe_ndjson_stream

        closed = False

        async def source():
            nonlocal closed
            try:
                yield "a"
                yield "b"
                yield "c"
            finally:
                closed = True

        src = source()
        stream = safe_ndjson_stream(
            src,
            format_chunk=lambda x: f"[{x}]",
            format_error=lambda e: f"ERR:{e}",
            log=logging.getLogger("test"),
        )
        # Consume one item then break
        async for chunk in stream:
            break

        # Explicitly close the wrapper to trigger cleanup
        await stream.aclose()
        assert closed is True

    @pytest.mark.asyncio
    async def test_empty_source(self):
        """Source yields nothing, still closes properly."""
        from applerum.utils.streaming import safe_ndjson_stream

        closed = False

        async def source():
            nonlocal closed
            try:
                return
                yield  # make it a generator
            finally:
                closed = True

        src = source()
        chunks = []
        async for chunk in safe_ndjson_stream(
            src,
            format_chunk=lambda x: f"[{x}]",
            format_error=lambda e: f"ERR:{e}",
            log=logging.getLogger("test"),
        ):
            chunks.append(chunk)

        assert chunks == []
        assert closed is True
