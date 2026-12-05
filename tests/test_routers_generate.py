"""Tests for applerum.routers.generate."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from applerum.utils.timing import TimingStats


class TestGenerateRouter:
    @pytest.mark.asyncio
    async def test_generate_non_streaming(self, app_client):
        stats = TimingStats(eval_count=5)
        mock_result = {"text": "Generated text", "done": True, "stats": stats}

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "stream": False,
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "Generated text"
        assert data["done"] is True
        assert data["done_reason"] == "stop"

    @pytest.mark.asyncio
    async def test_generate_streaming(self, app_client):
        async def mock_stream(*args, **kwargs):
            async def gen():
                yield {"text": "Hello", "done": False}
                yield {"text": "", "done": True, "stats": TimingStats()}

            return gen()

        with patch(
            "applerum.routers.generate.generate_completion", side_effect=mock_stream
        ):
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "stream": True,
                },
            )

        assert resp.status_code == 200
        assert "ndjson" in resp.headers["content-type"]

    @pytest.mark.asyncio
    async def test_generate_with_system(self, app_client):
        """System prompt is passed as a separate kwarg, not prepended to prompt."""
        mock_result = {"text": "result", "done": True, "stats": TimingStats()}

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "system": "You are helpful",
                    "stream": False,
                },
            )

        assert resp.status_code == 200
        call_args = mock_gen.call_args
        prompt = call_args[0][2]  # 3rd positional arg
        assert prompt == "Hello"  # system NOT prepended
        assert call_args.kwargs["system"] == "You are helpful"

    @pytest.mark.asyncio
    async def test_generate_raw_ignores_system(self, app_client):
        """In raw mode, system is not passed (and not prepended)."""
        mock_result = {"text": "result", "done": True, "stats": TimingStats()}

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "system": "You are helpful",
                    "raw": True,
                    "stream": False,
                },
            )

        assert resp.status_code == 200
        call_args = mock_gen.call_args
        prompt = call_args[0][2]
        assert prompt == "Hello"
        assert call_args.kwargs["system"] is None

    @pytest.mark.asyncio
    async def test_apply_chat_template_default(self, app_client):
        """By default (raw=False), apply_chat_template=True is passed."""
        mock_result = {"text": "result", "done": True, "stats": TimingStats()}

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            await app_client.post(
                "/api/generate",
                json={"model": "qwen3", "prompt": "Hello", "stream": False},
            )

        assert mock_gen.call_args.kwargs["apply_chat_template"] is True

    @pytest.mark.asyncio
    async def test_raw_skips_chat_template(self, app_client):
        """When raw=True, apply_chat_template=False is passed."""
        mock_result = {"text": "result", "done": True, "stats": TimingStats()}

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "raw": True,
                    "stream": False,
                },
            )

        assert mock_gen.call_args.kwargs["apply_chat_template"] is False

    @pytest.mark.asyncio
    async def test_generate_think_default_none(self, app_client):
        """No `think` field -> enable_thinking=None (off-by-default preserved)."""
        mock_result = {"text": "out", "done": True, "stats": TimingStats()}
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={"model": "qwen3", "prompt": "Hello", "stream": False},
            )
        assert resp.status_code == 200
        assert mock_gen.call_args.kwargs["enable_thinking"] is None

    @pytest.mark.asyncio
    async def test_generate_think_true(self, app_client):
        mock_result = {"text": "out", "done": True, "stats": TimingStats()}
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "stream": False,
                    "think": True,
                },
            )
        assert resp.status_code == 200
        assert mock_gen.call_args.kwargs["enable_thinking"] is True

    @pytest.mark.asyncio
    async def test_generate_non_streaming_splits_thinking(self, app_client):
        """<think> blocks are routed to the `thinking` field, not `response`."""
        mock_result = {
            "text": "<think>reasoning here</think>the answer",
            "done": True,
            "thinking_expected": True,
            "stats": TimingStats(),
        }
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "stream": False,
                    "think": True,
                },
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "the answer"
        assert data["thinking"] == "reasoning here"

    @pytest.mark.asyncio
    async def test_generate_streaming_splits_thinking(self, app_client):
        """Streaming routes thinking into a `thinking` field across chunks."""

        async def mock_stream(*args, **kwargs):
            async def gen():
                yield {"thinking_expected": True}
                yield {"text": "<think>reason", "done": False}
                yield {"text": "ing</think>", "done": False}
                yield {"text": "visible answer", "done": False}
                yield {"text": "", "done": True, "stats": TimingStats()}

            return gen()

        with patch(
            "applerum.routers.generate.generate_completion", side_effect=mock_stream
        ):
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "stream": True,
                    "think": True,
                },
            )
        assert resp.status_code == 200
        lines = [json.loads(ln) for ln in resp.text.strip().split("\n") if ln.strip()]
        response = "".join(ln.get("response", "") for ln in lines)
        thinking = "".join(ln.get("thinking") or "" for ln in lines)
        assert response == "visible answer"
        assert "<think>" not in response
        assert thinking == "reasoning"
        # The done frame must be emitted last and well-formed: the done-chunk
        # handler returns list[str] (multi-line flush), so this also guards the
        # safe_ndjson_stream list-return contract.
        assert lines[-1]["done"] is True
        assert lines[-1]["done_reason"] == "stop"

    @pytest.mark.asyncio
    async def test_generate_streaming_error_mid_stream(self, app_client):
        """Error during streaming emits an NDJSON error line instead of crashing."""

        async def mock_stream(*args, **kwargs):
            async def gen():
                yield {"text": "partial", "done": False}
                raise RuntimeError("GPU exploded")

            return gen()

        with patch(
            "applerum.routers.generate.generate_completion", side_effect=mock_stream
        ):
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Hello",
                    "stream": True,
                },
            )

        assert resp.status_code == 200
        lines = [line for line in resp.text.strip().split("\n") if line.strip()]
        last_line = json.loads(lines[-1])
        assert "error" in last_line
        assert "internal server error" in last_line["error"]
        assert last_line["done"] is True
        assert last_line["done_reason"] == "error"
        assert last_line["model"] == "qwen3"
        assert "created_at" in last_line


class TestContextField:
    """Ollama legacy ``context`` continuation (issue #656)."""

    @pytest.mark.asyncio
    async def test_request_context_forwarded_to_engine(self, app_client):
        mock_result = {"text": "ok", "done": True, "stats": TimingStats()}
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "Continue:",
                    "context": [1, 2, 3],
                    "stream": False,
                },
            )
        _, kwargs = mock_gen.call_args
        assert kwargs["context"] == [1, 2, 3]
        assert kwargs["return_context"] is True

    @pytest.mark.asyncio
    async def test_non_streaming_response_includes_context(self, app_client):
        mock_result = {
            "text": "ok",
            "done": True,
            "context": [1, 2, 3, 4, 5],
            "stats": TimingStats(),
        }
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={"model": "qwen3", "prompt": "Hi", "stream": False},
            )
        assert resp.status_code == 200
        assert resp.json()["context"] == [1, 2, 3, 4, 5]

    @pytest.mark.asyncio
    async def test_streaming_final_frame_includes_context(self, app_client):
        async def mock_stream(*args, **kwargs):
            async def gen():
                yield {"text": "hi", "done": False}
                yield {
                    "text": "",
                    "done": True,
                    "context": [7, 8, 9],
                    "stats": TimingStats(),
                }

            return gen()

        with patch(
            "applerum.routers.generate.generate_completion", side_effect=mock_stream
        ):
            resp = await app_client.post(
                "/api/generate",
                json={"model": "qwen3", "prompt": "Hi", "stream": True},
            )
        assert resp.status_code == 200
        lines = [json.loads(x) for x in resp.text.strip().split("\n") if x.strip()]
        assert lines[-1]["done"] is True
        assert lines[-1]["context"] == [7, 8, 9]

    @pytest.mark.asyncio
    async def test_non_streaming_response_omits_context_when_absent(self, app_client):
        mock_result = {"text": "ok", "done": True, "stats": TimingStats()}
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={"model": "qwen3", "prompt": "Hi", "stream": False},
            )
        assert "context" not in resp.json()


class TestFormatField:
    """Ollama ``format`` field maps to a GrammarSpec (issue #361)."""

    @pytest.mark.asyncio
    async def test_format_json_string(self, app_client):
        from applerum.engine.grammar import GrammarSpec

        mock_result = {"text": '{"a": 1}', "done": True, "stats": TimingStats()}
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                    "format": "json",
                },
            )
        assert resp.status_code == 200
        spec = mock_gen.call_args.kwargs.get("grammar_spec")
        assert isinstance(spec, GrammarSpec)
        assert spec.kind == "json_object"

    @pytest.mark.asyncio
    async def test_invalid_format_returns_422_not_500(self, app_client):
        """Regression: see chat-router twin (review #384, bug 2)."""
        resp = await app_client.post(
            "/api/generate",
            json={
                "model": "qwen3",
                "prompt": "hi",
                "stream": False,
                "format": "xml",
            },
        )
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_format_schema_dict(self, app_client):
        from applerum.engine.grammar import GrammarSpec

        mock_result = {"text": '{"x": 1}', "done": True, "stats": TimingStats()}
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.return_value = mock_result
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                    "format": schema,
                },
            )
        assert resp.status_code == 200
        spec = mock_gen.call_args.kwargs.get("grammar_spec")
        assert isinstance(spec, GrammarSpec)
        assert spec.kind == "json_schema"
        assert spec.schema == schema


class TestLoadUnloadRequests:
    """#760 item 3: an empty/missing prompt is Ollama's preload request;
    with ``keep_alive: 0`` it unloads. Never reaches inference."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [{"prompt": ""}, {}])
    async def test_empty_prompt_loads(self, app_client, body):
        manager = app_client._transport.app.state.model_manager
        with (
            patch.object(manager, "ensure_loaded", new_callable=AsyncMock) as load,
            patch(
                "applerum.routers.generate.generate_completion", new_callable=AsyncMock
            ) as gen,
        ):
            resp = await app_client.post(
                "/api/generate", json={"model": "qwen3", **body}
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["done"] is True
        assert data["done_reason"] == "load"
        assert data["response"] == ""
        load.assert_awaited_once()
        gen.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("keep_alive", [0, "0", "0s"])
    async def test_empty_prompt_keep_alive_zero_unloads(self, app_client, keep_alive):
        manager = app_client._transport.app.state.model_manager
        with patch.object(manager, "unload", new_callable=AsyncMock) as unload:
            unload.return_value = True
            resp = await app_client.post(
                "/api/generate", json={"model": "qwen3", "keep_alive": keep_alive}
            )
        assert resp.status_code == 200
        assert resp.json()["done_reason"] == "unload"
        unload.assert_awaited_once_with("qwen3")

    @pytest.mark.asyncio
    async def test_unload_when_not_loaded_still_succeeds(self, app_client):
        resp = await app_client.post(
            "/api/generate", json={"model": "llama3:8b", "keep_alive": 0}
        )
        assert resp.status_code == 200
        assert resp.json()["done_reason"] == "unload"

    @pytest.mark.asyncio
    async def test_empty_prompt_with_images_rejected(self, app_client):
        resp = await app_client.post(
            "/api/generate",
            json={"model": "qwen3", "prompt": "", "images": ["aGk="]},
        )
        assert resp.status_code == 400
        assert "prompt" in resp.text.lower()


class TestNumPredictZeroRejected:
    """#709: ``num_predict: 0`` must be a 400 before any inference runs."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [True, False])
    async def test_api_generate_rejects_num_predict_zero(self, app_client, stream):
        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": stream,
                    "options": {"num_predict": 0},
                },
            )
        assert resp.status_code == 400
        assert "num_predict" in resp.text
        mock_gen.assert_not_called()
