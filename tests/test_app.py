"""Tests for applerum.app."""

import socket
from unittest.mock import MagicMock, patch

import pytest

from applerum.app import _make_error_response, create_app
from applerum.engine.model_manager import ModelLoadTimeoutError


class TestMakeErrorResponse:
    def test_anthropic_path(self):
        resp = _make_error_response(
            "/v1/messages",
            400,
            "bad request",
            "invalid_request_error",
            "invalid_request_error",
            "invalid_value",
        )
        assert resp.status_code == 400
        import json

        body = json.loads(resp.body)
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"

    def test_openai_path(self):
        resp = _make_error_response(
            "/v1/chat/completions",
            500,
            "server error",
            "api_error",
            "server_error",
            "internal_error",
        )
        import json

        body = json.loads(resp.body)
        assert "error" in body
        assert body["error"]["type"] == "server_error"

    def test_ollama_path(self):
        resp = _make_error_response(
            "/api/generate",
            400,
            "bad",
            "invalid_request_error",
            "invalid_request_error",
            "invalid_value",
        )
        import json

        body = json.loads(resp.body)
        assert body["error"] == "bad"


class TestCreateApp:
    def test_app_created(self):
        app = create_app()
        assert app.title == "applerum"

    def test_routers_registered(self):
        app = create_app()
        paths = [route.path for route in app.routes]
        assert "/" in paths
        assert "/api/version" in paths
        assert "/api/tags" in paths
        assert "/v1/messages" in paths
        assert "/v1/chat/completions" in paths

    def test_cors_uses_configured_origins(self, monkeypatch):
        monkeypatch.setattr(
            "applerum.app.settings.cors_origins",
            ["http://localhost:3000", "http://localhost:8080"],
        )
        app = create_app()
        from starlette.middleware.cors import CORSMiddleware

        cors_mw = [m for m in app.user_middleware if m.cls is CORSMiddleware]
        assert len(cors_mw) == 1
        origins = cors_mw[0].kwargs["allow_origins"]
        assert "http://localhost:3000" in origins
        assert "*" not in origins
        expose_headers = cors_mw[0].kwargs["expose_headers"]
        assert "X-Request-ID" in expose_headers


class TestLifespan:
    @pytest.mark.asyncio
    async def test_lifespan_startup_shutdown(self, tmp_path, monkeypatch):
        """Test that the lifespan creates and cleans up state properly."""
        from applerum.app import lifespan

        monkeypatch.setattr("applerum.app.settings.models_dir", tmp_path / "models")
        monkeypatch.setattr(
            "applerum.app.settings.models_config", tmp_path / "models.json"
        )
        (tmp_path / "models.json").write_text("{}")

        app = MagicMock()
        app.state = MagicMock()

        async with lifespan(app):
            assert hasattr(app.state, "registry")
            assert hasattr(app.state, "model_manager")
            assert hasattr(app.state, "model_store")
            assert (tmp_path / "models").exists()


class TestForceJSONMiddleware:
    @pytest.mark.asyncio
    async def test_non_json_content_type_rewritten(self, app_client):
        # Send with form content-type — middleware should rewrite to JSON
        resp = await app_client.post(
            "/api/show",
            content='{"model": "nonexistent"}',
            headers={"content-type": "application/x-www-form-urlencoded"},
        )
        # Should still parse as JSON successfully (404 because model doesn't exist)
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_json_content_type_unchanged(self, app_client):
        resp = await app_client.post(
            "/api/show",
            json={"model": "nonexistent"},
        )
        assert resp.status_code == 404


class TestErrorHandlers:
    @pytest.mark.asyncio
    async def test_value_error_handler_ollama(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ValueError("bad input")
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert data["error"] == "bad input"

    @pytest.mark.asyncio
    async def test_value_error_handler_anthropic(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.anthropic.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ValueError("invalid model")
            resp = await app_client.post(
                "/v1/messages",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 100,
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "invalid_request_error"

    @pytest.mark.asyncio
    async def test_value_error_handler_openai(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.openai.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ValueError("bad request")
            resp = await app_client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert "error" in data
        assert data["error"]["type"] == "invalid_request_error"

    @pytest.mark.asyncio
    async def test_validation_error_anthropic_format(self, app_client):
        """A request-body validation failure on /v1/messages is mapped to a 400
        Anthropic error envelope, not the raw Pydantic 422 detail."""
        resp = await app_client.post(
            "/v1/messages",
            json={"model": "qwen3", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 400
        data = resp.json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "invalid_request_error"
        assert "max_tokens" in data["error"]["message"]

    @pytest.mark.asyncio
    async def test_validation_error_openai_format(self, app_client):
        """A request-body validation failure on /v1/chat/completions is mapped to
        a 400 OpenAI error envelope, not the raw Pydantic 422 detail."""
        resp = await app_client.post(
            "/v1/chat/completions",
            json={"model": "qwen3", "messages": []},
        )
        assert resp.status_code == 400
        data = resp.json()
        assert "detail" not in data
        assert data["error"]["type"] == "invalid_request_error"
        assert data["error"]["code"] == "invalid_value"

    @pytest.mark.asyncio
    async def test_runtime_error_handler(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = RuntimeError("engine crashed")
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 500
        data = resp.json()
        assert data["error"] == "engine crashed"

    @pytest.mark.asyncio
    async def test_general_error_handler(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = TypeError("unexpected error")
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 500
        data = resp.json()
        assert "TypeError" in data["error"]

    @pytest.mark.asyncio
    async def test_timeout_error_handler_ollama(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ModelLoadTimeoutError("loading timed out after 60s")
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 504
        data = resp.json()
        assert data["error"] == "loading timed out after 60s"

    @pytest.mark.asyncio
    async def test_timeout_error_handler_anthropic(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.anthropic.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ModelLoadTimeoutError("loading timed out after 60s")
            resp = await app_client.post(
                "/v1/messages",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 100,
                },
            )
        assert resp.status_code == 504
        data = resp.json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "api_error"

    @pytest.mark.asyncio
    async def test_timeout_error_handler_openai(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.openai.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ModelLoadTimeoutError("loading timed out after 60s")
            resp = await app_client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert resp.status_code == 504
        data = resp.json()
        assert data["error"]["code"] == "timeout"

    @pytest.mark.asyncio
    async def test_socket_timeout_not_caught_as_504(self, app_client):
        """socket.timeout (a TimeoutError subclass) should NOT hit the 504 handler."""
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = socket.timeout("connection timed out")
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        # Should be 500 (general handler), not 504 (model load timeout)
        assert resp.status_code == 500

    @pytest.mark.asyncio
    async def test_memory_error_handler_ollama(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = MemoryError("model too large")
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 503
        data = resp.json()
        assert data["error"] == "model too large"

    @pytest.mark.asyncio
    async def test_memory_error_handler_anthropic(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.anthropic.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = MemoryError("model too large")
            resp = await app_client.post(
                "/v1/messages",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 100,
                },
            )
        assert resp.status_code == 503
        data = resp.json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "overloaded_error"

    @pytest.mark.asyncio
    async def test_memory_error_handler_openai(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.openai.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = MemoryError("model too large")
            resp = await app_client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert resp.status_code == 503
        data = resp.json()
        assert data["error"]["code"] == "model_too_large"

    @pytest.mark.asyncio
    async def test_server_busy_has_retry_after_header(self, app_client):
        """ServerBusyError 503 should include Retry-After header."""
        from unittest.mock import AsyncMock

        from applerum.engine.inference import ServerBusyError

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ServerBusyError("deferred cleanup")
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 503
        assert resp.headers.get("retry-after") == "5"

    @pytest.mark.asyncio
    async def test_spectral_calibration_missing_ollama(self, app_client):
        from unittest.mock import AsyncMock

        from applerum.engine.model_manager import SpectralCalibrationMissingError

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = SpectralCalibrationMissingError(
                "SpectralQuant configured (spectral:4) but no calibration data found. "
                "Run 'applerum spectral prepare test/model'"
            )
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert "SpectralQuant" in data["error"]
        assert "spectral prepare" in data["error"]

    @pytest.mark.asyncio
    async def test_spectral_calibration_missing_anthropic(self, app_client):
        from unittest.mock import AsyncMock

        from applerum.engine.model_manager import SpectralCalibrationMissingError

        with patch(
            "applerum.routers.anthropic.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = SpectralCalibrationMissingError(
                "SpectralQuant configured (spectral:4) but no calibration data found"
            )
            resp = await app_client.post(
                "/v1/messages",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 100,
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "invalid_request_error"

    @pytest.mark.asyncio
    async def test_spectral_calibration_missing_openai(self, app_client):
        from unittest.mock import AsyncMock

        from applerum.engine.model_manager import SpectralCalibrationMissingError

        with patch(
            "applerum.routers.openai.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = SpectralCalibrationMissingError(
                "SpectralQuant configured (spectral:4) but no calibration data found"
            )
            resp = await app_client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert data["error"]["code"] == "calibration_missing"

    @pytest.mark.asyncio
    async def test_file_not_found_error_handler_ollama_chat(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.chat.generate_chat", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = FileNotFoundError(
                "Config not found at nonexistent-org/nonexistent-model"
            )
            resp = await app_client.post(
                "/api/chat",
                json={
                    "model": "nonexistent-org/nonexistent-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert "error" in data

    @pytest.mark.asyncio
    async def test_file_not_found_error_handler_ollama_generate(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = FileNotFoundError(
                "Config not found at nonexistent-org/nonexistent-model"
            )
            resp = await app_client.post(
                "/api/generate",
                json={
                    "model": "nonexistent-org/nonexistent-model",
                    "prompt": "hi",
                    "stream": False,
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert "error" in data

    @pytest.mark.asyncio
    async def test_file_not_found_error_handler_ollama_embed(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.embed.generate_embeddings", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = FileNotFoundError(
                "Config not found at nonexistent-org/nonexistent-model"
            )
            resp = await app_client.post(
                "/api/embed",
                json={
                    "model": "nonexistent-org/nonexistent-model",
                    "input": "hi",
                },
            )
        assert resp.status_code == 400
        data = resp.json()
        assert "error" in data

    @pytest.mark.asyncio
    async def test_general_endpoints_exist(self, app_client):
        resp = await app_client.get("/")
        assert resp.status_code == 200
        assert "running" in resp.text.lower()


class TestRequestIDMiddleware:
    @pytest.mark.asyncio
    async def test_request_id_header_present(self, app_client):
        resp = await app_client.get("/")
        assert resp.status_code == 200
        assert "x-request-id" in resp.headers
        assert len(resp.headers["x-request-id"]) == 36  # UUID format

    @pytest.mark.asyncio
    async def test_request_id_different_per_request(self, app_client):
        resp1 = await app_client.get("/")
        resp2 = await app_client.get("/")
        assert resp1.headers["x-request-id"] != resp2.headers["x-request-id"]

    @pytest.mark.asyncio
    async def test_request_id_on_error_response(self, app_client):
        from unittest.mock import AsyncMock

        with patch(
            "applerum.routers.generate.generate_completion", new_callable=AsyncMock
        ) as mock_gen:
            mock_gen.side_effect = ValueError("test error")
            resp = await app_client.post(
                "/api/generate",
                json={"model": "qwen3", "prompt": "hi", "stream": False},
            )
        assert resp.status_code == 400
        assert "x-request-id" in resp.headers
        assert len(resp.headers["x-request-id"]) == 36

    @pytest.mark.asyncio
    async def test_request_id_header_present_on_simple_route(self, app_client):
        """Verify X-Request-ID header is present on all responses."""
        resp = await app_client.get("/api/version")
        assert resp.status_code == 200
        assert "x-request-id" in resp.headers


class TestRequestIDFormatter:
    def test_formatter_adds_prefix_when_request_id_set(self):
        import logging

        from applerum.context import RequestIDFormatter, request_id_var

        formatter = RequestIDFormatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Processing request",
            args=(),
            exc_info=None,
        )

        token = request_id_var.set("abc12345-1234-1234-1234-123456789abc")
        try:
            result = formatter.format(record)
            assert "[abc12345] " in result
            assert "Processing request" in result
        finally:
            request_id_var.reset(token)

    def test_formatter_no_prefix_when_request_id_not_set(self):
        import logging

        from applerum.context import RequestIDFormatter

        formatter = RequestIDFormatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Processing request",
            args=(),
            exc_info=None,
        )

        result = formatter.format(record)
        assert "Processing request" in result
        assert "[abc12345]" not in result


class TestLifespanRollback:
    @pytest.mark.asyncio
    async def test_failed_startup_unregisters_collector(
        self, registry, mock_store, monkeypatch, tmp_path
    ):
        """A startup that fails after the stats collector is registered must
        unregister it (and stop the manager), so a later create_app()/lifespan
        doesn't hit a duplicate-collector error against the module-level
        REGISTRY (#626)."""
        from unittest.mock import AsyncMock

        from applerum.app import create_app, lifespan

        monkeypatch.setattr("applerum.app.settings.models_dir", tmp_path / "m")

        # First startup fails inside the agent scan (after the collector is
        # registered).
        app = create_app()
        monkeypatch.setattr("applerum.app.settings.agent_enabled", True)
        failing = MagicMock()
        failing.startup = AsyncMock(side_effect=RuntimeError("startup boom"))
        app.state.agent_service = failing

        with pytest.raises(RuntimeError, match="startup boom"):
            async with lifespan(app):
                pass

        # A second, clean startup must succeed — the first must not have left a
        # collector registered.
        monkeypatch.setattr("applerum.app.settings.agent_enabled", False)
        app2 = create_app()
        async with lifespan(app2):
            pass

    @pytest.mark.asyncio
    async def test_failed_startup_unregisters_collector_even_if_stop_fails(
        self, registry, mock_store, monkeypatch, tmp_path
    ):
        """The rollback must unregister the collector even if manager.stop()
        raises (e.g. a Metal flush failure) — otherwise the duplicate-collector
        poison comes right back on the next create_app() (#626)."""
        from unittest.mock import AsyncMock

        from applerum.app import create_app, lifespan

        monkeypatch.setattr("applerum.app.settings.models_dir", tmp_path / "m")
        # stop() fails only on the first call (the rollback); the second run's
        # clean shutdown succeeds.
        monkeypatch.setattr(
            "applerum.engine.model_manager.ModelManager.stop",
            AsyncMock(side_effect=[RuntimeError("stop boom")] + [None] * 10),
        )

        app = create_app()
        monkeypatch.setattr("applerum.app.settings.agent_enabled", True)
        failing = MagicMock()
        failing.startup = AsyncMock(side_effect=RuntimeError("startup boom"))
        app.state.agent_service = failing

        with pytest.raises(RuntimeError, match="startup boom"):
            async with lifespan(app):
                pass

        # A second, clean startup must still succeed — the collector was
        # unregistered despite stop() raising during the rollback.
        monkeypatch.setattr("applerum.app.settings.agent_enabled", False)
        app2 = create_app()
        async with lifespan(app2):
            pass
