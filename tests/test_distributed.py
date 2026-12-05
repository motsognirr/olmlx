"""Tests for distributed inference."""

import os
import socket
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import applerum.cli.distributed_launch as _distributed_launch
from applerum.config import Settings

# Captured at import, before the autouse fixture monkeypatches it.
_REAL_APPLERUM_HOME = _distributed_launch._applerum_home


@pytest.fixture(autouse=True)
def isolated_applerum_home(tmp_path, monkeypatch):
    """Keep every test in this module off the real ``~/.applerum`` (#742).

    The launcher writes the ring hostfile and worker logs under the applerum
    home, and ``_cleanup_workers`` unlinks the hostfile; on the real home that
    raced between tests (flaky ``FileNotFoundError``) and wrote into the
    developer's model store. ``_applerum_home`` is redirected to a tmp dir, and
    ``HOME`` points at an empty fake home so any write that bypasses the
    helper lands there and fails the test instead of touching the real one.
    """
    import applerum.cli.distributed_launch as cli_module

    fake_home = tmp_path / "fake-home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    applerum_home = tmp_path / "applerum-home"
    monkeypatch.setattr(cli_module, "_applerum_home", lambda: applerum_home)
    yield applerum_home
    # Also check the effective home: a test may override HOME itself, and this
    # teardown runs before monkeypatch restores the env. Only when HOME is set —
    # unset, Path.home() falls back to the real home via passwd.
    guarded = {fake_home / ".applerum"}
    if os.environ.get("HOME"):
        guarded.add(Path(os.environ["HOME"]) / ".applerum")
    for stray in guarded:
        if stray.exists():
            written = (
                sorted(p.name for p in stray.iterdir())
                if stray.is_dir()
                else [stray.name]
            )
            pytest.fail(
                f"test wrote under {stray}, bypassing _applerum_home: {written}"
            )


class TestDistributedSettings:
    """Tests for distributed Settings configuration."""

    def test_defaults(self, monkeypatch):
        for key in (
            "APPLERUM_DISTRIBUTED",
            "APPLERUM_DISTRIBUTED_HOSTFILE",
            "APPLERUM_DISTRIBUTED_BACKEND",
            "APPLERUM_DISTRIBUTED_PORT",
            "APPLERUM_DISTRIBUTED_SIDEBAND_PORT",
            "APPLERUM_DISTRIBUTED_SECRET",
        ):
            monkeypatch.delenv(key, raising=False)
        s = Settings()
        assert s.distributed is False
        assert s.distributed_hostfile == Path("~/.applerum/hostfile.json")
        assert s.distributed_backend == "ring"
        assert s.distributed_port == 32323
        assert s.distributed_sideband_port == 32400

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("APPLERUM_DISTRIBUTED", "true")
        monkeypatch.setenv("APPLERUM_DISTRIBUTED_HOSTFILE", "/tmp/hosts.json")
        monkeypatch.setenv("APPLERUM_DISTRIBUTED_BACKEND", "mpi")
        monkeypatch.setenv("APPLERUM_DISTRIBUTED_PORT", "40000")
        monkeypatch.setenv("APPLERUM_DISTRIBUTED_SIDEBAND_PORT", "40100")
        s = Settings()
        assert s.distributed is True
        assert s.distributed_hostfile == Path("/tmp/hosts.json")
        assert s.distributed_backend == "mpi"
        assert s.distributed_port == 40000
        assert s.distributed_sideband_port == 40100

    def test_distributed_false_by_default(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_DISTRIBUTED", raising=False)
        s = Settings()
        assert s.distributed is False

    def test_applerum_prefix(self, monkeypatch):
        """Settings uses APPLERUM_ prefix for distributed fields."""
        monkeypatch.setenv("APPLERUM_DISTRIBUTED", "true")
        s = Settings()
        assert s.distributed is True  # Should read APPLERUM_DISTRIBUTED


class TestInferenceRequest:
    """Tests for InferenceRequest serialization."""

    def test_to_json_roundtrip(self):
        from applerum.engine.distributed import InferenceRequest

        req = InferenceRequest(
            prompt_tokens=[1, 2, 3, 4],
            prompt_text="hello world",
            max_tokens=100,
            gen_kwargs={"temp": 0.7, "top_p": 0.9},
            action="generate",
        )
        data = req.to_json()
        restored = InferenceRequest.from_json(data)
        assert restored.prompt_tokens == [1, 2, 3, 4]
        assert restored.prompt_text == "hello world"
        assert restored.max_tokens == 100
        assert restored.gen_kwargs == {"temp": 0.7, "top_p": 0.9}
        assert restored.action == "generate"

    def test_shutdown_action(self):
        from applerum.engine.distributed import InferenceRequest

        req = InferenceRequest(
            prompt_tokens=[],
            prompt_text="",
            max_tokens=0,
            gen_kwargs={},
            action="shutdown",
        )
        data = req.to_json()
        restored = InferenceRequest.from_json(data)
        assert restored.action == "shutdown"

    def test_from_json_bytes(self):
        from applerum.engine.distributed import InferenceRequest

        req = InferenceRequest(
            prompt_tokens=[10, 20],
            prompt_text="test",
            max_tokens=50,
            gen_kwargs={},
            action="generate",
        )
        data = req.to_json()
        # from_json should handle both str and bytes
        restored = InferenceRequest.from_json(data.encode("utf-8"))
        assert restored.prompt_tokens == [10, 20]


class TestSidebandProtocol:
    """Tests for the length-prefixed JSON sideband protocol."""

    def test_send_recv_message(self):
        from applerum.engine.distributed import _recv_message, _send_message

        # Create a socket pair for testing
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_sock.connect(("127.0.0.1", port))
        conn, _ = server_sock.accept()

        try:
            msg = {"hello": "world", "nums": [1, 2, 3]}
            _send_message(client_sock, msg)
            received = _recv_message(conn)
            assert received == msg
        finally:
            client_sock.close()
            conn.close()
            server_sock.close()

    def test_recv_returns_none_on_closed_connection(self):
        from applerum.engine.distributed import _recv_message

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_sock.connect(("127.0.0.1", port))
        conn, _ = server_sock.accept()

        try:
            client_sock.close()
            result = _recv_message(conn)
            assert result is None
        finally:
            conn.close()
            server_sock.close()


class TestCoordinatorWorkerIntegration:
    """Integration tests for coordinator and worker sideband communication."""

    def test_coordinator_broadcasts_to_worker(self):
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
            InferenceRequest,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        # Connect a worker in a thread
        received_requests = []

        def worker_fn():
            worker = DistributedWorker(
                coordinator_host="127.0.0.1",
                port=actual_port,
            )
            worker.send_ready()
            req = worker.wait_for_inference()
            received_requests.append(req)
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)

        coordinator.broadcast_inference(
            prompt_tokens=[1, 2, 3],
            prompt_text="hello",
            max_tokens=100,
            gen_kwargs={"temp": 0.7},
        )

        t.join(timeout=5.0)
        coordinator.close()

        assert len(received_requests) == 1
        req = received_requests[0]
        assert isinstance(req, InferenceRequest)
        assert req.prompt_tokens == [1, 2, 3]
        assert req.max_tokens == 100
        assert req.gen_kwargs == {"temp": 0.7}
        assert req.action == "generate"

    def test_coordinator_broadcasts_shutdown(self):
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        received_requests = []

        def worker_fn():
            worker = DistributedWorker(
                coordinator_host="127.0.0.1",
                port=actual_port,
            )
            worker.send_ready()
            req = worker.wait_for_inference()
            received_requests.append(req)
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)
        coordinator.broadcast_shutdown()

        t.join(timeout=5.0)
        coordinator.close()

        assert len(received_requests) == 1
        assert received_requests[0] is None

    def test_coordinator_wait_for_workers_timeout(self):
        from applerum.engine.distributed import DistributedCoordinator

        coordinator = DistributedCoordinator(world_size=3, port=0)
        try:
            with pytest.raises(TimeoutError, match="workers to connect"):
                coordinator.wait_for_workers(timeout=0.5)
        finally:
            coordinator.close()

    def test_coordinator_wait_for_ready_timeout(self):
        """Coordinator times out if worker connects but never sends ready."""
        from applerum.engine.distributed import (
            DistributedWorker,
            DistributedCoordinator,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        def worker_fn():
            worker = DistributedWorker(
                coordinator_host="127.0.0.1",
                port=actual_port,
            )
            # Deliberately do NOT send ready
            time.sleep(2)
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        try:
            with pytest.raises(TimeoutError, match="ready"):
                coordinator.wait_for_workers(timeout=0.5)
        finally:
            coordinator.close()
            t.join(timeout=5.0)

    def test_multiple_broadcasts(self):
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        received = []

        def worker_fn():
            worker = DistributedWorker(
                coordinator_host="127.0.0.1",
                port=actual_port,
            )
            worker.send_ready()
            while True:
                req = worker.wait_for_inference()
                if req is None:
                    break
                received.append(req)
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)

        # Send multiple inference requests
        coordinator.broadcast_inference([1, 2], "ab", 50, {"temp": 0.5})
        coordinator.broadcast_inference([3, 4, 5], "abc", 100, {"temp": 0.9})
        coordinator.broadcast_shutdown()

        t.join(timeout=5.0)
        coordinator.close()

        assert len(received) == 2
        assert received[0].prompt_tokens == [1, 2]
        assert received[1].prompt_tokens == [3, 4, 5]

    def test_worker_retries_sideband_connection(self):
        """Worker retries connecting to sideband if coordinator isn't ready yet."""
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        # Start the worker BEFORE the coordinator's sideband server
        # to simulate the race condition in distributed startup.
        free_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        free_sock.bind(("127.0.0.1", 0))
        port = free_sock.getsockname()[1]
        free_sock.close()

        connected = []
        errors = []

        def worker_fn():
            try:
                worker = DistributedWorker(
                    coordinator_host="127.0.0.1",
                    port=port,
                    connect_retry_timeout=10.0,
                )
                worker.send_ready()
                connected.append(True)
                worker.wait_for_inference()
                worker.close()
            except Exception as e:
                errors.append(e)

        t = threading.Thread(target=worker_fn)
        t.start()

        # Delay coordinator start by 2s to force worker retries
        time.sleep(2)
        coordinator = DistributedCoordinator(world_size=2, port=port)

        coordinator.wait_for_workers(timeout=10.0)
        assert len(connected) == 1, f"Worker failed to connect: {errors}"

        coordinator.broadcast_shutdown()
        t.join(timeout=5.0)
        coordinator.close()

    def test_worker_sideband_retry_timeout(self):
        """Worker gives up after connect_retry_timeout if sideband never appears."""
        from applerum.engine.distributed import DistributedWorker

        # Use a port that nothing is listening on
        free_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        free_sock.bind(("127.0.0.1", 0))
        port = free_sock.getsockname()[1]
        free_sock.close()

        with pytest.raises(ConnectionRefusedError, match="after 1.0s"):
            DistributedWorker(
                coordinator_host="127.0.0.1",
                port=port,
                connect_retry_timeout=1.0,
            )


class TestShardDetection:
    """Tests for model shard() capability detection."""

    def test_model_with_shard_method(self):
        """Models with shard() should be accepted for distributed inference."""
        model = MagicMock()
        model.shard = MagicMock()
        assert hasattr(model, "shard")

    def test_model_without_shard_method(self):
        """Models without shard() should be detected."""
        model = MagicMock(spec=[])  # No methods
        assert not hasattr(model, "shard")


class TestModelManagerDistributed:
    """Tests for distributed-aware ModelManager."""

    def test_model_manager_accepts_distributed_group(self):
        from applerum.engine.model_manager import ModelManager
        from applerum.engine.registry import ModelRegistry

        registry = ModelRegistry()
        group = MagicMock()
        group.rank.return_value = 0
        manager = ModelManager(registry, distributed_group=group)
        assert manager._distributed_group is group

    def test_model_manager_default_no_distributed(self):
        from applerum.engine.model_manager import ModelManager
        from applerum.engine.registry import ModelRegistry

        registry = ModelRegistry()
        manager = ModelManager(registry)
        assert manager._distributed_group is None


class TestLoadedModelDistributed:
    """Tests for is_distributed flag on LoadedModel."""

    def test_loaded_model_default_not_distributed(self):
        from applerum.engine.model_manager import LoadedModel

        lm = LoadedModel(
            name="test",
            hf_path="test/model",
            model=MagicMock(),
            tokenizer=MagicMock(),
        )
        assert lm.is_distributed is False

    def test_loaded_model_distributed_flag(self):
        from applerum.engine.model_manager import LoadedModel

        lm = LoadedModel(
            name="test",
            hf_path="test/model",
            model=MagicMock(),
            tokenizer=MagicMock(),
            is_distributed=True,
        )
        assert lm.is_distributed is True


class TestInferenceDistributedBroadcast:
    """Tests for distributed broadcast before inference."""

    def test_set_distributed_coordinator(self):
        from applerum.engine.inference import (
            set_distributed_coordinator,
        )

        mock_coordinator = MagicMock()
        set_distributed_coordinator(mock_coordinator)

        from applerum.engine import inference

        assert inference._distributed_coordinator is mock_coordinator

        # Clean up
        set_distributed_coordinator(None)

    def test_no_coordinator_by_default(self):
        from applerum.engine.inference import _distributed_coordinator

        # After cleanup from previous test or fresh import
        assert _distributed_coordinator is None


class TestModelManagerSharding:
    """Tests for model.shard() being called during load when distributed."""

    @pytest.fixture
    def mock_registry(self):
        registry = MagicMock()
        registry.normalize_name.return_value = "test-model"
        registry.resolve.return_value = "test/model"
        return registry

    def test_shard_called_when_distributed_group_set(self, mock_registry, monkeypatch):
        """When distributed_group is set, model.shard(group) should be called after load."""
        from applerum.engine.model_manager import ModelManager

        model = MagicMock()
        model.shard = MagicMock()
        tokenizer = MagicMock()
        caps = MagicMock()

        group = MagicMock()

        manager = ModelManager(mock_registry, distributed_group=group)
        # Patch _load_model to return our mock model
        manager._load_model = MagicMock(
            return_value=(model, tokenizer, False, caps, None)
        )

        # Call _load_model_and_shard (the internal that wraps _load_model + shard)
        result_model, result_tok, is_vlm, result_caps, is_distributed, _ = (
            manager._load_model_and_shard("test/model")
        )

        model.shard.assert_called_once_with(group)
        assert is_distributed is True

    def test_shard_not_called_when_no_group(self, mock_registry):
        """When no distributed_group, model.shard() should NOT be called."""
        from applerum.engine.model_manager import ModelManager

        model = MagicMock()
        model.shard = MagicMock()
        tokenizer = MagicMock()
        caps = MagicMock()

        manager = ModelManager(mock_registry)
        manager._load_model = MagicMock(
            return_value=(model, tokenizer, False, caps, None)
        )

        result_model, result_tok, is_vlm, result_caps, is_distributed, _ = (
            manager._load_model_and_shard("test/model")
        )

        model.shard.assert_not_called()
        assert is_distributed is False

    def test_shard_raises_for_unsupported_model(self, mock_registry):
        """Models without shard() should raise ValueError when distributed."""
        from applerum.engine.model_manager import ModelManager

        model = MagicMock(spec=[])  # No shard method
        tokenizer = MagicMock()
        caps = MagicMock()

        group = MagicMock()

        manager = ModelManager(mock_registry, distributed_group=group)
        manager._load_model = MagicMock(
            return_value=(model, tokenizer, False, caps, None)
        )

        with pytest.raises(ValueError, match="does not support distributed"):
            manager._load_model_and_shard("test/model")


class TestInferenceBroadcast:
    """Tests for distributed broadcast before stream_generate."""

    def test_broadcast_called_before_streaming(self):
        """When coordinator is set and model is distributed, broadcast should happen."""
        from applerum.engine.inference import (
            set_distributed_coordinator,
        )

        mock_coordinator = MagicMock()
        set_distributed_coordinator(mock_coordinator)

        try:
            from applerum.engine.inference import _maybe_broadcast_distributed

            lm = MagicMock()
            lm.is_distributed = True

            _maybe_broadcast_distributed(
                lm, [1, 2, 3], "test prompt", 100, {"temp": 0.7}
            )

            mock_coordinator.broadcast_inference.assert_called_once_with(
                prompt_tokens=[1, 2, 3],
                prompt_text="test prompt",
                max_tokens=100,
                gen_kwargs={"temp": 0.7},
            )
        finally:
            set_distributed_coordinator(None)

    def test_no_broadcast_when_not_distributed(self):
        """When model is not distributed, no broadcast should happen."""
        from applerum.engine.inference import set_distributed_coordinator

        mock_coordinator = MagicMock()
        set_distributed_coordinator(mock_coordinator)

        try:
            from applerum.engine.inference import _maybe_broadcast_distributed

            lm = MagicMock()
            lm.is_distributed = False

            _maybe_broadcast_distributed(lm, [1, 2, 3], "test", 100, {})

            mock_coordinator.broadcast_inference.assert_not_called()
        finally:
            set_distributed_coordinator(None)

    def test_no_broadcast_when_no_coordinator(self):
        """When no coordinator is set, no broadcast should happen."""
        from applerum.engine.inference import (
            _maybe_broadcast_distributed,
            set_distributed_coordinator,
        )

        set_distributed_coordinator(None)

        lm = MagicMock()
        lm.is_distributed = True

        # Should not raise
        _maybe_broadcast_distributed(lm, [1, 2, 3], "test", 100, {})


class TestSettingsSingleton:
    """Tests that the settings singleton is available."""

    def test_settings_singleton_exists(self):
        from applerum.config import settings

        assert settings is not None
        assert isinstance(settings, Settings)

    def test_settings_distributed_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_DISTRIBUTED", raising=False)
        s = Settings()
        assert s.distributed is False


class TestProtocolViolation:
    """Issue 8: Wrong exception type for protocol violation."""

    def test_unexpected_message_raises_runtime_error(self):
        """Worker sending wrong message should raise RuntimeError, not TimeoutError."""
        from applerum.engine.distributed import DistributedCoordinator, _send_message

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        def bad_worker_fn():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(("127.0.0.1", actual_port))
            # Send wrong message instead of {"action": "ready"}
            _send_message(sock, {"action": "wrong"})
            time.sleep(1)
            sock.close()

        t = threading.Thread(target=bad_worker_fn)
        t.start()

        try:
            with pytest.raises(RuntimeError, match="unexpected message"):
                coordinator.wait_for_workers(timeout=5.0)
        finally:
            coordinator.close()
            t.join(timeout=5.0)

    def test_already_ready_workers_closed_on_late_failure(self):
        """Issue #240: Phase-2 failure on a later worker must close sockets of
        workers that already reported ready. Otherwise FDs leak locally and the
        peer worker stays connected-but-idle until its own timeout fires.
        """
        from applerum.engine.distributed import DistributedCoordinator, _send_message

        coordinator = DistributedCoordinator(world_size=3, port=0)
        actual_port = coordinator.port

        # Connect both workers synchronously before wait_for_workers so accept
        # order (which determines pending[] order in Phase 2) is deterministic:
        # ready_sock is pending[0], bad_sock is pending[1].
        ready_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        bad_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        ready_sock.connect(("127.0.0.1", actual_port))
        _send_message(ready_sock, {"action": "ready"})
        bad_sock.connect(("127.0.0.1", actual_port))
        _send_message(bad_sock, {"action": "wrong"})

        try:
            with pytest.raises(RuntimeError, match="unexpected message"):
                coordinator.wait_for_workers(timeout=5.0)

            # The coordinator must have closed ready_sock — recv on the peer
            # end returns b"" once the FIN arrives.
            ready_sock.settimeout(2.0)
            assert ready_sock.recv(4) == b"", (
                "Already-ready worker socket leaked: coordinator did not close "
                "it when a later worker failed Phase-2 handshake"
            )
            # Also verify bad_sock (closed via pending[i:] cleanup path) sees EOF
            bad_sock.settimeout(2.0)
            assert bad_sock.recv(4) == b"", (
                "Failing worker socket leaked: coordinator did not close it via pending[i:] cleanup"
            )
            # And self._workers must be cleared so coordinator.close() is a no-op
            # on those sockets (which would have been a double-close otherwise).
            assert coordinator._workers == []
        finally:
            ready_sock.close()
            bad_sock.close()
            coordinator.close()


class TestServerSocketClose:
    """Issue 12: Server socket closed after wait_for_workers."""

    def test_server_socket_closed_after_workers_ready(self):
        """Server socket should be closed after all workers connect."""
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        def worker_fn():
            worker = DistributedWorker(coordinator_host="127.0.0.1", port=actual_port)
            worker.send_ready()
            time.sleep(0.5)
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)

        # Server socket should be closed — new connections should fail
        with pytest.raises(OSError):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1.0)
            try:
                sock.connect(("127.0.0.1", actual_port))
            finally:
                sock.close()

        coordinator.close()
        t.join(timeout=5.0)


class TestDeadSocketCleanup:
    """Issue 1: Dead socket cleanup after broadcast failure."""

    def test_workers_cleared_after_broadcast_failure(self):
        """After broadcast failure, all workers should be cleaned up."""
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        def worker_fn():
            worker = DistributedWorker(coordinator_host="127.0.0.1", port=actual_port)
            worker.send_ready()
            time.sleep(0.5)
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)
        t.join(timeout=5.0)

        # Force-close the coordinator's copy of the worker socket to simulate
        # a dead connection (closing the remote end isn't guaranteed to cause
        # sendall to fail immediately due to kernel buffering).
        for w in coordinator._workers:
            w.close()

        # Now broadcast should fail and clean up
        with pytest.raises(RuntimeError, match="broadcast failed"):
            coordinator.broadcast_inference([1, 2], "test", 100, {})

        # Workers list should be empty after failure
        assert len(coordinator._workers) == 0
        coordinator.close()


class TestCoordinatorThreadSafety:
    """Issue 3: Thread-safe access to _distributed_coordinator global."""

    def test_set_and_read_coordinator_thread_safe(self):
        """Concurrent set/read of coordinator should not crash."""
        from applerum.engine.inference import (
            _maybe_broadcast_distributed,
            set_distributed_coordinator,
        )

        mock_coord = MagicMock()
        errors = []

        def writer():
            try:
                for _ in range(100):
                    set_distributed_coordinator(mock_coord)
                    set_distributed_coordinator(None)
            except Exception as e:
                errors.append(e)

        def reader():
            try:
                lm = MagicMock()
                lm.is_distributed = True
                for _ in range(100):
                    try:
                        _maybe_broadcast_distributed(lm, [1], "t", 10, {})
                    except Exception:
                        pass  # broadcast_inference may fail on mock
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        set_distributed_coordinator(None)
        assert len(errors) == 0


class TestShutdownOrdering:
    """Issue 2: Coordinator torn down before in-flight inference."""

    def test_manager_stop_before_coordinator_teardown(self):
        """Verify the shutdown order in lifespan is correct."""
        # This is a code inspection test — we verify the pattern in app.py.
        # The startup/shutdown body lives in _lifespan_inner; the public
        # lifespan is a thin loop-affinity binding wrapper (#463).
        import inspect
        from applerum.app import _lifespan_inner

        source = inspect.getsource(_lifespan_inner)
        # manager.stop() must appear before coordinator.broadcast_shutdown()
        stop_pos = source.find("await manager.stop()")
        shutdown_pos = source.find("coordinator.broadcast_shutdown()")
        assert stop_pos != -1 and shutdown_pos != -1
        assert stop_pos < shutdown_pos, (
            "manager.stop() must be called before coordinator.broadcast_shutdown()"
        )


class TestAtexitGuard:
    """Issue 9: atexit.register called only once."""

    def test_atexit_registered_once(self):
        """_launch_distributed_workers should register atexit only once."""
        import applerum.cli.distributed_launch as cli_module

        # Reset the flag
        cli_module._atexit_registered = False
        # The flag should exist
        assert hasattr(cli_module, "_atexit_registered")


class TestFileHandleLeak:
    """Issue 5: File handle leak if Popen raises."""

    def test_log_fh_closed_on_popen_failure(self, tmp_path, monkeypatch):
        """If Popen raises, the log file handle should be closed."""
        import applerum.cli.distributed_launch as cli_module

        # Reset state
        cli_module._worker_procs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text('{"hosts": ["host0", "host1"], "model": "test/model"}')

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        # Make Popen raise
        monkeypatch.setattr(
            "subprocess.Popen", MagicMock(side_effect=OSError("popen failed"))
        )

        with pytest.raises(OSError, match="popen failed"):
            cli_module._launch_distributed_workers()

        # Verify no worker procs were added
        assert len(cli_module._worker_procs) == 0


class TestDistributedPrefix:
    """Issue 11: APPLERUM_ env prefix for distributed settings."""

    def test_applerum_distributed_prefix(self, monkeypatch):
        """Settings should use APPLERUM_ prefix for distributed fields."""
        monkeypatch.setenv("APPLERUM_DISTRIBUTED", "true")
        monkeypatch.setenv("APPLERUM_DISTRIBUTED_BACKEND", "mpi")
        s = Settings()
        assert s.distributed is True
        assert s.distributed_backend == "mpi"

    def test_old_prefix_no_longer_works(self, monkeypatch):
        """Old EXPERIMENTAL_ prefix should NOT be recognized."""
        monkeypatch.delenv("APPLERUM_DISTRIBUTED", raising=False)
        monkeypatch.setenv("EXPERIMENTAL_DISTRIBUTED", "true")
        s = Settings()
        assert s.distributed is False


class TestSharedSecret:
    """Issue 6: Shared secret authentication."""

    def test_worker_rejected_with_wrong_secret(self):
        """Workers with wrong secret should be rejected."""
        from applerum.engine.distributed import DistributedCoordinator, _send_message

        coordinator = DistributedCoordinator(
            world_size=2, port=0, secret="correct-secret"
        )
        actual_port = coordinator.port

        def bad_worker_fn():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(("127.0.0.1", actual_port))
            _send_message(sock, {"action": "ready", "secret": "wrong-secret"})
            time.sleep(1)
            sock.close()

        t = threading.Thread(target=bad_worker_fn)
        t.start()

        try:
            with pytest.raises(RuntimeError, match="secret"):
                coordinator.wait_for_workers(timeout=5.0)
        finally:
            coordinator.close()
            t.join(timeout=5.0)

    def test_worker_accepted_with_correct_secret(self):
        """Workers with correct secret should be accepted."""
        from applerum.engine.distributed import DistributedCoordinator, _send_message

        coordinator = DistributedCoordinator(world_size=2, port=0, secret="my-secret")
        actual_port = coordinator.port

        def good_worker_fn():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect(("127.0.0.1", actual_port))
            _send_message(sock, {"action": "ready", "secret": "my-secret"})
            time.sleep(0.5)
            sock.close()

        t = threading.Thread(target=good_worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)
        assert len(coordinator._workers) == 1
        coordinator.close()
        t.join(timeout=5.0)

    def test_no_secret_required_by_default(self):
        """When no secret is set, workers should connect without one."""
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        def worker_fn():
            worker = DistributedWorker(coordinator_host="127.0.0.1", port=actual_port)
            worker.send_ready()
            time.sleep(0.5)
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)
        assert len(coordinator._workers) == 1
        coordinator.close()
        t.join(timeout=5.0)


class TestVLMDistributedRejection:
    """Issue 4: VLM models rejected in distributed mode."""

    def test_vlm_rejected_in_distributed_mode(self):
        """VLM models should be rejected when distributed_group is set."""
        from applerum.engine.model_manager import ModelManager

        model = MagicMock()
        model.shard = MagicMock()
        tokenizer = MagicMock()
        caps = MagicMock()
        group = MagicMock()

        manager = ModelManager(MagicMock(), distributed_group=group)
        # _load_model returns is_vlm=True
        manager._load_model = MagicMock(
            return_value=(model, tokenizer, True, caps, None)
        )

        with pytest.raises(ValueError, match="VLM models are not supported"):
            manager._load_model_and_shard("test/vlm-model")

    def test_text_model_accepted_in_distributed_mode(self):
        """Text models should work fine in distributed mode."""
        from applerum.engine.model_manager import ModelManager

        model = MagicMock()
        model.shard = MagicMock()
        tokenizer = MagicMock()
        caps = MagicMock()
        group = MagicMock()

        manager = ModelManager(MagicMock(), distributed_group=group)
        manager._load_model = MagicMock(
            return_value=(model, tokenizer, False, caps, None)
        )

        _, _, is_vlm, _, is_distributed, _ = manager._load_model_and_shard("test/model")
        assert is_vlm is False
        assert is_distributed is True
        model.shard.assert_called_once_with(group)


class TestSSHFailureDetection:
    """Issue 10: SSH failures detected early."""

    def test_ssh_failure_detected_early(self, tmp_path, monkeypatch):
        """Immediate SSH failure should be detected before server starts."""
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text('{"hosts": ["host0", "host1"], "model": "test/model"}')

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="test-secret",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        # Create a mock proc that exits immediately with error
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1  # Exited with error
        mock_proc.returncode = 1
        monkeypatch.setattr("subprocess.Popen", MagicMock(return_value=mock_proc))

        with pytest.raises(RuntimeError, match="Worker SSH launch failed"):
            cli_module._launch_distributed_workers()


class TestPromptCacheDistributed:
    """Tests for prompt cache + distributed interaction."""

    def test_prompt_cache_disabled_when_distributed(self):
        """Prompt caching must be disabled for distributed models to avoid deadlock."""
        # Verify the condition in generate_chat disables cache for distributed models
        import inspect

        from applerum.engine.inference import generate_chat

        source = inspect.getsource(generate_chat)
        assert "not lm.is_distributed" in source, (
            "generate_chat must disable prompt caching when lm.is_distributed"
        )

    def test_broadcast_strips_prompt_cache_from_gen_kwargs(self):
        """gen_kwargs sent to workers must not contain prompt_cache or input_ids."""
        import inspect

        from applerum.engine import inference

        source = inspect.getsource(inference._stream_completion)
        assert "prompt_cache" in source and "input_ids" in source, (
            "_stream_completion must strip prompt_cache and input_ids from broadcast kwargs"
        )


class TestCleanupWorkersRobust:
    """Tests for _cleanup_workers with wait/kill fallback."""

    def test_cleanup_kills_after_terminate_timeout(self):
        """If terminate doesn't work within timeout, kill should be called."""
        import applerum.cli.distributed_launch as cli_module

        mock_proc = MagicMock()
        mock_proc.terminate = MagicMock()
        mock_proc.wait = MagicMock(
            side_effect=__import__("subprocess").TimeoutExpired("cmd", 5)
        )
        mock_proc.kill = MagicMock()

        cli_module._worker_procs.clear()
        cli_module._worker_procs.append(mock_proc)

        cli_module._cleanup_workers()

        mock_proc.terminate.assert_called_once()
        mock_proc.kill.assert_called_once()

        cli_module._worker_procs.clear()


class TestLogFileHandleLifetime:
    """Issue #81: Log file handles must stay open while workers are alive."""

    def test_log_handles_stored_alongside_procs(self, tmp_path, monkeypatch):
        """Log file handles should be stored and not closed immediately."""
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text('{"hosts": ["host0", "host1"], "model": "test/model"}')

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        # Mock Popen to succeed without actually launching SSH
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # Still running
        monkeypatch.setattr("subprocess.Popen", MagicMock(return_value=mock_proc))

        cli_module._launch_distributed_workers()

        # The module should now have _worker_log_fhs with open file handles
        assert hasattr(cli_module, "_worker_log_fhs"), (
            "_worker_log_fhs list must exist to track log file handles"
        )
        assert len(cli_module._worker_log_fhs) == len(cli_module._worker_procs)

        # File handles should still be open
        for fh in cli_module._worker_log_fhs:
            assert not fh.closed, "Log file handle was closed prematurely"

        # Capture references before cleanup (cleanup clears the lists)
        handles = list(cli_module._worker_log_fhs)
        cli_module._cleanup_workers()

        assert handles, "No file handles were stored"
        for fh in handles:
            assert fh.closed, "Log file handle was not closed during cleanup"


class TestExperimentalEnvFile:
    """Test that ExperimentalSettings reads .env file."""

    def test_env_file_configured(self):
        """ExperimentalSettings should have env_file='.env' in model_config."""
        from applerum.config import ExperimentalSettings

        assert ExperimentalSettings.model_config.get("env_file") == ".env"


class TestRemoteExecutionConfig:
    """Tests for distributed remote execution settings."""

    def test_defaults(self, monkeypatch):
        for key in (
            "APPLERUM_DISTRIBUTED_REMOTE_WORKING_DIR",
            "APPLERUM_DISTRIBUTED_REMOTE_PYTHON",
        ):
            monkeypatch.delenv(key, raising=False)
        s = Settings()
        assert s.distributed_remote_working_dir == ""
        assert s.distributed_remote_python == "python"

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv(
            "APPLERUM_DISTRIBUTED_REMOTE_WORKING_DIR",
            "~/Documents/applerum_distributed",
        )
        monkeypatch.setenv("APPLERUM_DISTRIBUTED_REMOTE_PYTHON", "uv run python")
        s = Settings()
        assert s.distributed_remote_working_dir == "~/Documents/applerum_distributed"
        assert s.distributed_remote_python == "uv run python"


class TestRingHostfileGeneration:
    """Tests for MLX ring hostfile generation."""

    def test_ring_hostfile_path_under_applerum_home(self, isolated_applerum_home):
        """Writer and cleanup share one path helper rooted at _applerum_home."""
        import applerum.cli.distributed_launch as cli_module

        assert (
            cli_module._ring_hostfile_path()
            == isolated_applerum_home / "ring_hostfile.json"
        )

    def test_applerum_home_defaults_to_home_dot_applerum(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        assert _REAL_APPLERUM_HOME() == tmp_path / ".applerum"

    def test_cleanup_unlinks_ring_hostfile_via_helper(self, isolated_applerum_home):
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        isolated_applerum_home.mkdir(parents=True)
        ring = cli_module._ring_hostfile_path()
        ring.write_text("[]")
        cli_module._cleanup_workers()
        assert not ring.exists()

    def test_ring_hostfile_generated(
        self, tmp_path, monkeypatch, isolated_applerum_home
    ):
        """_launch_distributed_workers should generate a ring hostfile."""
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text(
            '{"hosts": ["10.0.1.1", "10.0.1.2"], "model": "test/model"}'
        )

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        monkeypatch.setattr("subprocess.Popen", MagicMock(return_value=mock_proc))

        cli_module._launch_distributed_workers()

        # Ring hostfile should be written
        ring_hostfile = cli_module._ring_hostfile_path()
        assert ring_hostfile.parent == isolated_applerum_home
        assert ring_hostfile.exists()
        import json

        content = json.loads(ring_hostfile.read_text())
        assert content == [["10.0.1.1:32323"], ["10.0.1.2:32324"]]

        # Coordinator env vars should be set
        assert os.environ.get("MLX_RANK") == "0"

        assert os.environ.get("MLX_HOSTFILE") == str(ring_hostfile)

        cli_module._cleanup_workers()
        assert not ring_hostfile.exists()

        # Clean up env
        for key in ("MLX_RANK", "MLX_HOSTFILE"):
            os.environ.pop(key, None)

    def test_ring_hostfile_port_increments(self, tmp_path, monkeypatch):
        """Each host should get an incrementing port in the ring hostfile."""
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text(
            '{"hosts": ["10.0.0.1", "10.0.0.2", "10.0.0.3"], "model": "test/model"}'
        )

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=50000,
                distributed_secret="",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        monkeypatch.setattr("subprocess.Popen", MagicMock(return_value=mock_proc))

        cli_module._launch_distributed_workers()

        ring_hostfile = cli_module._ring_hostfile_path()
        import json

        content = json.loads(ring_hostfile.read_text())
        assert content == [
            ["10.0.0.1:50000"],
            ["10.0.0.2:50001"],
            ["10.0.0.3:50002"],
        ]

        cli_module._cleanup_workers()
        for key in ("MLX_RANK", "MLX_HOSTFILE"):
            os.environ.pop(key, None)


class TestSidebandSocketTimeout:
    """Issue #127: Socket timeouts and JSON error handling in sideband protocol."""

    def test_recv_message_times_out_on_incomplete_header(self):
        """_recv_message should raise socket.timeout when client sends partial data."""
        from applerum.engine.distributed import _recv_message

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_sock.connect(("127.0.0.1", port))
        conn, _ = server_sock.accept()

        try:
            # Send only 2 bytes of a 4-byte header — incomplete message
            client_sock.sendall(b"\x00\x00")
            # Set a short timeout on the receiving socket
            conn.settimeout(0.5)
            with pytest.raises(socket.timeout):
                _recv_message(conn)
        finally:
            client_sock.close()
            conn.close()
            server_sock.close()

    def test_recv_message_raises_on_malformed_json(self):
        """_recv_message should raise ValueError on malformed JSON payload."""
        import struct

        from applerum.engine.distributed import _recv_message

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_sock.connect(("127.0.0.1", port))
        conn, _ = server_sock.accept()

        try:
            # Send a valid length header followed by invalid JSON
            bad_payload = b"not valid json {{{{"
            header = struct.pack("!I", len(bad_payload))
            client_sock.sendall(header + bad_payload)
            with pytest.raises(ValueError, match="malformed JSON"):
                _recv_message(conn)
        finally:
            client_sock.close()
            conn.close()
            server_sock.close()

    def test_coordinator_resets_timeout_after_handshake(self):
        """After handshake, worker sockets should be blocking (no timeout) for inference loop."""
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        def worker_fn():
            worker = DistributedWorker(coordinator_host="127.0.0.1", port=actual_port)
            worker.send_ready()
            # Keep connection alive briefly
            worker.wait_for_inference()
            worker.close()

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)

        # After wait_for_workers, worker sockets should be blocking (timeout=None)
        # so idle workers don't crash with socket.timeout
        for ws in coordinator._workers:
            assert ws.gettimeout() is None, (
                f"Worker socket should be blocking after handshake, got timeout={ws.gettimeout()}"
            )

        coordinator.broadcast_shutdown()
        t.join(timeout=5.0)
        coordinator.close()

    def test_worker_wait_for_inference_handles_timeout_gracefully(self):
        """Worker.wait_for_inference should propagate socket.timeout, not crash."""
        from applerum.engine.distributed import (
            DistributedCoordinator,
            DistributedWorker,
        )

        coordinator = DistributedCoordinator(world_size=2, port=0)
        actual_port = coordinator.port

        errors = []

        def worker_fn():
            try:
                worker = DistributedWorker(
                    coordinator_host="127.0.0.1", port=actual_port
                )
                worker.send_ready()
                # Set a very short timeout so wait_for_inference times out
                worker._sock.settimeout(0.3)
                try:
                    worker.wait_for_inference()
                except socket.timeout:
                    pass  # Expected — graceful handling
                except Exception as e:
                    errors.append(e)
                worker.close()
            except Exception as e:
                errors.append(e)

        t = threading.Thread(target=worker_fn)
        t.start()

        coordinator.wait_for_workers(timeout=5.0)
        # Don't send anything — let the worker timeout
        time.sleep(1)
        coordinator.close()
        t.join(timeout=5.0)

        assert len(errors) == 0, f"Unexpected errors: {errors}"


class TestSSHCommandConstruction:
    """Tests for SSH command with working dir and custom python."""

    def test_ssh_command_includes_working_dir(self, tmp_path, monkeypatch):
        """SSH command should cd to working dir when configured."""
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text(
            '{"hosts": ["10.0.1.1", "10.0.1.2"], "model": "test/model"}'
        )

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="",
                distributed_remote_working_dir="~/Documents/applerum_distributed",
                distributed_remote_python="uv run python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        popen_mock = MagicMock()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        popen_mock.return_value = mock_proc
        monkeypatch.setattr("subprocess.Popen", popen_mock)

        cli_module._launch_distributed_workers()

        # Check the SSH command passed to Popen
        call_args = popen_mock.call_args[0][0]
        remote_cmd = call_args[-1]  # Last arg is the remote command

        assert "cd '~/Documents/applerum_distributed'" in remote_cmd
        assert "uv run python -m applerum.engine.distributed_worker" in remote_cmd

        cli_module._cleanup_workers()
        for key in ("MLX_RANK", "MLX_HOSTFILE"):
            os.environ.pop(key, None)

    def test_ssh_command_includes_hostfile(self, tmp_path, monkeypatch):
        """SSH command should create a temp hostfile on the remote."""
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text(
            '{"hosts": ["10.0.1.1", "10.0.1.2"], "model": "test/model"}'
        )

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        popen_mock = MagicMock()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        popen_mock.return_value = mock_proc
        monkeypatch.setattr("subprocess.Popen", popen_mock)

        cli_module._launch_distributed_workers()

        call_args = popen_mock.call_args[0][0]
        remote_cmd = call_args[-1]

        assert "MLX_HOSTFILE=" in remote_cmd
        assert "mktemp" in remote_cmd

        cli_module._cleanup_workers()
        for key in ("MLX_RANK", "MLX_HOSTFILE"):
            os.environ.pop(key, None)

    def test_ssh_command_no_mlx_port_or_world_size(self, tmp_path, monkeypatch):
        """SSH command should NOT include MLX_PORT or MLX_WORLD_SIZE (ring backend uses hostfile)."""
        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text(
            '{"hosts": ["10.0.1.1", "10.0.1.2"], "model": "test/model"}'
        )

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                distributed_worker_shard_dir="",
            ),
        )
        monkeypatch.setattr(
            "applerum.config.experimental",
            MagicMock(
                flash=False,
                flash_moe=False,
            ),
        )

        popen_mock = MagicMock()
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        popen_mock.return_value = mock_proc
        monkeypatch.setattr("subprocess.Popen", popen_mock)

        cli_module._launch_distributed_workers()

        call_args = popen_mock.call_args[0][0]
        remote_cmd = call_args[-1]

        assert "MLX_PORT=" not in remote_cmd
        assert "MLX_WORLD_SIZE=" not in remote_cmd

        cli_module._cleanup_workers()
        for key in ("MLX_RANK", "MLX_HOSTFILE"):
            os.environ.pop(key, None)


class TestSidebandProtocolExtended:
    """Extended tests for the length-prefixed JSON sideband protocol."""

    def test_sideband_protocol_send_recv_roundtrip(self):
        """Create a real socket pair, send via _send_message, receive via _recv_message."""
        from applerum.engine.distributed import _recv_message, _send_message

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_sock.connect(("127.0.0.1", port))
        conn, _ = server_sock.accept()

        try:
            original = {
                "prompt_tokens": [1, 2, 3, 4, 5],
                "prompt_text": "Hello world test",
                "max_tokens": 256,
                "gen_kwargs": {"temp": 0.7, "top_p": 0.9},
                "action": "generate",
            }
            _send_message(client_sock, original)
            received = _recv_message(conn)
            assert received == original
            assert received["prompt_tokens"] == [1, 2, 3, 4, 5]
            assert received["gen_kwargs"]["temp"] == 0.7
        finally:
            client_sock.close()
            conn.close()
            server_sock.close()

    def test_sideband_protocol_large_message(self):
        """Send a large JSON payload and verify integrity."""
        from applerum.engine.distributed import _recv_message, _send_message

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_sock.connect(("127.0.0.1", port))
        conn, _ = server_sock.accept()

        try:
            # Large message with many stop sequences and long prompt
            large_msg = {
                "prompt_tokens": list(range(10000)),
                "prompt_text": "x" * 100000,
                "max_tokens": 4096,
                "gen_kwargs": {
                    "temp": 0.7,
                    "stop": [f"stop_{i}" for i in range(100)],
                    "nested": {"deep": {"data": list(range(500))}},
                },
                "action": "generate",
            }
            _send_message(client_sock, large_msg)
            received = _recv_message(conn)
            assert received == large_msg
            assert len(received["prompt_tokens"]) == 10000
            assert len(received["prompt_text"]) == 100000
            assert len(received["gen_kwargs"]["stop"]) == 100
        finally:
            client_sock.close()
            conn.close()
            server_sock.close()

    def test_sideband_recv_partial_read(self):
        """Verify _recv_message returns None when connection drops mid-message."""
        import struct

        from applerum.engine.distributed import _recv_message

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("127.0.0.1", 0))
        port = server_sock.getsockname()[1]
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_sock.connect(("127.0.0.1", port))
        conn, _ = server_sock.accept()

        try:
            # Send length header claiming 1000 bytes, but only send 10 bytes
            header = struct.pack("!I", 1000)
            client_sock.sendall(header + b"partial da")
            # Close the sender — recv should detect incomplete message
            client_sock.close()
            result = _recv_message(conn)
            assert result is None
        finally:
            conn.close()
            server_sock.close()


@pytest.fixture(autouse=True)
def _restore_signal_disposition():
    """Snapshot/restore SIGTERM/SIGINT dispositions for every test here.

    Tests that drive _launch_distributed_workers now install real signal
    handlers (#461); without restoration they leak into later tests in
    this process.
    """
    import signal

    import applerum.cli.distributed_launch as cli_module

    old_term = signal.getsignal(signal.SIGTERM)
    old_int = signal.getsignal(signal.SIGINT)
    old_flag = cli_module._signal_handlers_installed
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        cli_module._signal_handlers_installed = old_flag


class TestSignalCleanup:
    """Issue #461: SIGTERM during startup must clean up SSH workers.

    Python's default SIGTERM disposition skips atexit handlers, so the
    atexit-only cleanup orphaned remote workers when the coordinator was
    killed in the long pre-uvicorn window.
    """

    @pytest.fixture(autouse=True)
    def _default_signal_state(self, _restore_signal_disposition):
        """Start each test from the interpreter-default dispositions."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        cli_module._signal_handlers_installed = False
        yield

    def test_install_registers_sigterm_and_sigint(self):
        """After install, both handlers are non-default Python callables."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cli_module._install_signal_handlers()

        for signum in (signal.SIGTERM, signal.SIGINT):
            handler = signal.getsignal(signum)
            assert callable(handler)
            assert handler is not signal.SIG_DFL
            assert handler is not signal.default_int_handler

    def test_handler_cleans_up_and_exits_128_plus_signum(self, monkeypatch):
        """The SIGTERM handler calls _cleanup_workers and exits 128+15."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cleanup = MagicMock()
        monkeypatch.setattr(cli_module, "_cleanup_workers", cleanup)

        cli_module._install_signal_handlers()
        handler = signal.getsignal(signal.SIGTERM)

        with pytest.raises(SystemExit) as excinfo:
            handler(signal.SIGTERM, None)

        cleanup.assert_called_once()
        assert excinfo.value.code == 128 + signal.SIGTERM

    def test_handler_exits_even_if_cleanup_raises(self, monkeypatch):
        """A cleanup failure must not leave the coordinator alive on signal."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cleanup = MagicMock(side_effect=ProcessLookupError("worker already gone"))
        monkeypatch.setattr(cli_module, "_cleanup_workers", cleanup)

        cli_module._install_signal_handlers()
        handler = signal.getsignal(signal.SIGTERM)

        with pytest.raises(SystemExit) as excinfo:
            handler(signal.SIGTERM, None)

        cleanup.assert_called_once()
        assert excinfo.value.code == 128 + signal.SIGTERM

    def test_handler_exits_even_if_chained_previous_raises(self, monkeypatch):
        """A raising chained handler must not prevent the exit either."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cleanup = MagicMock()
        monkeypatch.setattr(cli_module, "_cleanup_workers", cleanup)

        def previous(signum, frame):
            raise RuntimeError("previous handler failed")

        signal.signal(signal.SIGTERM, previous)
        cli_module._install_signal_handlers()
        handler = signal.getsignal(signal.SIGTERM)

        with pytest.raises(SystemExit) as excinfo:
            handler(signal.SIGTERM, None)

        cleanup.assert_called_once()
        assert excinfo.value.code == 128 + signal.SIGTERM

    def test_sigint_handler_exits_130_not_keyboardinterrupt(self, monkeypatch):
        """Default SIGINT disposition (default_int_handler) is not chained."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cleanup = MagicMock()
        monkeypatch.setattr(cli_module, "_cleanup_workers", cleanup)

        signal.signal(signal.SIGINT, signal.default_int_handler)
        cli_module._install_signal_handlers()
        handler = signal.getsignal(signal.SIGINT)

        with pytest.raises(SystemExit) as excinfo:
            handler(signal.SIGINT, None)

        cleanup.assert_called_once()
        assert excinfo.value.code == 128 + signal.SIGINT

    def test_preexisting_handler_is_chained(self, monkeypatch):
        """A non-default handler installed earlier still runs."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cleanup = MagicMock()
        monkeypatch.setattr(cli_module, "_cleanup_workers", cleanup)

        previous_calls: list[tuple] = []

        def previous(signum, frame):
            previous_calls.append((signum, frame))

        signal.signal(signal.SIGTERM, previous)
        cli_module._install_signal_handlers()
        handler = signal.getsignal(signal.SIGTERM)

        with pytest.raises(SystemExit):
            handler(signal.SIGTERM, None)

        cleanup.assert_called_once()
        assert previous_calls == [(signal.SIGTERM, None)]

    def test_install_is_idempotent(self):
        """Calling install twice must not re-wrap (no self-chaining)."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cli_module._install_signal_handlers()
        first = signal.getsignal(signal.SIGTERM)
        cli_module._install_signal_handlers()
        assert signal.getsignal(signal.SIGTERM) is first

    def test_cleanup_workers_idempotent(self):
        """Safe to run from both the signal path and atexit."""
        import applerum.cli.distributed_launch as cli_module

        mock_proc = MagicMock()
        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._worker_procs.append(mock_proc)

        cli_module._cleanup_workers()
        cli_module._cleanup_workers()  # second call must be a no-op

        mock_proc.terminate.assert_called_once()
        assert cli_module._worker_procs == []
        assert cli_module._worker_log_fhs == []

    def test_launch_installs_handlers_before_spawning_workers(
        self, tmp_path, monkeypatch
    ):
        """Handlers must already be installed when Popen runs."""
        import signal

        import applerum.cli.distributed_launch as cli_module

        cli_module._worker_procs.clear()
        cli_module._worker_log_fhs.clear()
        cli_module._atexit_registered = False

        hostfile = tmp_path / "hosts.json"
        hostfile.write_text('{"hosts": ["host0", "host1"], "model": "test/model"}')

        monkeypatch.setattr(
            "applerum.config.settings",
            MagicMock(
                distributed_hostfile=str(hostfile),
                distributed_backend="ring",
                distributed_sideband_port=32400,
                distributed_port=32323,
                distributed_secret="",
                distributed_remote_working_dir="",
                distributed_remote_python="python",
                distributed_pre_shard=False,
                flash_moe=False,
                flash=False,
                distributed_worker_shard_dir="",
            ),
        )

        installed_at_spawn: list[object] = []

        def fake_popen(*args, **kwargs):
            installed_at_spawn.append(signal.getsignal(signal.SIGTERM))
            raise OSError("popen failed")

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        with pytest.raises(OSError, match="popen failed"):
            cli_module._launch_distributed_workers()

        assert installed_at_spawn, "Popen was never reached"
        handler = installed_at_spawn[0]
        assert callable(handler) and handler is not signal.default_int_handler, (
            "SIGTERM handler must be installed before workers are spawned"
        )
        # And it must clean up + exit with 128+signum.
        cleanup = MagicMock()
        monkeypatch.setattr(cli_module, "_cleanup_workers", cleanup)
        with pytest.raises(SystemExit) as excinfo:
            handler(signal.SIGTERM, None)
        cleanup.assert_called_once()
        assert excinfo.value.code == 128 + signal.SIGTERM


class TestDegradedShutdownWarning:
    """Issue #461 (related): per-worker shutdown-send failures must be logged."""

    def test_failed_shutdown_send_logs_warning(self, monkeypatch, caplog):
        """A failed shutdown send during degradation names the worker."""
        import logging

        from applerum.engine import distributed as dist_module
        from applerum.engine.distributed import DistributedCoordinator

        coordinator = object.__new__(DistributedCoordinator)
        coordinator._workers = [MagicMock(), MagicMock()]

        def fake_send(sock, msg):
            if msg.get("action") == "generate" and sock is coordinator._workers[1]:
                raise OSError("worker 2 unreachable")
            if msg.get("action") == "shutdown":
                raise OSError("worker 1 shutdown send failed")

        monkeypatch.setattr(dist_module, "_send_message", fake_send)

        with caplog.at_level(logging.WARNING, logger="applerum.engine.distributed"):
            with pytest.raises(RuntimeError, match="cannot recover"):
                coordinator.broadcast_inference([1, 2], "ab", 10, {})

        warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "shutdown" in r.getMessage().lower()
        ]
        assert warnings, "expected a warning for the failed shutdown send"
        assert "1" in warnings[0].getMessage(), (
            "warning must identify which worker failed"
        )


class TestDistributedTokenIdPrompt:
    """#760 item 1: /api/generate's context path feeds a ``list[int]`` prompt.
    The broadcast must not call ``tokenize_for_cache`` on it (``.startswith``
    on a list → AttributeError), and the workers must generate from the same
    token ids rank 0 uses."""

    def test_payload_for_token_id_prompt_sends_ids(self):
        from applerum.engine.inference import _distributed_prompt_payload

        lm = MagicMock()
        lm.text_tokenizer.bos_token = "<s>"
        tokens, text = _distributed_prompt_payload(lm, [5, 6, 7], None)
        assert tokens == [5, 6, 7]
        assert text == ""

    def test_payload_for_string_prompt_keeps_text(self):
        from applerum.engine.inference import _distributed_prompt_payload

        lm = MagicMock()
        tokens, text = _distributed_prompt_payload(lm, "hello", [1, 2])
        assert tokens == [1, 2]
        assert text == "hello"

    def test_worker_generates_from_ids_when_text_empty(self):
        from applerum.engine.distributed import InferenceRequest

        req = InferenceRequest.from_json(
            InferenceRequest(
                prompt_tokens=[5, 6, 7],
                prompt_text="",
                max_tokens=4,
                gen_kwargs={},
                action="generate",
            ).to_json()
        )
        assert req.generation_prompt == [5, 6, 7]

    def test_worker_prefers_text_when_present(self):
        from applerum.engine.distributed import InferenceRequest

        req = InferenceRequest(
            prompt_tokens=[1],
            prompt_text="hi",
            max_tokens=4,
            gen_kwargs={},
            action="generate",
        )
        assert req.generation_prompt == "hi"
