"""Tests for applerum.bench.runner."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


from applerum.bench.prompts import PROMPTS
from applerum.bench.results import PromptResult
from applerum.bench.runner import (
    _run_prompts_over_http,
    _run_server_scenario,
    _run_worker,
    _wait_for_server,
    run_bench,
)
from applerum.bench.scenarios import Scenario


def _fake_popen_factory(
    *,
    results=None,
    returncode=0,
    stderr="",
    timeout=False,
    timeout_stderr=None,
    captured=None,
):
    """Build a fake ``subprocess.Popen`` replacement for ``_run_worker`` tests.

    Records the cmd/kwargs into ``captured`` (a dict) and returns a MagicMock
    proc whose ``communicate`` either returns ``("", stderr)`` or raises
    ``TimeoutExpired``. Writes ``results`` to the --results-json path on call.
    """
    import pathlib
    import subprocess

    def factory(cmd, **kwargs):
        if captured is not None:
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
        if results is not None:
            results_idx = cmd.index("--results-json") + 1
            pathlib.Path(cmd[results_idx]).write_text(json.dumps(results))
        proc = MagicMock()
        proc.pid = 4242
        proc.returncode = returncode
        if timeout:
            exc = subprocess.TimeoutExpired(cmd="worker", timeout=600)
            exc.stderr = timeout_stderr
            proc.communicate.side_effect = exc
        else:
            proc.communicate.return_value = ("", stderr)
        if captured is not None:
            captured["proc"] = proc
        return proc

    return factory


class TestRunWorker:
    def test_worker_success(self):
        """Mock Popen to return pre-built results."""
        fake_results = [
            {
                "prompt_name": "factual",
                "category": "factual",
                "output_text": "Paris.",
                "status_code": 200,
                "eval_count": 5,
                "eval_duration_ns": 500_000_000,
                "prompt_eval_count": 10,
                "prompt_eval_duration_ns": 200_000_000,
                "total_duration_ns": 700_000_000,
            }
        ]

        scenario = Scenario(name="test", description="Test scenario")
        prompts_data = [PROMPTS[0].to_dict()]

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(results=fake_results),
            ),
            patch("applerum.bench.runner.os.killpg"),
        ):
            results = _run_worker(
                "test-model",
                Path("/tmp/model"),
                scenario,
                prompts_data,
                None,
                worker_timeout=600.0,
            )

        assert len(results) == 1
        assert results[0].prompt_name == "factual"
        assert results[0].output_text == "Paris."
        assert results[0].tokens_per_second == 10.0

    def test_worker_runs_in_new_session(self):
        """Worker is launched in its own process group (start_new_session)."""
        scenario = Scenario(name="test", description="Test")
        captured: dict = {}

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(results=[], captured=captured),
            ),
            patch("applerum.bench.runner.os.killpg"),
        ):
            _run_worker(
                "model", Path("/tmp/model"), scenario, [], None, worker_timeout=600.0
            )

        assert captured["kwargs"].get("start_new_session") is True

    def test_worker_failure_returns_error(self):
        """Worker exit code != 0 produces error result."""
        scenario = Scenario(name="test", description="Test")

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(
                    returncode=1, stderr="ImportError: no module"
                ),
            ),
            patch("applerum.bench.runner.os.killpg"),
        ):
            results = _run_worker(
                "model", Path("/tmp/model"), scenario, [], None, worker_timeout=600.0
            )

        assert len(results) == 1
        assert results[0].prompt_name == "__worker_error__"
        assert "exit" in results[0].error.lower() or "code 1" in results[0].error

    def test_worker_timeout_returns_error(self):
        """Worker timeout produces error result."""
        scenario = Scenario(name="test", description="Test")

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(timeout=True),
            ),
            patch("applerum.bench.runner.os.killpg"),
        ):
            results = _run_worker(
                "model", Path("/tmp/model"), scenario, [], None, worker_timeout=600.0
            )

        assert len(results) == 1
        assert "timed out" in results[0].error.lower()

    def test_worker_timeout_surfaces_partial_stderr(self):
        """A timed-out worker surfaces the stderr tail communicate() captured."""
        scenario = Scenario(name="test", description="Test")

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(
                    timeout=True, timeout_stderr="boom: model load wedged"
                ),
            ),
            patch("applerum.bench.runner.os.killpg"),
        ):
            results = _run_worker(
                "model", Path("/tmp/model"), scenario, [], None, worker_timeout=600.0
            )

        assert len(results) == 1
        assert "timed out" in results[0].error.lower()
        assert "model load wedged" in results[0].error

    def test_worker_timeout_kills_process_group(self):
        """On timeout, the worker's whole process group is SIGKILLed.

        Regression guard: a timed-out worker must not leave its uvicorn server
        orphaned (which would keep the model resident in RAM). _run_worker runs
        the worker in its own session and kills the group on timeout.
        """
        scenario = Scenario(name="test", description="Test")
        captured: dict = {}
        killpg_calls = []

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(timeout=True, captured=captured),
            ),
            patch(
                "applerum.bench.runner.os.killpg",
                side_effect=lambda pgid, sig: killpg_calls.append((pgid, sig)),
            ),
        ):
            _run_worker(
                "model", Path("/tmp/model"), scenario, [], None, worker_timeout=600.0
            )

        # The group led by the worker pid is killed.
        assert killpg_calls, "expected the worker process group to be killed"
        assert killpg_calls[0][0] == captured["proc"].pid

    def test_worker_clean_exit_still_reaps_group(self):
        """Even on a clean exit the process group is reaped (crash backstop)."""
        scenario = Scenario(name="test", description="Test")
        killpg_calls = []

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(results=[]),
            ),
            patch(
                "applerum.bench.runner.os.killpg",
                side_effect=lambda pgid, sig: killpg_calls.append((pgid, sig)),
            ),
        ):
            _run_worker(
                "model", Path("/tmp/model"), scenario, [], None, worker_timeout=600.0
            )

        assert killpg_calls, "process group should be reaped on every path"

    def test_worker_passes_env_overrides(self):
        """Verify env overrides are passed to subprocess."""
        scenario = Scenario(
            name="tq4",
            description="TurboQuant",
            env_overrides={"APPLERUM_KV_CACHE_QUANT": "turboquant:4"},
        )
        captured: dict = {}

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(results=[], captured=captured),
            ),
            patch("applerum.bench.runner.os.killpg"),
        ):
            _run_worker(
                "model", Path("/tmp/model"), scenario, [], None, worker_timeout=600.0
            )

        assert (
            captured["kwargs"]["env"].get("APPLERUM_KV_CACHE_QUANT") == "turboquant:4"
        )

    def test_worker_passes_max_tokens(self):
        """Verify --max-tokens is passed when provided."""
        scenario = Scenario(name="test", description="Test")
        captured: dict = {}

        with (
            patch(
                "applerum.bench.runner.subprocess.Popen",
                side_effect=_fake_popen_factory(results=[], captured=captured),
            ),
            patch("applerum.bench.runner.os.killpg"),
        ):
            _run_worker(
                "model",
                Path("/tmp/model"),
                scenario,
                [],
                max_tokens=64,
                worker_timeout=600.0,
            )

        assert "--max-tokens" in captured["cmd"]
        assert "64" in captured["cmd"]


class TestRunBench:
    def test_skipped_scenarios_recorded(self, tmp_path, monkeypatch):
        """Scenarios that fail skip check are recorded as skipped."""
        monkeypatch.setattr(
            "applerum.bench.runner._resolve_model_path",
            lambda m: tmp_path / "model",
        )

        always_skip = Scenario(
            name="test-skip",
            description="Always skips",
            should_skip=lambda p: "test reason",
        )

        with patch("applerum.bench.runner.get_scenarios", return_value=[always_skip]):
            result = run_bench("model", bench_dir=tmp_path / "bench")

        assert len(result.scenarios) == 1
        assert result.scenarios[0].skipped is True
        assert result.scenarios[0].skip_reason == "test reason"

    def test_results_saved_to_disk(self, tmp_path, monkeypatch):
        """Results are persisted as JSON."""
        monkeypatch.setattr(
            "applerum.bench.runner._resolve_model_path",
            lambda m: tmp_path / "model",
        )

        always_skip = Scenario(
            name="baseline",
            description="Baseline",
            should_skip=lambda p: "skipped for test",
        )

        bench_dir = tmp_path / "bench"
        with patch("applerum.bench.runner.get_scenarios", return_value=[always_skip]):
            result = run_bench("model", bench_dir=bench_dir)

        run_dir = bench_dir / result.timestamp
        assert (run_dir / "results.json").exists()

    def test_post_run_leaderboard_printed(self, tmp_path, monkeypatch, capsys):
        """A successful run prints the Leaderboard block to stderr."""
        monkeypatch.setattr(
            "applerum.bench.runner._resolve_model_path",
            lambda m: tmp_path / "model",
        )

        fake_entry = MagicMock()
        monkeypatch.setattr(
            "applerum.bench.runner.build_leaderboard",
            lambda _bench_dir: [fake_entry],
        )
        monkeypatch.setattr(
            "applerum.bench.runner.format_leaderboard",
            lambda _entries, limit: "<leaderboard body>",
        )

        always_skip = Scenario(
            name="baseline",
            description="Baseline",
            should_skip=lambda p: "skipped for test",
        )
        with patch("applerum.bench.runner.get_scenarios", return_value=[always_skip]):
            run_bench("model", bench_dir=tmp_path / "bench")

        err = capsys.readouterr().err
        assert "Leaderboard (top 5):" in err
        assert "<leaderboard body>" in err

    def test_post_run_leaderboard_failure_is_swallowed(
        self, tmp_path, monkeypatch, caplog
    ):
        """A broken build_leaderboard must not break a saved run."""
        import logging

        monkeypatch.setattr(
            "applerum.bench.runner._resolve_model_path",
            lambda m: tmp_path / "model",
        )

        def _boom(_bench_dir):
            raise RuntimeError("synthetic")

        monkeypatch.setattr("applerum.bench.runner.build_leaderboard", _boom)

        always_skip = Scenario(
            name="baseline",
            description="Baseline",
            should_skip=lambda p: "skipped for test",
        )
        with (
            patch("applerum.bench.runner.get_scenarios", return_value=[always_skip]),
            caplog.at_level(logging.WARNING, logger="applerum.bench.runner"),
        ):
            result = run_bench("model", bench_dir=tmp_path / "bench")

        assert result is not None
        assert any("Could not build leaderboard" in r.message for r in caplog.records)

    def _run_skipped(self, tmp_path, monkeypatch, caplog, *, server_mode=False):
        import logging

        monkeypatch.setattr(
            "applerum.bench.runner._resolve_model_path",
            lambda m: tmp_path / "model",
        )
        always_skip = Scenario(
            name="baseline",
            description="Baseline",
            should_skip=lambda p: "skipped for test",
            server_mode=server_mode,
        )
        with (
            patch("applerum.bench.runner.get_scenarios", return_value=[always_skip]),
            caplog.at_level(logging.INFO, logger="applerum.bench.runner"),
        ):
            run_bench("model", bench_dir=tmp_path / "bench")
        return [r.getMessage() for r in caplog.records]

    def test_request_timeout_is_logged(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv("APPLERUM_BENCH_REQUEST_TIMEOUT", "1200")
        monkeypatch.delenv("APPLERUM_BENCH_WORKER_TIMEOUT", raising=False)
        messages = self._run_skipped(tmp_path, monkeypatch, caplog)
        assert "Bench request timeout: 1200s" in messages
        assert not any("APPLERUM_BENCH_WORKER_TIMEOUT" in m for m in messages)

    def test_warns_when_request_timeout_reaches_worker_timeout(
        self, tmp_path, monkeypatch, caplog
    ):
        # The worker is killed after APPLERUM_BENCH_WORKER_TIMEOUT for the whole
        # scenario, losing every prompt's result, so a request limit at or
        # past it can never take effect.
        monkeypatch.setenv("APPLERUM_BENCH_REQUEST_TIMEOUT", "3600")
        monkeypatch.setenv("APPLERUM_BENCH_WORKER_TIMEOUT", "1800")
        messages = self._run_skipped(tmp_path, monkeypatch, caplog)
        assert any(
            "APPLERUM_BENCH_REQUEST_TIMEOUT" in m
            and "APPLERUM_BENCH_WORKER_TIMEOUT" in m
            for m in messages
        )

    def test_no_worker_timeout_warning_for_server_mode_only_runs(
        self, tmp_path, monkeypatch, caplog
    ):
        # Server-mode scenarios run prompts in the parent, not under the
        # worker kill, so the worker timeout can't cut them short.
        monkeypatch.setenv("APPLERUM_BENCH_REQUEST_TIMEOUT", "3600")
        monkeypatch.setenv("APPLERUM_BENCH_WORKER_TIMEOUT", "1800")
        messages = self._run_skipped(tmp_path, monkeypatch, caplog, server_mode=True)
        assert "Bench request timeout: 3600s" in messages
        assert not any("APPLERUM_BENCH_WORKER_TIMEOUT" in m for m in messages)

    def test_server_mode_dispatched(self, tmp_path, monkeypatch):
        """Server-mode scenarios call _run_server_scenario, not _run_worker."""
        monkeypatch.setattr(
            "applerum.bench.runner._resolve_model_path",
            lambda m: tmp_path / "model",
        )

        server_scenario = Scenario(
            name="distributed",
            description="Distributed",
            env_overrides={"APPLERUM_DISTRIBUTED": "true"},
            server_mode=True,
        )

        with (
            patch(
                "applerum.bench.runner.get_scenarios", return_value=[server_scenario]
            ),
            patch(
                "applerum.bench.runner._run_server_scenario",
                return_value=[
                    PromptResult(
                        prompt_name="factual",
                        category="factual",
                        output_text="Paris",
                        status_code=200,
                        eval_count=5,
                        eval_duration_ns=500_000_000,
                    )
                ],
            ) as mock_server,
            patch("applerum.bench.runner._run_worker") as mock_worker,
        ):
            result = run_bench("model", bench_dir=tmp_path / "bench")

        mock_server.assert_called_once()
        mock_worker.assert_not_called()
        assert len(result.scenarios) == 1
        assert result.scenarios[0].prompt_results[0].output_text == "Paris"


class TestWaitForServer:
    def test_returns_true_when_server_responds(self):
        proc = MagicMock()
        proc.poll.return_value = None  # process is alive

        with patch("applerum.bench.runner.urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.__enter__ = lambda s: s
            mock_resp.__exit__ = MagicMock(return_value=False)
            mock_urlopen.return_value = mock_resp
            assert _wait_for_server(11434, proc, timeout=5) is True

    def test_returns_false_when_process_dies(self):
        proc = MagicMock()
        proc.poll.return_value = 1  # process exited

        assert _wait_for_server(11434, proc, timeout=1) is False


class TestRunServerScenario:
    def test_server_startup_failure(self):
        """If server process exits immediately, returns error."""
        scenario = Scenario(
            name="distributed",
            description="Distributed",
            env_overrides={"APPLERUM_DISTRIBUTED": "true"},
            server_mode=True,
        )

        fake_proc = MagicMock()
        fake_proc.poll.return_value = 1  # already dead
        fake_proc.communicate.return_value = (b"", b"startup error")

        with patch("applerum.bench.runner.subprocess.Popen", return_value=fake_proc):
            results = _run_server_scenario(
                "model", Path("/tmp/model"), scenario, [], None
            )

        assert len(results) == 1
        assert results[0].prompt_name == "__server_error__"
        assert "start" in results[0].error.lower()

    def test_server_success_runs_prompts(self):
        """If server starts, prompts are run over HTTP and server is terminated."""
        scenario = Scenario(
            name="distributed",
            description="Distributed",
            env_overrides={"APPLERUM_DISTRIBUTED": "true"},
            server_mode=True,
        )

        fake_proc = MagicMock()
        fake_proc.poll.return_value = None  # alive

        expected_results = [
            PromptResult(
                prompt_name="factual",
                category="factual",
                output_text="Paris",
                status_code=200,
            )
        ]

        with (
            patch("applerum.bench.runner.subprocess.Popen", return_value=fake_proc),
            patch("applerum.bench.runner._wait_for_server", return_value=True),
            patch(
                "applerum.bench.runner._run_prompts_over_http",
                return_value=expected_results,
            ),
        ):
            results = _run_server_scenario(
                "model",
                Path("/tmp/model"),
                scenario,
                [{"name": "factual", "category": "factual", "messages": []}],
                None,
            )

        assert results == expected_results
        fake_proc.terminate.assert_called_once()

    def test_server_env_overrides_passed_to_popen(self):
        """Verify env overrides are passed when launching the server."""
        scenario = Scenario(
            name="distributed",
            description="Distributed",
            env_overrides={
                "APPLERUM_DISTRIBUTED": "true",
                "APPLERUM_KV_CACHE_QUANT": "turboquant:4",
            },
            server_mode=True,
        )

        captured_env = {}
        fake_proc = MagicMock()
        fake_proc.poll.return_value = 1
        fake_proc.communicate.return_value = (b"", b"fail")

        def capture_popen(cmd, env, **kwargs):
            captured_env.update(env)
            return fake_proc

        with patch("applerum.bench.runner.subprocess.Popen", side_effect=capture_popen):
            _run_server_scenario("model", Path("/tmp/model"), scenario, [], None)

        assert captured_env.get("APPLERUM_DISTRIBUTED") == "true"
        assert captured_env.get("APPLERUM_KV_CACHE_QUANT") == "turboquant:4"


class TestRunPromptsOverHttp:
    def test_success(self):
        """HTTP 200 response is parsed into PromptResult."""
        response_body = json.dumps(
            {
                "message": {"content": "Paris"},
                "eval_count": 5,
                "eval_duration": 500_000_000,
                "prompt_eval_count": 10,
                "prompt_eval_duration": 100_000_000,
                "total_duration": 600_000_000,
            }
        ).encode()

        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = response_body
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)

        prompt = {
            "name": "factual",
            "category": "factual",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
        }

        with patch(
            "applerum.bench.runner.urllib.request.urlopen", return_value=mock_resp
        ):
            results = _run_prompts_over_http("model", [prompt], None, 11434)

        assert len(results) == 1
        assert results[0].output_text == "Paris"
        assert results[0].status_code == 200
        assert results[0].eval_count == 5

    def test_http_error(self):
        """HTTP error responses are captured."""
        import urllib.error

        prompt = {
            "name": "factual",
            "category": "factual",
            "messages": [],
            "max_tokens": 64,
        }

        with patch(
            "applerum.bench.runner.urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(
                url="http://test",
                code=503,
                msg="Busy",
                hdrs=None,
                fp=MagicMock(read=lambda: b"overloaded"),
            ),
        ):
            results = _run_prompts_over_http("model", [prompt], None, 11434)

        assert len(results) == 1
        assert results[0].status_code == 503

    def test_connection_error(self):
        """Network errors are captured."""
        prompt = {
            "name": "factual",
            "category": "factual",
            "messages": [],
            "max_tokens": 64,
        }

        with patch(
            "applerum.bench.runner.urllib.request.urlopen",
            side_effect=ConnectionRefusedError("Connection refused"),
        ):
            results = _run_prompts_over_http("model", [prompt], None, 11434)

        assert len(results) == 1
        assert results[0].status_code == 0
        assert "refused" in results[0].error.lower()

    def test_uses_the_configured_request_timeout(self, monkeypatch):
        # Server-mode (distributed) scenarios send prompts here, not through
        # the worker, so they must honor APPLERUM_BENCH_REQUEST_TIMEOUT too.
        monkeypatch.setenv("APPLERUM_BENCH_REQUEST_TIMEOUT", "1234")
        seen = []

        def fake_urlopen(req, timeout=None):
            seen.append(timeout)
            raise ConnectionRefusedError("refused")

        prompt = {"name": "p", "category": "c", "messages": [], "max_tokens": 8}
        with patch(
            "applerum.bench.runner.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            _run_prompts_over_http("model", [prompt, prompt], None, 11434)
        assert seen == [1234.0, 1234.0]

    def test_timeout_error_names_the_limit_and_the_knob(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_BENCH_REQUEST_TIMEOUT", raising=False)
        prompt = {"name": "p", "category": "c", "messages": [], "max_tokens": 8}
        with patch(
            "applerum.bench.runner.urllib.request.urlopen",
            side_effect=TimeoutError("timed out"),
        ):
            results = _run_prompts_over_http("model", [prompt], None, 11434)
        assert "300" in results[0].error
        assert "APPLERUM_BENCH_REQUEST_TIMEOUT" in results[0].error
        # No worker subprocess here, so the worker timeout can't help.
        assert "APPLERUM_BENCH_WORKER_TIMEOUT" not in results[0].error

    @pytest.mark.parametrize(("raw", "expected"), [("true", True), ("off", False)])
    def test_think_toggle_reaches_the_request(self, monkeypatch, raw, expected):
        # APPLERUM_BENCH_THINK is recorded in the run's bench_env, so the
        # server-mode path must apply it like the worker does.
        monkeypatch.setenv("APPLERUM_BENCH_THINK", raw)
        bodies = []

        def fake_urlopen(req, timeout=None):
            bodies.append(json.loads(req.data))
            raise ConnectionRefusedError("refused")

        prompt = {"name": "p", "category": "c", "messages": [], "max_tokens": 8}
        with patch(
            "applerum.bench.runner.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            _run_prompts_over_http("model", [prompt], None, 11434)
        assert bodies[0]["think"] is expected

    def test_think_unset_omits_the_field(self, monkeypatch):
        monkeypatch.delenv("APPLERUM_BENCH_THINK", raising=False)
        bodies = []

        def fake_urlopen(req, timeout=None):
            bodies.append(json.loads(req.data))
            raise ConnectionRefusedError("refused")

        prompt = {"name": "p", "category": "c", "messages": [], "max_tokens": 8}
        with patch(
            "applerum.bench.runner.urllib.request.urlopen", side_effect=fake_urlopen
        ):
            _run_prompts_over_http("model", [prompt], None, 11434)
        assert "think" not in bodies[0]
