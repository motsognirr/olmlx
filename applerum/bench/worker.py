"""Subprocess worker — runs prompts against a single scenario configuration.

Invoked as: python -m applerum.bench.worker --model MODEL --prompts-json PATH --results-json PATH
Environment variables control the scenario's feature flags (set by runner before spawn).

Starts a real applerum server (uvicorn) inside the subprocess and sends prompts
over HTTP with urllib. This tests the full stack (lifespan, middleware, routers)
without requiring httpx (a dev-only dependency).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SERVER_PORT = 11435  # Use a non-default port to avoid conflicts
_SERVER_STARTUP_TIMEOUT = 120
_SERVER_POLL_INTERVAL = 1
REQUEST_TIMEOUT_ENV = "APPLERUM_BENCH_REQUEST_TIMEOUT"
_DEFAULT_REQUEST_TIMEOUT = 300.0


def positive_seconds_from_env(
    env: Mapping[str, str], name: str, default: float, log: logging.Logger
) -> float:
    """Read a timeout in seconds from ``env[name]``, else ``default``.

    Rejects ``inf`` / ``nan`` (a timeout of either never fires) and zero or
    negative values, and warns on anything it ignores, so a typo'd override
    is diagnosable instead of silently becoming the default. ``log`` is the
    caller's logger, so the warning names the module that reads the knob.
    """
    raw = env.get(name, "")
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        log.warning("Ignoring %s=%r: not a number; using %.0fs", name, raw, default)
        return default
    # math.isfinite covers inf, -inf, and nan in one call.
    if not math.isfinite(value) or value <= 0:
        log.warning(
            "Ignoring %s=%r: must be a positive finite number; using %.0fs",
            name,
            raw,
            default,
        )
        return default
    return value


def resolve_request_timeout(env: Mapping[str, str]) -> float:
    """Per-request HTTP timeout, in seconds, from ``APPLERUM_BENCH_REQUEST_TIMEOUT``.

    Defaults to 300 s, plenty for the short probes on any model that fits in
    memory. A long prompt on a flash-MoE giant needs more: ``agentic-69k``
    prefills ~69k tokens at ~78 tok/s on Edge0-145B (about 15 min), so it
    always failed at 300 s. The whole scenario still runs under
    ``APPLERUM_BENCH_WORKER_TIMEOUT``, so raise that too.
    """
    return positive_seconds_from_env(
        env, REQUEST_TIMEOUT_ENV, _DEFAULT_REQUEST_TIMEOUT, logger
    )


def is_request_timeout(exc: BaseException) -> bool:
    """Whether a urlopen failure is its timeout firing. A slow response
    raises ``TimeoutError`` directly; a slow connect wraps it in
    ``URLError``."""
    if isinstance(exc, TimeoutError):
        return True
    return isinstance(exc, urllib.error.URLError) and isinstance(
        exc.reason, TimeoutError
    )


def request_timeout_error(
    timeout: float, *, mention_worker_timeout: bool = True
) -> str:
    """The error recorded for a prompt whose request hit ``timeout``: names
    the limit and the knob that raises it, not just "timed out". Only the
    worker path runs under ``APPLERUM_BENCH_WORKER_TIMEOUT``; the server-mode
    path passes ``mention_worker_timeout=False``."""
    also = " (and APPLERUM_BENCH_WORKER_TIMEOUT)" if mention_worker_timeout else ""
    return f"timed out after {timeout:g}s; raise {REQUEST_TIMEOUT_ENV}{also} for long prompts"


def _wait_for_server(port: int, proc: subprocess.Popen, timeout: float) -> bool:
    """Poll until the server responds to GET / or the process dies."""
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(_SERVER_POLL_INTERVAL)
    return False


THINK_TRUE = {"true", "1", "on", "yes"}
THINK_FALSE = {"false", "0", "off", "no"}
_ALL_THINK_VALUES = THINK_TRUE | THINK_FALSE


def is_recognized_think_value(raw: str) -> bool:
    """Whether ``raw`` parses as a valid ``APPLERUM_BENCH_THINK`` value.

    Shared with ``runner._capture_bench_env`` so ``bench_env`` only records
    values the worker will actually honour — otherwise a typo'd
    ``APPLERUM_BENCH_THINK=tru`` would land in the saved A/B JSON as if think
    were toggled, even though the worker fell back to the engine default.
    """
    return raw.strip().lower() in _ALL_THINK_VALUES


def _resolve_bench_think(env: Mapping[str, str]) -> bool | None:
    """Resolve the bench thinking toggle from ``APPLERUM_BENCH_THINK``.

    Returns ``True``/``False`` to force the Ollama ``think`` field on/off,
    or ``None`` to omit it (engine default: think-unless-tools). Lets a bench
    operator A/B the same model with and without thinking without touching the
    prompt set.

    An unset or empty value resolves to ``None`` quietly (engine default). A
    *non-empty* unrecognized value (e.g. ``"tru"``, ``"enabled"``) also
    resolves to ``None`` but warns — otherwise an A/B with a typo on one
    arm silently runs engine-default on both arms with no signal anything
    went wrong.
    """
    raw_str = env.get("APPLERUM_BENCH_THINK", "")
    raw = raw_str.strip().lower()
    if not raw:
        return None
    if raw in THINK_TRUE:
        return True
    if raw in THINK_FALSE:
        return False
    logger.warning(
        "Ignoring APPLERUM_BENCH_THINK=%r: expected one of %s; falling back to "
        "engine default",
        raw_str,
        sorted(THINK_TRUE | THINK_FALSE),
    )
    return None


def _run_prompts(
    port: int, model: str, prompts: list[dict], max_tokens_override: int | None
) -> list[dict]:
    """Send prompts to a running server over HTTP."""
    url = f"http://127.0.0.1:{port}/api/chat"
    think = _resolve_bench_think(os.environ)
    timeout = resolve_request_timeout(os.environ)
    results = []
    for prompt in prompts:
        tok_limit = max_tokens_override or prompt.get("max_tokens", 256)
        body: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": prompt["messages"],
            "options": {
                "seed": 42,
                "temperature": 0.0,
                "num_predict": tok_limit,
            },
        }
        if think is not None:
            body["think"] = think
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
                results.append(
                    {
                        "prompt_name": prompt["name"],
                        "category": prompt["category"],
                        "output_text": data.get("message", {}).get("content", ""),
                        "status_code": resp.status,
                        "error": None,
                        "eval_count": data.get("eval_count", 0),
                        "eval_duration_ns": data.get("eval_duration", 0),
                        "prompt_eval_count": data.get("prompt_eval_count", 0),
                        "prompt_eval_duration_ns": data.get("prompt_eval_duration", 0),
                        "total_duration_ns": data.get("total_duration", 0),
                    }
                )
        except urllib.error.HTTPError as e:
            try:
                error_body = e.read().decode(errors="replace")[:500]
            except Exception:
                error_body = f"HTTP {e.code}"
            results.append(
                {
                    "prompt_name": prompt["name"],
                    "category": prompt["category"],
                    "output_text": "",
                    "status_code": e.code,
                    "error": error_body,
                    "eval_count": 0,
                    "eval_duration_ns": 0,
                    "prompt_eval_count": 0,
                    "prompt_eval_duration_ns": 0,
                    "total_duration_ns": 0,
                }
            )
        except Exception as e:
            error = request_timeout_error(timeout) if is_request_timeout(e) else str(e)
            results.append(
                {
                    "prompt_name": prompt["name"],
                    "category": prompt["category"],
                    "output_text": "",
                    "status_code": 0,
                    "error": error,
                    "eval_count": 0,
                    "eval_duration_ns": 0,
                    "prompt_eval_count": 0,
                    "prompt_eval_duration_ns": 0,
                    "total_duration_ns": 0,
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description="Bench worker subprocess")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts-json", required=True, type=Path)
    parser.add_argument("--results-json", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--port", type=int, default=_SERVER_PORT)
    args = parser.parse_args()

    prompts = json.loads(args.prompts_json.read_text())

    # Start applerum serve inside this subprocess (inherits env vars set by runner)
    cmd = [sys.executable, "-m", "applerum", "serve"]
    env = {**os.environ, "APPLERUM_PORT": str(args.port)}
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=sys.stderr,
        env=env,
    )

    try:
        if not _wait_for_server(args.port, proc, _SERVER_STARTUP_TIMEOUT):
            rc = proc.returncode if proc.poll() is not None else "timeout"
            args.results_json.write_text(
                json.dumps(
                    [
                        {
                            "prompt_name": "__server_error__",
                            "category": "error",
                            "output_text": "",
                            "status_code": 0,
                            "error": f"Server failed to start (exit={rc})",
                            "eval_count": 0,
                            "eval_duration_ns": 0,
                            "prompt_eval_count": 0,
                            "prompt_eval_duration_ns": 0,
                            "total_duration_ns": 0,
                        }
                    ]
                )
            )
            return

        results = _run_prompts(args.port, args.model, prompts, args.max_tokens)
        args.results_json.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass


if __name__ == "__main__":
    main()
