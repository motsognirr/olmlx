"""Opt-in dump of chat requests for debugging model output.

Enabled by ``APPLERUM_DEBUG_DUMP_DIR``: each ``generate_chat`` call writes one
JSON file with the prompt as the model saw it (after the chat template) and
the model's raw output, before tool-call/thinking parsing. That is the
evidence needed to tell a model mistake from a parser or template bug.
Writing is best-effort and never fails a request.
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import time
from pathlib import Path, PurePath
from typing import Any

logger = logging.getLogger(__name__)
_SEQ = itertools.count()  # next() is atomic under the GIL


def enabled_dir(value: Any) -> Path | None:
    """The dump directory if *value* is a real path setting, else None.

    Type check, not truthiness: a MagicMock ``settings`` in tests must not
    turn dumping on. ``os.PathLike`` is too wide for that, because a
    MagicMock implements ``__fspath__``.
    """
    if isinstance(value, (str, PurePath)) and str(value):
        return Path(value)
    return None


def prompt_text(prompt: Any, tokenizer: Any) -> tuple[str, int | None]:
    """Readable prompt text and, for token-id prompts, the token count."""
    if isinstance(prompt, str):
        return prompt, None
    if isinstance(prompt, (list, tuple)) and all(isinstance(t, int) for t in prompt):
        try:
            return tokenizer.decode(list(prompt)), len(prompt)
        except Exception:  # noqa: BLE001 - diagnostics only
            return " ".join(map(str, prompt)), len(prompt)
    return str(prompt), None


def _safe(s: str) -> str:
    """Filename-safe: only [A-Za-z0-9._-], and no leading dots."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).lstrip(".") or "_"


def error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def write_dump(dir_: Any, record: dict) -> Path | None:
    """Write *record* as JSON into *dir_*; return the path, or None on failure."""
    try:
        d = Path(dir_)
        d.mkdir(parents=True, exist_ok=True)
        # Both parts go through the same filter so neither can add path
        # separators and land the file outside dir_.
        rid = _safe(str(record.get("request_id") or "norequest"))[:8]
        model = _safe(str(record.get("model", "")))[:60]
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        # The sequence number keeps names unique when internal callers (panel
        # members, the agent's judge) share one request id and microsecond.
        seq = next(_SEQ)
        path = d / f"{stamp}-{int(now % 1 * 1e6):06d}-{seq:05d}-{rid}-{model}.json"
        # Explicit UTF-8 bytes: independent of the process locale (LANG=C
        # would otherwise fail on non-ASCII prompts and lose the dump).
        body = json.dumps(record, ensure_ascii=False, indent=1, default=str)
        path.write_bytes(body.encode("utf-8"))
        return path
    except Exception as exc:  # noqa: BLE001 - a debug aid must never fail a request
        logger.warning("debug dump to %s failed: %s", dir_, exc)
        return None


def set_output(record: dict, text: Any, raw_text: Any) -> None:
    """Record the raw output: unfiltered ``raw_text`` when the engine has one
    (gpt-oss channels / tool calls), else the generated text. The visible
    (filtered) text is kept alongside when it differs."""
    record["output"] = raw_text if isinstance(raw_text, str) and raw_text else text
    if record["output"] != text:
        record["visible_text"] = text


def stats_summary(stats: Any) -> dict:
    """Token counts from a TimingStats-like object (missing fields skipped)."""
    out = {}
    for key in ("prompt_eval_count", "eval_count"):
        val = getattr(stats, key, None)
        if isinstance(val, int):
            out[key] = val
    return out
