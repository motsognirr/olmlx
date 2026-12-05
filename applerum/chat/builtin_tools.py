"""Built-in tools for the chat client — file system, shell, research, planning."""

import asyncio
import errno
import glob as glob_module
import http.client
import ipaddress
import logging
import math
import os
import signal
import socket
import ssl
import urllib.parse
import urllib.request
import urllib.error
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from applerum.chat.config import ChatConfig
from applerum.chat.errors import ToolError

logger = logging.getLogger(__name__)

# Maximum file size for read_file (10 MB)
_READ_FILE_MAX_BYTES = 10 * 1024 * 1024
# Maximum results for glob
_GLOB_MAX_RESULTS = 500
#: Candidates a workspace-confined glob examines before giving up (#758).
_GLOB_MAX_SCANNED = 50_000
# Maximum output for grep
_GREP_MAX_BYTES = 50_000
# Default bash timeout
_BASH_DEFAULT_TIMEOUT = 120
# Upper bound on a model-supplied bash timeout (#759): an unbounded value
# (``null``, ``1e9``, ``inf``) would let one tool call pin a turn forever.
_BASH_MAX_TIMEOUT = 3600
# Maximum output for bash
_BASH_MAX_BYTES = 100_000
# Maximum characters for web_fetch output
_WEB_FETCH_MAX_CHARS = 10_000


def _web_search_impl(query: str, max_results: int = 5) -> list[dict]:
    """Run a web search via ddgs. Raises ImportError if not installed."""
    from ddgs import DDGS  # type: ignore[import-not-found]

    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=max_results))


class _HTMLTextExtractor(HTMLParser):
    """Extract visible text from HTML, stripping tags."""

    def __init__(self):
        super().__init__()
        self._pieces: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self._skip = max(0, self._skip - 1)

    def handle_data(self, data):
        if not self._skip:
            self._pieces.append(data)

    def get_text(self) -> str:
        return " ".join(self._pieces)


def _strip_html(text: str) -> str:
    """Strip HTML tags and return visible text."""
    parser = _HTMLTextExtractor()
    parser.feed(text)
    return parser.get_text()


def _resolve_path(
    path: str, base_dir: Path | None = None, confine_root: Path | None = None
) -> Path:
    """Resolve and validate path to prevent path traversal attacks.

    Handles both relative and absolute paths. For relative paths, resolves
    relative to base_dir (defaults to cwd) and prevents traversal via '..'.

    ``confine_root`` (issue #611) tightens this to a hard sandbox: when set,
    **both** absolute and relative paths must resolve inside it — absolute
    paths no longer bypass the containment check. Relative paths resolve
    against ``confine_root``. Used by the headless agent so web-content-driven
    ``write_file``/``edit_file`` calls can't escape the workspace. When
    ``confine_root`` is None the legacy behavior is preserved (absolute paths
    pass through unchecked).

    Args:
        path: User-provided file path (absolute or relative)
        base_dir: Allowed base directory for relative paths (defaults to cwd)
        confine_root: Hard sandbox root; absolute and relative paths alike must
            resolve within it

    Returns:
        Resolved absolute Path

    Raises:
        ValueError: If the path escapes base_dir/confine_root
    """
    input_path = Path(path).expanduser()

    if confine_root is not None:
        root = confine_root.resolve()
        candidate = input_path if input_path.is_absolute() else root / path
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            raise ValueError(f"Path {path!r} is outside the allowed workspace {root}")
        return resolved

    if input_path.is_absolute():
        return input_path.resolve()

    if base_dir is None:
        base_dir = Path.cwd()
    base_dir = base_dir.resolve()

    resolved = (base_dir / path).resolve()

    try:
        resolved.relative_to(base_dir)
    except ValueError:
        raise ValueError(f"Path {path!r} is outside allowed directory {base_dir}")
    return resolved


def _open_confined(path: Path, root: Path, *, directory: bool = False) -> int:
    """Open an already-confined *path* without following any symlink.

    ``_resolve_path(confine_root=...)`` checks a symlink-free path, but a
    component could be swapped for a symlink before a plain ``open()`` (#758).
    Walking the path from *root* with ``dir_fd`` + ``O_NOFOLLOW`` makes any
    such swap fail the open instead of escaping the workspace. Same approach
    as the agent's ``_write_new`` on the write side.
    """
    real_root = root.resolve()
    parts = path.relative_to(real_root).parts
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(real_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            flags = (
                dir_flags if (directory or not last) else os.O_RDONLY | os.O_NOFOLLOW
            )
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
    except BaseException:
        os.close(fd)
        raise
    return fd


# -- Tool handler functions --


async def _handle_read_file(
    args: dict, confine_root: Path | None = None
) -> str | ToolError:
    path = args.get("path", "")
    try:
        safe_path = _resolve_path(path, confine_root=confine_root)
    except ValueError as exc:
        return ToolError(message=str(exc), tool_name="read_file", is_user_error=True)
    offset = args.get("offset", 1)
    limit = args.get("limit")
    start = max(offset - 1, 0)

    def _read() -> list[str]:
        if confine_root is not None:
            f_ctx = os.fdopen(_open_confined(safe_path, confine_root), errors="replace")
        else:
            f_ctx = open(safe_path, errors="replace")
        with f_ctx as f:
            # Check file size after opening to avoid TOCTOU
            f.seek(0, 2)
            size = f.tell()
            if size > _READ_FILE_MAX_BYTES:
                raise ValueError(
                    f"file is {size} bytes (limit is {_READ_FILE_MAX_BYTES}). "
                    "Use offset/limit for large files."
                )
            f.seek(0)
            # Skip lines before offset
            for _ in range(start):
                if not f.readline():
                    break
            if limit is not None:
                lines = []
                for _ in range(limit):
                    line = f.readline()
                    if not line:
                        break
                    lines.append(line)
                return lines
            return f.readlines()

    try:
        selected = await asyncio.to_thread(_read)
    except (OSError, ValueError) as exc:
        return ToolError(
            message=f"Error reading file: {exc}",
            tool_name="read_file",
            is_user_error=isinstance(exc, ValueError),
        )

    numbered = []
    for i, line in enumerate(selected, start=start + 1):
        numbered.append(f"{i}\t{line.rstrip()}")
    return "\n".join(numbered)


async def _handle_write_file(
    args: dict, confine_root: Path | None = None
) -> str | ToolError:
    path = args.get("path", "")
    content = args.get("content", "")

    try:
        safe_path = _resolve_path(path, confine_root=confine_root)
    except ValueError as exc:
        return ToolError(message=str(exc), tool_name="write_file", is_user_error=True)

    def _write():
        safe_path.parent.mkdir(parents=True, exist_ok=True)
        safe_path.write_text(content, encoding="utf-8")

    try:
        await asyncio.to_thread(_write)
    except OSError as exc:
        return ToolError(
            message=f"Error writing file: {exc}",
            tool_name="write_file",
            is_user_error=False,
        )

    return f"Wrote {len(content.encode())} bytes to {safe_path}"


async def _handle_edit_file(
    args: dict, confine_root: Path | None = None
) -> str | ToolError:
    path = args.get("path", "")
    old_text = args.get("old_text", "")
    new_text = args.get("new_text", "")

    try:
        safe_path = _resolve_path(path, confine_root=confine_root)
    except ValueError as exc:
        return ToolError(message=str(exc), tool_name="edit_file", is_user_error=True)

    def _edit() -> str | ToolError:
        try:
            content = safe_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolError(
                message=f"Error: {exc}",
                tool_name="edit_file",
                is_user_error=False,
            )
        count = content.count(old_text)
        if count == 0:
            return ToolError(
                message="Error: old_text not found in file.",
                tool_name="edit_file",
                is_user_error=True,
            )
        if count > 1:
            return ToolError(
                message=f"Error: old_text found {count} times (multiple matches). Provide more context to make it unique.",
                tool_name="edit_file",
                is_user_error=True,
            )
        try:
            new_content = content.replace(old_text, new_text, 1)
            safe_path.write_text(new_content, encoding="utf-8")
        except OSError as exc:
            return ToolError(
                message=f"Error: {exc}",
                tool_name="edit_file",
                is_user_error=False,
            )
        return "Applied edit successfully."

    return await asyncio.to_thread(_edit)


async def _handle_glob(args: dict, confine_root: Path | None = None) -> str | ToolError:
    pattern = args.get("pattern", "")
    path = args.get("path", ".")

    if confine_root is not None:
        # An absolute or ``..`` pattern ignores/escapes ``root_dir`` (#758).
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            return ToolError(
                message=f"Pattern {pattern!r} must be relative to the workspace "
                "and must not contain '..'",
                tool_name="glob",
                is_user_error=True,
            )
        try:
            root_dir = _resolve_path(path, confine_root=confine_root)
        except ValueError as exc:
            return ToolError(message=str(exc), tool_name="glob", is_user_error=True)
        real_root = confine_root.resolve()

        def _confined_glob() -> list[str]:
            # Drop matches reached through a symlink that leaves the workspace.
            # ``**`` follows symlinked dirs, so a link to / could walk the whole
            # disk: stop once the result cap is exceeded or after a bounded
            # number of candidates, whichever comes first.
            found: list[str] = []
            for n, m in enumerate(
                glob_module.iglob(pattern, root_dir=root_dir, recursive=True)
            ):
                if n >= _GLOB_MAX_SCANNED or len(found) > _GLOB_MAX_RESULTS:
                    break
                if (root_dir / m).resolve().is_relative_to(real_root):
                    found.append(m)
            return found

        found = await asyncio.to_thread(_confined_glob)
    else:
        # A model-issued ``**/*`` over a large tree (or ``/``) would block the
        # whole event loop — in server/agent mode that freezes every endpoint,
        # not just this chat. Offload like the other file handlers (#614).
        found = await asyncio.to_thread(
            glob_module.glob, pattern, root_dir=path, recursive=True
        )
    matches = sorted(found)
    if not matches:
        return "No matches found."

    if len(matches) > _GLOB_MAX_RESULTS:
        matches = matches[:_GLOB_MAX_RESULTS]
        return "\n".join(matches) + f"\n... truncated at {_GLOB_MAX_RESULTS} results"

    return "\n".join(matches)


async def _handle_grep(args: dict, confine_root: Path | None = None) -> str | ToolError:
    pattern = args.get("pattern", "")
    path = args.get("path", ".")
    if confine_root is not None:
        try:
            path = str(_resolve_path(path, confine_root=confine_root))
        except ValueError as exc:
            return ToolError(message=str(exc), tool_name="grep", is_user_error=True)

    # Max lines to return from search to bound output at the source
    max_count = "1000"

    async def _run_search(cmd: list[str]) -> tuple[str, str, int | None]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=30,
            )
        except (Exception, KeyboardInterrupt, asyncio.CancelledError):
            # Kill the child on error/timeout/cancel/Ctrl+C, then re-raise.
            # Narrower than BaseException so a stray SystemExit isn't
            # intercepted (#454).
            try:
                proc.kill()
            except (ProcessLookupError, OSError):
                pass
            raise
        return (
            stdout_bytes.decode(errors="replace"),
            stderr_bytes.decode(errors="replace"),
            proc.returncode,
        )

    # Try rg first, fall back to grep
    try:
        stdout, stderr, rc = await _run_search(
            ["rg", "-n", "--no-heading", "-m", max_count, "-e", pattern, "--", path]
        )
        if rc == 0:
            output = stdout
        elif rc == 1:
            return "No matches found."
        else:
            return ToolError(
                message=stderr.strip() or "rg returned exit code " + str(rc),
                tool_name="grep",
                is_user_error=False,
            )
    except FileNotFoundError:
        # rg not installed, fall back to grep
        try:
            stdout, stderr, rc = await _run_search(
                ["grep", "-rn", "-m", max_count, "-e", pattern, "--", path]
            )
            if rc == 0:
                output = stdout
            elif rc == 1:
                return "No matches found."
            else:
                return ToolError(
                    message=stderr.strip() or "grep returned exit code " + str(rc),
                    tool_name="grep",
                    is_user_error=False,
                )
        except FileNotFoundError:
            return ToolError(
                message="Error: search tools (rg, grep) not available.",
                tool_name="grep",
                is_user_error=False,
            )
        except asyncio.TimeoutError:
            return ToolError(
                message="Error: search timed out.",
                tool_name="grep",
                is_user_error=False,
            )
    except asyncio.TimeoutError:
        return ToolError(
            message="Error: search timed out.",
            tool_name="grep",
            is_user_error=False,
        )

    if len(output) > _GREP_MAX_BYTES:
        output = output[:_GREP_MAX_BYTES] + "\n... truncated"

    return output


def _dir_line(entry: "os.DirEntry[str] | Path") -> str:
    if entry.is_dir():
        return f"{entry.name}/"
    return f"{entry.name} ({entry.stat().st_size} bytes)"


async def _handle_read_directory(
    args: dict, confine_root: Path | None = None
) -> str | ToolError:
    path = args.get("path", ".")

    try:
        safe_path = _resolve_path(path, confine_root=confine_root)
    except ValueError as exc:
        return ToolError(
            message=str(exc), tool_name="read_directory", is_user_error=True
        )

    def _list_dir() -> list[str] | ToolError:
        if not safe_path.is_dir():
            return ToolError(
                message=f"Error: not a directory: {safe_path}",
                tool_name="read_directory",
                is_user_error=True,
            )
        if confine_root is not None:
            # List through a symlink-safe fd (#758), not the path.
            fd = _open_confined(safe_path, confine_root, directory=True)
            try:
                with os.scandir(fd) as it:
                    entries = sorted(it, key=lambda e: e.name)
                    return [_dir_line(e) for e in entries]
            finally:
                os.close(fd)
        return [_dir_line(e) for e in sorted(safe_path.iterdir())]

    try:
        entries = await asyncio.to_thread(_list_dir)
    except OSError as exc:
        return ToolError(
            message=f"Error listing directory: {exc}",
            tool_name="read_directory",
            is_user_error=False,
        )

    if isinstance(entries, ToolError):
        return entries

    return "\n".join(entries)


async def _handle_question(args: dict) -> str:
    import json

    payload = {
        "header": args.get("header", ""),
        "question": args.get("question", ""),
        "multiple": args.get("multiple", False),
        "options": args.get("options"),
    }
    return "__question__:" + json.dumps(payload)


def _is_valid_timeout(value: Any) -> bool:
    # ``isnan`` only on floats: a huge JSON integer can't convert to float
    # and would raise ``OverflowError``.
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and not (isinstance(value, float) and math.isnan(value))
        and value > 0
    )


def _resolve_bash_timeout(value: Any) -> float:
    """Return a finite, positive bash timeout (#759).

    Model-supplied JSON may carry ``null``, a string, a bool or a
    non-positive/NaN number — any of which would otherwise reach
    ``wait_for`` (``None`` there means wait forever). Those fall back to the
    default. Clamping a model-supplied value to ``_BASH_MAX_TIMEOUT`` happens
    in ``BuiltinToolManager.call_tool``, so an operator-configured
    ``tool_timeout`` is never capped.
    """
    if not _is_valid_timeout(value):
        return _BASH_DEFAULT_TIMEOUT
    return value


async def _handle_bash(args: dict) -> str | ToolError:
    command = args.get("command", "")
    timeout = _resolve_bash_timeout(args.get("timeout"))

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            # The shell binary itself is missing (minimal containers etc.) —
            # name the real problem instead of a generic spawn failure.
            message = f"Error running command: shell not found ({exc})"
        else:
            message = f"Error running command: {exc}"
        return ToolError(
            message=message,
            tool_name="bash",
            is_user_error=False,
        )

    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
        return ToolError(
            message=f"Command timed out after {timeout}s.",
            tool_name="bash",
            is_user_error=False,
        )
    except OSError as exc:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
        return ToolError(
            message=f"Error running command: {exc}",
            tool_name="bash",
            is_user_error=False,
        )
    except (Exception, KeyboardInterrupt, asyncio.CancelledError):
        # Kill the whole process group on error/cancel/Ctrl+C, then re-raise.
        # Narrower than BaseException so a stray SystemExit isn't
        # intercepted (#454).
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
        raise

    parts = []
    if stdout:
        text = stdout.decode(errors="replace")
        if len(text) > _BASH_MAX_BYTES:
            text = text[:_BASH_MAX_BYTES] + "\n... (truncated)"
        parts.append(text)
    if stderr:
        text = stderr.decode(errors="replace")
        if len(text) > _BASH_MAX_BYTES:
            text = text[:_BASH_MAX_BYTES] + "\n... (truncated)"
        parts.append(f"STDERR:\n{text}")
    if proc.returncode != 0:
        parts.append(f"Exit code: {proc.returncode}")

    return "\n".join(parts) if parts else "(no output)"


async def _handle_todo_write(args: dict) -> str:
    todos = args.get("todos", [])
    if not todos:
        return "Todo list cleared."

    lines = []
    for i, item in enumerate(todos, 1):
        content = item.get("content", "")
        priority = item.get("priority", "medium")
        status = item.get("status", "pending")
        lines.append(f"[{status}] [{priority}] {i}. {content}")

    return "\n".join(lines)


async def _handle_create_plan(args: dict, plans_dir: Path) -> str | ToolError:
    content = args.get("content", "")

    def _create():
        plans_dir.mkdir(parents=True, exist_ok=True)
        plan_path = plans_dir / "plan.md"
        plan_path.write_text(content, encoding="utf-8")
        return f"Plan created at {plan_path}"

    try:
        return await asyncio.to_thread(_create)
    except OSError as exc:
        return ToolError(
            message=f"Error writing plan: {exc}",
            tool_name="create_plan",
            is_user_error=False,
        )


async def _handle_update_plan(args: dict, plans_dir: Path) -> str | ToolError:
    content = args.get("content", "")
    plan_path = plans_dir / "plan.md"

    def _update() -> str | ToolError:
        if not plan_path.exists():
            return ToolError(
                message="Error: No plan found. Use create_plan first.",
                tool_name="update_plan",
                is_user_error=True,
            )
        try:
            plan_path.write_text(content, encoding="utf-8")
        except OSError as exc:
            return ToolError(
                message=f"Error writing plan: {exc}",
                tool_name="update_plan",
                is_user_error=False,
            )
        return f"Plan updated at {plan_path}"

    return await asyncio.to_thread(_update)


async def _handle_read_plan(args: dict, plans_dir: Path) -> str | ToolError:
    plan_path = plans_dir / "plan.md"

    def _read() -> str | ToolError:
        if not plan_path.exists():
            return ToolError(
                message="No plan found. Use create_plan to create one.",
                tool_name="read_plan",
                is_user_error=True,
            )
        return plan_path.read_text(encoding="utf-8", errors="replace")

    try:
        return await asyncio.to_thread(_read)
    except OSError as exc:
        return ToolError(
            message=f"Error reading plan: {exc}",
            tool_name="read_plan",
            is_user_error=False,
        )


def _is_private_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv4Address):
        return ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast
    return (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_site_local
    )


async def _handle_web_fetch(args: dict) -> str | ToolError:
    url = args.get("url", "")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return ToolError(
            message=f"Error: unsupported URL scheme {parsed.scheme!r}. Only http and https are allowed.",
            tool_name="web_fetch",
            is_user_error=True,
        )

    if not parsed.hostname:
        return ToolError(
            message="Error: invalid URL: missing hostname.",
            tool_name="web_fetch",
            is_user_error=True,
        )

    class _SafeHTTPConnection(http.client.HTTPConnection):
        def connect(self):
            super().connect()
            sock_ip = self.sock.getpeername()[0]
            try:
                addr = ipaddress.ip_address(sock_ip)
            except ValueError:
                raise urllib.error.URLError(f"Invalid IP address: {sock_ip}")
            if _is_private_ip(addr):
                raise urllib.error.URLError(
                    f"Connection to private IP {sock_ip} blocked"
                )

    class _SafeHTTPSConnection(_SafeHTTPConnection, http.client.HTTPSConnection):
        pass

    class _SafeHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req, *args, **kwargs):
            return self.do_open(_SafeHTTPConnection, req, *args, **kwargs)

    class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req, *args, **kwargs):
            ctx = ssl.create_default_context()
            return self.do_open(
                lambda host, **kw: _SafeHTTPSConnection(host, context=ctx, **kw),
                req,
                *args,
                **kwargs,
            )

    class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            p = urllib.parse.urlparse(newurl)
            if p.scheme not in ("http", "https"):
                raise urllib.error.URLError(
                    f"Redirect to non-HTTP(S) URL blocked: {newurl}"
                )
            if p.hostname:
                try:
                    results = socket.getaddrinfo(
                        p.hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM
                    )
                    for family, _, _, _, sockaddr in results:
                        ip = sockaddr[0]
                        addr = ipaddress.ip_address(ip)
                        if _is_private_ip(addr):
                            raise urllib.error.URLError(
                                f"Redirect to private IP blocked: {ip}"
                            )
                except socket.gaierror as exc:
                    raise urllib.error.URLError(
                        f"Failed to resolve redirect hostname {p.hostname}: {exc}"
                    )
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    def _fetch() -> str:
        opener = urllib.request.build_opener(
            _SafeHTTPHandler, _SafeHTTPSHandler, _SafeRedirectHandler
        )
        with opener.open(url, timeout=30) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.read(_WEB_FETCH_MAX_CHARS * 10).decode(
                charset, errors="replace"
            )

    try:
        raw = await asyncio.to_thread(_fetch)
    except Exception as exc:
        return ToolError(
            message=f"Error fetching URL: {exc}",
            tool_name="web_fetch",
            is_user_error=isinstance(exc, ValueError),
        )

    text = _strip_html(raw)
    if len(text) > _WEB_FETCH_MAX_CHARS:
        text = text[:_WEB_FETCH_MAX_CHARS] + "\n... (truncated)"
    return text


async def _handle_web_search(args: dict) -> str | ToolError:
    query = args.get("query", "")
    max_results = args.get("max_results", 5)

    try:
        results = await asyncio.to_thread(_web_search_impl, query, max_results)
    except ImportError:
        return ToolError(
            message="Error: ddgs is not installed. Install it with: pip install ddgs",
            tool_name="web_search",
            is_user_error=False,
        )
    except Exception as exc:
        return ToolError(
            message=f"Error performing search: {exc}",
            tool_name="web_search",
            is_user_error=False,
        )

    if not results:
        return "No results found."

    lines = []
    for r in results:
        lines.append(f"**{r.get('title', '')}**")
        lines.append(r.get("href", ""))
        lines.append(r.get("body", ""))
        lines.append("")
    return "\n".join(lines)


# -- Tool definitions (OpenAI function-calling format) --

_TOOL_DEFS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file content with optional line offset and limit. Returns lines with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative file path",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Starting line number (1-based, default: 1)",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to read",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file. Creates parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Find and replace text in a file. old_text must match exactly once.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to edit"},
                    "old_text": {
                        "type": "string",
                        "description": "Text to find (must be unique in file)",
                    },
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern. Supports ** for recursive matching.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern (e.g. '**/*.py')",
                    },
                    "path": {
                        "type": "string",
                        "description": "Root directory to search in (default: current dir)",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file content with regex. Returns matching lines with file:line format.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern to search for",
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search (default: current dir)",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default: 120)",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web using DuckDuckGo. Requires optional ddgs package.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results (default: 5)",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch a URL and return its text content (HTML tags stripped). Truncated to 10k chars.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_plan",
            "description": "Write a markdown plan to the plans directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Plan content in markdown",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_plan",
            "description": "Overwrite an existing plan file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Updated plan content",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_directory",
            "description": "List files and directories in a path (ls equivalent).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute or relative directory path (default: current directory)",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "question",
            "description": "Ask the user a question and return their answer. Use for disambiguation, choosing between options, or gathering required input.",
            "parameters": {
                "type": "object",
                "properties": {
                    "header": {
                        "type": "string",
                        "description": "Short label for the question (max 30 chars)",
                    },
                    "question": {
                        "type": "string",
                        "description": "The question to ask the user",
                    },
                    "multiple": {
                        "type": "boolean",
                        "description": "Allow selecting multiple options (default: false)",
                    },
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Available choices",
                    },
                },
                "required": ["header", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "TodoWrite",
            "description": "Create and manage a task list for the current session. Tracks todo items by content, priority, and status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "Brief description of the task",
                                },
                                "priority": {
                                    "type": "string",
                                    "enum": ["high", "medium", "low"],
                                    "description": "Priority level",
                                },
                                "status": {
                                    "type": "string",
                                    "enum": [
                                        "in_progress",
                                        "completed",
                                        "cancelled",
                                        "pending",
                                    ],
                                    "description": "Current status",
                                },
                            },
                        },
                        "description": "List of todo items to set",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_plan",
            "description": "Read the current plan content.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

# Mapping of tool name -> handler function
_SIMPLE_HANDLERS: dict[str, Callable] = {
    "read_file": _handle_read_file,
    "write_file": _handle_write_file,
    "edit_file": _handle_edit_file,
    "glob": _handle_glob,
    "grep": _handle_grep,
    "bash": _handle_bash,
    "read_directory": _handle_read_directory,
    "web_fetch": _handle_web_fetch,
    "web_search": _handle_web_search,
}

_PLAN_HANDLERS: dict[str, Callable] = {
    "create_plan": _handle_create_plan,
    "update_plan": _handle_update_plan,
    "read_plan": _handle_read_plan,
}

_TODO_HANDLERS: dict[str, Callable] = {
    "TodoWrite": _handle_todo_write,
}

#: Read handlers that accept ``confine_root`` (``ChatConfig.read_root``).
_READ_HANDLERS_WITH_ROOT = frozenset({"read_file", "read_directory", "glob", "grep"})

_QUESTION_HANDLERS: dict[str, Callable] = {
    "question": _handle_question,
}


class BuiltinToolManager:
    """Manages built-in tools for the chat client."""

    def __init__(self, config: ChatConfig):
        self._config = config

    @property
    def tool_names(self) -> set[str]:
        return {d["function"]["name"] for d in _TOOL_DEFS}

    def get_tool_definitions(self) -> list[dict]:
        return list(_TOOL_DEFS)

    async def call_tool(self, name: str, arguments: dict) -> str | ToolError:
        # One knob governs both tool families (#462): a user-set
        # tool_timeout is the default bash bound; the model's explicit
        # timeout arg stays the more specific override. Other builtin
        # handlers keep their own internal bounds (grep/web 30s).
        # A valid model-supplied timeout is capped at _BASH_MAX_TIMEOUT (an
        # unbounded value would pin the turn); the operator's configured
        # tool_timeout is trusted as-is (#759).
        if name == "bash":
            model_timeout = arguments.get("timeout")
            if _is_valid_timeout(model_timeout):
                if model_timeout > _BASH_MAX_TIMEOUT:
                    arguments = {**arguments, "timeout": _BASH_MAX_TIMEOUT}
            elif self._config.tool_timeout is not None:
                arguments = {**arguments, "timeout": self._config.tool_timeout}
        # write_file/edit_file honor the configured workspace sandbox (#611):
        # when write_root is set, absolute-path writes that escape it are
        # rejected. write_root is None for interactive chat (unchanged).
        if name in ("write_file", "edit_file"):
            return await _SIMPLE_HANDLERS[name](
                arguments, confine_root=self._config.write_root
            )
        # Reads are confined the same way when read_root is set (#758), so a
        # headless agent can't read credentials outside its workspace.
        if name in _READ_HANDLERS_WITH_ROOT:
            return await _SIMPLE_HANDLERS[name](
                arguments, confine_root=self._config.read_root
            )
        if name in _SIMPLE_HANDLERS:
            return await _SIMPLE_HANDLERS[name](arguments)
        if name in _PLAN_HANDLERS:
            return await _PLAN_HANDLERS[name](arguments, self._config.plans_dir)
        if name in _TODO_HANDLERS:
            return await _TODO_HANDLERS[name](arguments)
        if name in _QUESTION_HANDLERS:
            return await _QUESTION_HANDLERS[name](arguments)
        return ToolError(
            message=f"Unknown built-in tool: {name!r}",
            tool_name=name,
            is_user_error=True,
        )
