"""Opt-in dump of chat requests (APPLERUM_DEBUG_DUMP_DIR).

When set, every generate_chat call writes one JSON file holding the prompt as
the model saw it (after the chat template) and the model's raw output, before
any tool-call/thinking parsing. Off by default; never fails a request.
"""

import json
from unittest.mock import patch

import pytest

from applerum.context import request_id_var
from applerum.utils import debug_dump


def _only_dump(dir_):
    files = list(dir_.glob("*.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text())


class TestEnabledDir:
    def test_real_paths_enable_it(self, tmp_path):
        assert debug_dump.enabled_dir(str(tmp_path)) == tmp_path
        assert debug_dump.enabled_dir(tmp_path) == tmp_path

    def test_unset_is_off(self):
        assert debug_dump.enabled_dir(None) is None
        assert debug_dump.enabled_dir("") is None

    def test_magicmock_setting_is_off(self):
        """A MagicMock implements ``__fspath__`` (it returns
        ``MagicMock/settings.debug_dump_dir/<id>``), so it passes an
        ``os.PathLike`` check: every test with mocked settings then wrote
        dumps into the working tree."""
        from unittest.mock import MagicMock

        assert debug_dump.enabled_dir(MagicMock().debug_dump_dir) is None


class TestWriteDump:
    def test_writes_one_json_file_named_by_request_id(self, tmp_path):
        path = debug_dump.write_dump(
            tmp_path,
            {"request_id": "abcdef1234567890", "model": "org/m", "output": "x"},
        )
        assert path is not None and path.parent == tmp_path
        assert "abcdef12" in path.name
        assert json.loads(path.read_text())["output"] == "x"

    def test_unwritable_dir_never_raises(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("not a directory")
        assert debug_dump.write_dump(blocker / "sub", {"request_id": "r"}) is None

    def test_path_characters_in_request_id_stay_inside_the_dir(self, tmp_path):
        d = tmp_path / "dumps"
        (d / "x").mkdir(parents=True)
        path = debug_dump.write_dump(d, {"request_id": "../../../x", "model": "../m"})
        assert path is not None and path.parent == d
        assert [p for p in tmp_path.rglob("*.json")] == [path]

    def test_tilde_and_whitespace_are_normalized(self, monkeypatch):
        # A literal "~" would otherwise create ./~/dumps under the cwd.
        from pathlib import Path

        from applerum.config import Settings

        monkeypatch.setenv("HOME", "/tmp/applerum-home")
        monkeypatch.setenv("APPLERUM_DEBUG_DUMP_DIR", "  ~/dumps  ")
        assert Settings(_env_file=None).debug_dump_dir == Path(
            "/tmp/applerum-home/dumps"
        )

    def test_empty_env_value_leaves_dumping_off(self, monkeypatch):
        # APPLERUM_DEBUG_DUMP_DIR= (commented-out style) must not become Path('.')
        from applerum.config import Settings

        monkeypatch.setenv("APPLERUM_DEBUG_DUMP_DIR", "")
        assert Settings(_env_file=None).debug_dump_dir is None

    def test_non_ascii_round_trips_as_utf8(self, tmp_path):
        text = "värmepump 日本 🔥"
        path = debug_dump.write_dump(tmp_path, {"request_id": "r", "output": text})
        assert path is not None
        assert json.loads(path.read_bytes().decode("utf-8"))["output"] == text

    def test_prompt_token_ids_are_decoded(self):
        class Tok:
            def decode(self, ids):
                return "|".join(map(str, ids))

        text, n = debug_dump.prompt_text([1, 2, 3], Tok())
        assert text == "1|2|3" and n == 3
        assert debug_dump.prompt_text("plain", Tok()) == ("plain", None)


class TestGenerateChatDump:
    @pytest.fixture(autouse=True)
    def _request_id(self):
        token = request_id_var.set("feedbeef00000000")
        yield
        request_id_var.reset(token)

    @pytest.mark.asyncio
    async def test_non_stream_dumps_prompt_and_raw_output(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")
        raw = "<|tool_call>call:varmpump{timmar:4}<tool_call|>"
        seen = {}

        async def fake_full(lm, prompt, *args, **kwargs):
            seen["prompt"] = prompt
            return {"text": raw, "done": True, "stats": None}

        tools = [
            {"type": "function", "function": {"name": "varmepump", "parameters": {}}}
        ]
        with patch.object(inference, "_full_completion", side_effect=fake_full):
            await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                options={"temperature": 1.0},
                tools=tools,
                stream=False,
            )
        dump = _only_dump(tmp_path / "dumps")
        assert dump["request_id"] == "feedbeef00000000"
        assert dump["output"] == raw
        assert dump["prompt"] == debug_dump.prompt_text(seen["prompt"], None)[0]
        assert dump["tools"] == ["varmepump"]
        assert dump["options"]["temperature"] == 1.0
        assert dump["stream"] is False

    @pytest.mark.asyncio
    async def test_stream_dumps_accumulated_output(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")

        async def fake_stream(*args, **kwargs):
            yield {"thinking": "let me ", "done": False}
            yield {"text": "<|tool_call>call:", "done": False}
            yield {"text": "varmpump{}<tool_call|>", "done": False}
            yield {"done": True, "stats": None}

        with patch.object(inference, "_stream_completion", side_effect=fake_stream):
            gen = await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for _ in gen:
                pass
        dump = _only_dump(tmp_path / "dumps")
        assert dump["output"] == "<|tool_call>call:varmpump{}<tool_call|>"
        assert dump["thinking"] == "let me "
        assert dump["stream"] is True
        assert "truncated" not in dump

    @pytest.mark.asyncio
    async def test_stream_closed_before_done_is_marked_truncated(
        self, mock_manager, monkeypatch, tmp_path
    ):
        # A client disconnect closes the stream early; the dump must not look
        # like a finished turn.
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")

        async def fake_stream(*args, **kwargs):
            yield {"text": "part", "done": False}
            yield {"text": "more", "done": False}
            yield {"done": True, "stats": None}

        with patch.object(inference, "_stream_completion", side_effect=fake_stream):
            gen = await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for chunk in gen:
                if chunk.get("text") == "part":
                    break
            await gen.aclose()
        dump = _only_dump(tmp_path / "dumps")
        assert dump["truncated"] is True
        assert dump["output"] == "part"

    @pytest.mark.asyncio
    async def test_stream_prefers_unfiltered_raw_text(
        self, mock_manager, monkeypatch, tmp_path
    ):
        # gpt-oss: the channel filter streams only visible text; tool calls
        # (commentary to=functions.X) arrive only in the done chunk's raw_text.
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")
        raw = "<|channel|>commentary to=functions.read_file<|message|>{}<|call|>"

        async def fake_stream(*args, **kwargs):
            yield {"text": "", "done": False}
            yield {"done": True, "stats": None, "raw_text": raw}

        with patch.object(inference, "_stream_completion", side_effect=fake_stream):
            gen = await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            async for _ in gen:
                pass
        dump = _only_dump(tmp_path / "dumps")
        assert dump["output"] == raw
        assert dump["visible_text"] == ""

    @pytest.mark.asyncio
    async def test_non_stream_prefers_unfiltered_raw_text(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")
        raw = "<|channel|>analysis<|message|>hmm<|end|><|channel|>final<|message|>hi"

        async def fake_full(*args, **kwargs):
            return {"text": "hi", "raw_text": raw, "done": True, "stats": None}

        with patch.object(inference, "_full_completion", side_effect=fake_full):
            await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=False,
            )
        dump = _only_dump(tmp_path / "dumps")
        assert dump["output"] == raw
        assert dump["visible_text"] == "hi"

    @pytest.mark.asyncio
    async def test_disabled_by_default_writes_nothing(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", None)
        before = set(tmp_path.rglob("*"))
        monkeypatch.chdir(tmp_path)

        async def fake_full(*args, **kwargs):
            return {"text": "ok", "done": True, "stats": None}

        with patch.object(inference, "_full_completion", side_effect=fake_full):
            await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=False,
            )
        assert set(tmp_path.rglob("*")) == before

    @pytest.mark.asyncio
    async def test_dump_failure_does_not_fail_the_request(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        blocker = tmp_path / "file"
        blocker.write_text("x")
        monkeypatch.setattr(inference.settings, "debug_dump_dir", blocker / "sub")

        async def fake_full(*args, **kwargs):
            return {"text": "ok", "done": True, "stats": None}

        with patch.object(inference, "_full_completion", side_effect=fake_full):
            result = await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=False,
            )
        assert result["text"] == "ok"

    @pytest.mark.asyncio
    async def test_record_builder_failure_does_not_fail_the_request(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")

        def boom(*args, **kwargs):
            raise AttributeError("malformed tool")

        async def fake_full(*args, **kwargs):
            return {"text": "ok", "done": True, "stats": None}

        with (
            patch.object(inference, "_chat_dump_record", side_effect=boom),
            patch.object(inference, "_full_completion", side_effect=fake_full),
        ):
            result = await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=False,
            )
        assert result["text"] == "ok"

    @pytest.mark.asyncio
    async def test_failed_non_stream_generation_is_dumped_with_the_error(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")

        async def fake_full(*args, **kwargs):
            raise MemoryError("KV preflight")

        with patch.object(inference, "_full_completion", side_effect=fake_full):
            with pytest.raises(MemoryError):
                await inference.generate_chat(
                    mock_manager,
                    "qwen3:latest",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )
        dump = _only_dump(tmp_path / "dumps")
        assert dump["error"] == "MemoryError: KV preflight"
        assert dump.get("output") is None

    @pytest.mark.asyncio
    async def test_failed_stream_is_dumped_with_the_error(
        self, mock_manager, monkeypatch, tmp_path
    ):
        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")

        async def fake_stream(*args, **kwargs):
            yield {"text": "partial", "done": False}
            raise RuntimeError("prefill OOM")

        with patch.object(inference, "_stream_completion", side_effect=fake_stream):
            gen = await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            with pytest.raises(RuntimeError):
                async for _ in gen:
                    pass
        dump = _only_dump(tmp_path / "dumps")
        assert dump["output"] == "partial"
        assert dump["error"] == "RuntimeError: prefill OOM"

    @pytest.mark.asyncio
    async def test_cancelled_stream_is_truncated_not_an_error(
        self, mock_manager, monkeypatch, tmp_path
    ):
        # Like the engine's metrics, a cancellation is not a failed generation.
        import asyncio

        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")

        async def fake_stream(*args, **kwargs):
            yield {"text": "partial", "done": False}
            raise asyncio.CancelledError()

        with patch.object(inference, "_stream_completion", side_effect=fake_stream):
            gen = await inference.generate_chat(
                mock_manager,
                "qwen3:latest",
                [{"role": "user", "content": "hi"}],
                stream=True,
            )
            with pytest.raises(asyncio.CancelledError):
                async for _ in gen:
                    pass
        dump = _only_dump(tmp_path / "dumps")
        assert dump["truncated"] is True
        assert "error" not in dump

    @pytest.mark.asyncio
    async def test_cancelled_non_stream_is_truncated_not_an_error(
        self, mock_manager, monkeypatch, tmp_path
    ):
        import asyncio

        from applerum.engine import inference

        monkeypatch.setattr(inference.settings, "debug_dump_dir", tmp_path / "dumps")

        async def fake_full(*args, **kwargs):
            raise asyncio.CancelledError()

        with patch.object(inference, "_full_completion", side_effect=fake_full):
            with pytest.raises(asyncio.CancelledError):
                await inference.generate_chat(
                    mock_manager,
                    "qwen3:latest",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )
        dump = _only_dump(tmp_path / "dumps")
        assert dump["truncated"] is True
        assert "error" not in dump
