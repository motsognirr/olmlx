"""A chat template that opens ``<think>`` in the prompt (Qwen3.5/3.6, Qwen4,
DeepSeek-R1) makes the model start *inside* a thinking block, so the output
has no opener. The engine restores it, and every consumer then sees an
ordinary ``<think>...</think>`` block instead of guessing from an orphaned
``</think>``."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from applerum.engine.inference import (
    _prepend_think_opener,
    _prompt_opens_think_block,
    generate_completion,
)
from applerum.engine.tool_parser import parse_model_output
from applerum.routers.thinking_split import flush_split_thinking, split_chunk_parts

QWEN_OPEN = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"


class TestPromptOpensThinkBlock:
    def test_prompt_ending_in_opener(self):
        assert _prompt_opens_think_block(QWEN_OPEN) is True
        assert _prompt_opens_think_block(QWEN_OPEN.rstrip()) is True

    def test_closed_block_is_not_open(self):
        closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        assert _prompt_opens_think_block(closed) is False
        assert (
            _prompt_opens_think_block("<|im_start|>assistant\n<think></think>") is False
        )

    def test_no_opener(self):
        assert _prompt_opens_think_block("<|im_start|>assistant\n") is False

    def test_non_string_prompt(self):
        assert _prompt_opens_think_block([1, 2, 3]) is False
        assert _prompt_opens_think_block(None) is False


async def _agen(chunks, *, raise_first: Exception | None = None):
    if raise_first is not None:
        raise raise_first
    for chunk in chunks:
        yield chunk


async def _collect(stream):
    return [chunk async for chunk in stream]


def _split_all(chunks, *, thinking_expected=True):
    state: dict = {"thinking_expected": thinking_expected}
    thinking = content = ""
    for chunk in chunks:
        if "text" not in chunk or chunk.get("done"):
            continue
        for channel, text in split_chunk_parts(chunk, state):
            if channel == "thinking":
                thinking += text
            else:
                content += text
    tail_thinking, tail_content = flush_split_thinking(state)
    return thinking + tail_thinking, content + tail_content


class TestPrependThinkOpener:
    @pytest.mark.asyncio
    async def test_opener_precedes_first_text_chunk(self):
        chunks = await _collect(
            _prepend_think_opener(_agen([{"text": "a"}, {"text": "b"}]))
        )
        assert chunks == [
            {"text": "<think>", "done": False},
            {"text": "a"},
            {"text": "b"},
        ]

    @pytest.mark.asyncio
    async def test_no_text_no_opener(self):
        done = {"done": True, "text": "", "stats": None}
        chunks = await _collect(_prepend_think_opener(_agen([done])))
        assert chunks == [done]

    @pytest.mark.asyncio
    async def test_error_before_first_chunk_emits_nothing(self):
        """Routers prime the first chunk to turn a preflight failure into an
        HTTP status; the opener must not get in ahead of that."""
        stream = _prepend_think_opener(_agen([], raise_first=ValueError("boom")))
        with pytest.raises(ValueError):
            await stream.__anext__()

    @pytest.mark.asyncio
    async def test_long_thinking_stays_thinking_when_streamed(self):
        """Past the 1024-character orphan window, the whole trace used to be
        emitted as content, with a literal ``</think>``."""
        reasoning = "step " * 600
        raw = [{"text": reasoning[i : i + 50]} for i in range(0, len(reasoning), 50)]
        raw += [{"text": "</think>\n\n"}, {"text": "The answer is 12."}]

        thinking, content = _split_all(raw)
        assert "step" in content  # the bug

        thinking, content = _split_all(
            await _collect(_prepend_think_opener(_agen(raw)))
        )
        assert thinking.strip() == reasoning.strip()
        assert content.strip() == "The answer is 12."

    @pytest.mark.asyncio
    async def test_truncated_thinking_stays_thinking_when_streamed(self):
        raw = [{"text": "short reasoning, cut off"}]
        thinking, content = _split_all(
            await _collect(_prepend_think_opener(_agen(raw)))
        )
        assert thinking == "short reasoning, cut off"
        assert content == ""

    @pytest.mark.asyncio
    async def test_closes_the_wrapped_stream(self):
        inner = _agen([{"text": "a"}, {"text": "b"}])
        stream = _prepend_think_opener(inner)
        await stream.__anext__()
        await stream.aclose()
        with pytest.raises(StopAsyncIteration):
            await inner.__anext__()


class TestNonStreamingParse:
    def test_truncated_thinking_is_not_content(self):
        thinking, visible, _ = parse_model_output(
            "<think>" + "reasoning that hit max_tokens", False, thinking_expected=True
        )
        assert thinking == "reasoning that hit max_tokens"
        assert visible == ""


class TestGenerateCompletionWiring:
    async def _run(self, mock_manager, templated: str, output: str = "out"):
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.return_value = templated
        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": MagicMock()}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value=output,
                ):
                    return await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        enable_thinking=True,
                    )

    @pytest.mark.asyncio
    async def test_non_streaming_text_gets_the_opener(self, mock_manager):
        result = await self._run(mock_manager, QWEN_OPEN)
        assert result["text"].startswith("<think>")

    @pytest.mark.asyncio
    async def test_non_streaming_text_untouched_without_open_block(self, mock_manager):
        result = await self._run(mock_manager, "<|im_start|>assistant\n")
        assert not result["text"].startswith("<think>")

    @pytest.mark.asyncio
    async def test_template_failure_leaves_user_text_alone(self, mock_manager):
        """After a template failure the prompt is the user's own text, so a
        trailing ``<think>`` in it says nothing about the model's state."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.side_effect = RuntimeError("bad")
        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": MagicMock()}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="out",
                ):
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Continue this: <think>",
                        stream=False,
                        apply_chat_template=True,
                        enable_thinking=True,
                    )
        assert result["text"] == "out"
