"""reasoning_effort plumbing in applerum.engine.chat_templating."""

from unittest.mock import MagicMock

from applerum.engine.chat_templating import apply_chat_template_text
from applerum.engine.template_caps import TemplateCaps


def _capturing_tokenizer():
    tok = MagicMock()
    captured: dict = {}

    def _apply(messages, **kwargs):
        captured.update(kwargs)
        return "PROMPT"

    tok.apply_chat_template = _apply
    return tok, captured


_MSGS = [{"role": "user", "content": "hi"}]


class TestReasoningEffortPlumbing:
    def test_passes_reasoning_effort_when_supported(self):
        tok, captured = _capturing_tokenizer()
        caps = TemplateCaps(supports_reasoning_effort=True)
        apply_chat_template_text(tok, _MSGS, None, caps, reasoning_effort="low")
        assert captured.get("reasoning_effort") == "low"

    def test_omits_when_template_unsupported(self):
        tok, captured = _capturing_tokenizer()
        caps = TemplateCaps(supports_reasoning_effort=False)
        apply_chat_template_text(tok, _MSGS, None, caps, reasoning_effort="low")
        assert "reasoning_effort" not in captured

    def test_omits_when_none(self):
        tok, captured = _capturing_tokenizer()
        caps = TemplateCaps(supports_reasoning_effort=True)
        apply_chat_template_text(tok, _MSGS, None, caps, reasoning_effort=None)
        assert "reasoning_effort" not in captured


class TestThinkingSwitchName:
    """The thinking switch goes to the template under the name it reads."""

    def test_reasoning_switch_gets_the_resolved_value(self):
        tok, captured = _capturing_tokenizer()
        caps = TemplateCaps(supports_enable_thinking=True, thinking_kwarg="reasoning")
        apply_chat_template_text(tok, _MSGS, None, caps, enable_thinking=False)
        assert captured.get("reasoning") is False
        assert "enable_thinking" not in captured

    def test_reasoning_switch_defaults_like_enable_thinking(self):
        # No explicit choice: think, unless tools were declared.
        caps = TemplateCaps(
            supports_enable_thinking=True,
            supports_tools=True,
            thinking_kwarg="reasoning",
        )
        tok, captured = _capturing_tokenizer()
        apply_chat_template_text(tok, _MSGS, None, caps)
        assert captured.get("reasoning") is True
        tok, captured = _capturing_tokenizer()
        apply_chat_template_text(tok, _MSGS, [{"type": "function"}], caps)
        assert captured.get("reasoning") is False

    def test_default_switch_name_is_enable_thinking(self):
        tok, captured = _capturing_tokenizer()
        caps = TemplateCaps(supports_enable_thinking=True)
        apply_chat_template_text(tok, _MSGS, None, caps, enable_thinking=True)
        assert captured.get("enable_thinking") is True
        assert "reasoning" not in captured
