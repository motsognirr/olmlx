"""Tests for applerum.engine.template_caps."""

from unittest.mock import MagicMock

from applerum.engine.template_caps import TemplateCaps, detect_caps


class TestTemplateCaps:
    def test_defaults(self):
        caps = TemplateCaps()
        assert caps.supports_tools is False
        assert caps.supports_enable_thinking is False
        assert caps.has_thinking_tags is False

    def test_custom_values(self):
        caps = TemplateCaps(
            supports_tools=True,
            supports_enable_thinking=True,
            has_thinking_tags=True,
        )
        assert caps.supports_tools is True
        assert caps.supports_enable_thinking is True
        assert caps.has_thinking_tags is True


class TestDetectCaps:
    def test_no_template(self):
        tok = MagicMock(spec=[])  # no chat_template attribute
        caps = detect_caps(tok)
        assert caps.supports_tools is False
        assert caps.supports_enable_thinking is False
        assert caps.has_thinking_tags is False

    def test_none_template(self):
        tok = MagicMock()
        tok.chat_template = None
        caps = detect_caps(tok)
        assert caps.supports_tools is False

    def test_basic_template(self):
        tok = MagicMock()
        tok.chat_template = "{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_tools is False
        assert caps.supports_enable_thinking is False
        assert caps.has_thinking_tags is False

    def test_tools_template(self):
        tok = MagicMock()
        tok.chat_template = "{{ messages }}{% if tools %}{{ tools }}{% endif %}"
        caps = detect_caps(tok)
        assert caps.supports_tools is True
        assert caps.supports_enable_thinking is False

    def test_thinking_template(self):
        tok = MagicMock()
        tok.chat_template = "{% if enable_thinking %}<think>{% endif %}{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_enable_thinking is True
        assert caps.thinking_kwarg == "enable_thinking"
        assert caps.has_thinking_tags is True

    def test_reasoning_switch_template(self):
        """GigaChat 4 switches thinking with a boolean ``reasoning`` variable
        (defaulted inside the template) instead of ``enable_thinking``."""
        tok = MagicMock()
        tok.chat_template = (
            "{%- if reasoning is not defined or reasoning is none -%}"
            "{%- set reasoning = True -%}{%- endif -%}"
            "{{ messages }}assistant"
            "{%- if reasoning -%}<think>{%- else -%}<think></think>{%- endif -%}"
        )
        caps = detect_caps(tok)
        assert caps.supports_enable_thinking is True
        assert caps.thinking_kwarg == "reasoning"

    def test_template_with_loop_controls_is_still_parsed(self):
        """GigaChat 4's template uses ``{% break %}``, which plain Jinja
        can't parse. transformers renders with the loop-controls extension,
        and detection must parse the same dialect, or it falls back to
        substring matching and misses the ``reasoning`` switch."""
        tok = MagicMock()
        tok.chat_template = (
            "{%- if reasoning is not defined -%}{%- set reasoning = True -%}"
            "{%- endif -%}"
            "{%- for m in messages -%}{%- if m.stop -%}{%- break -%}{%- endif -%}"
            "{{ m.content }}{%- endfor -%}"
            "{%- if reasoning -%}<think>{%- endif -%}"
        )
        caps = detect_caps(tok)
        assert caps.supports_enable_thinking is True
        assert caps.thinking_kwarg == "reasoning"

    def test_enable_thinking_wins_over_reasoning(self):
        tok = MagicMock()
        tok.chat_template = (
            "{% if enable_thinking %}<think>{% endif %}{{ reasoning }}{{ messages }}"
        )
        assert detect_caps(tok).thinking_kwarg == "enable_thinking"

    def test_reasoning_variable_without_think_tags_is_not_a_switch(self):
        tok = MagicMock()
        tok.chat_template = "{% if reasoning %}R{% endif %}{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_enable_thinking is False
        assert caps.thinking_kwarg == "enable_thinking"

    def test_message_reasoning_field_is_not_a_switch(self):
        # ``message.reasoning`` is an attribute, not a template variable.
        tok = MagicMock()
        tok.chat_template = (
            "{% for message in messages %}<think>{{ message.reasoning }}</think>"
            "{% endfor %}"
        )
        assert detect_caps(tok).supports_enable_thinking is False

    def test_reasoning_effort_template(self):
        # gpt-oss / Harmony style: a reasoning_effort variable, no enable_thinking.
        tok = MagicMock()
        tok.chat_template = "Reasoning: {{ reasoning_effort }}{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_reasoning_effort is True
        assert caps.supports_enable_thinking is False

    def test_no_reasoning_effort_by_default(self):
        tok = MagicMock()
        tok.chat_template = "{% if enable_thinking %}<think>{% endif %}{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_reasoning_effort is False

    def test_qwen_style_template(self):
        tok = MagicMock()
        tok.chat_template = (
            "{{ messages }}{% if tools %}{{ tools }}{% endif %}"
            "{% if enable_thinking %}<think>{% endif %}"
        )
        caps = detect_caps(tok)
        assert caps.supports_tools is True
        assert caps.supports_enable_thinking is True
        assert caps.has_thinking_tags is True

    def test_list_template(self):
        tok = MagicMock()
        tok.chat_template = [
            {"name": "default", "template": "{{ messages }}"},
            {"name": "tool_use", "template": "{{ tools }}"},
        ]
        caps = detect_caps(tok)
        assert caps.supports_tools is True

    def test_list_template_empty(self):
        tok = MagicMock()
        tok.chat_template = []
        caps = detect_caps(tok)
        assert caps.supports_tools is False

    def test_list_template_with_non_dicts(self):
        tok = MagicMock()
        tok.chat_template = [
            {"template": "{{ messages }} with tools"},
            "not a dict",
        ]
        caps = detect_caps(tok)
        # "tools" is static text, not a Jinja2 variable — correctly False
        assert caps.supports_tools is False

    def test_thinking_in_lowercase(self):
        tok = MagicMock()
        tok.chat_template = "{{ messages }} Thinking block"
        caps = detect_caps(tok)
        assert caps.has_thinking_tags is True

    def test_tools_variable_detected(self):
        """Jinja2 variable `tools` in template → supports_tools=True."""
        tok = MagicMock()
        tok.chat_template = "{% if tools %}{{ tools }}{% endif %}"
        caps = detect_caps(tok)
        assert caps.supports_tools is True

    def test_tools_in_comment_not_detected(self):
        """The word 'tools' only in a Jinja2 comment → supports_tools=False."""
        tok = MagicMock()
        tok.chat_template = "{# tools #}{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_tools is False

    def test_tools_in_static_text_not_detected(self):
        """The word 'tools' only in static text → supports_tools=False."""
        tok = MagicMock()
        tok.chat_template = "The word tools appears here. {{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_tools is False

    def test_enable_thinking_variable_detected(self):
        """Jinja2 variable `enable_thinking` → supports_enable_thinking=True."""
        tok = MagicMock()
        tok.chat_template = "{% if enable_thinking %}think{% endif %}{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_enable_thinking is True

    def test_enable_thinking_in_comment_not_detected(self):
        """The word 'enable_thinking' only in a comment → supports_enable_thinking=False."""
        tok = MagicMock()
        tok.chat_template = "{# enable_thinking #}{{ messages }}"
        caps = detect_caps(tok)
        assert caps.supports_enable_thinking is False

    def test_malformed_template_falls_back_to_substring(self):
        """Invalid Jinja2 → fall back to substring matching."""
        tok = MagicMock()
        tok.chat_template = "{% if tools %}{{ tools }}{%"  # unclosed block
        caps = detect_caps(tok)
        # Substring fallback finds "tools"
        assert caps.supports_tools is True

    def test_list_template_jinja_parsing(self):
        """List-of-dicts format works with AST-based parsing."""
        tok = MagicMock()
        tok.chat_template = [
            {"name": "default", "template": "{{ messages }}"},
            {"name": "tool_use", "template": "{% if tools %}{{ tools }}{% endif %}"},
        ]
        caps = detect_caps(tok)
        assert caps.supports_tools is True

    def test_uses_tool_responses_detected(self):
        """Template accessing message.tool_responses → uses_tool_responses=True."""
        tok = MagicMock()
        tok.chat_template = (
            "{% for msg in messages %}"
            "{% if msg.tool_responses %}{{ msg.tool_responses }}{% endif %}"
            "{% endfor %}"
        )
        caps = detect_caps(tok)
        assert caps.uses_tool_responses is True

    def test_uses_tool_responses_false_by_default(self):
        """Standard template without tool_responses → uses_tool_responses=False."""
        tok = MagicMock()
        tok.chat_template = "{{ messages }}{% if tools %}{{ tools }}{% endif %}"
        caps = detect_caps(tok)
        assert caps.uses_tool_responses is False

    def test_uses_tool_responses_false_for_comment(self):
        """A Jinja comment mentioning tool_responses must not trigger the flag."""
        tok = MagicMock()
        tok.chat_template = (
            "{# This model does not support tool_responses #}{{ messages }}"
        )
        caps = detect_caps(tok)
        assert caps.uses_tool_responses is False

    def test_uses_tool_responses_defaults(self):
        caps = TemplateCaps()
        assert caps.uses_tool_responses is False

    def test_uses_tool_responses_bracket_notation(self):
        """Gemma 4 template uses message['tool_responses'] (bracket notation)."""
        tok = MagicMock()
        tok.chat_template = (
            "{% for msg in messages %}"
            "{% if msg['tool_responses'] %}{{ msg['tool_responses'] }}{% endif %}"
            "{% endfor %}"
        )
        caps = detect_caps(tok)
        assert caps.uses_tool_responses is True


class TestHandlesToolRole:
    def test_default_false(self):
        assert TemplateCaps().handles_tool_role is False

    def test_false_for_basic_template(self):
        tok = MagicMock()
        tok.chat_template = (
            "{% for m in messages %}{% if m['role'] == 'user' %}{{ m['content'] }}"
            "{% else %}{{ raise_exception('only user') }}{% endif %}{% endfor %}"
        )
        assert detect_caps(tok).handles_tool_role is False

    def test_true_when_tool_role_referenced(self):
        tok = MagicMock()
        tok.chat_template = (
            "{% if message['role'] == 'tool' %}{{ message['content'] }}{% endif %}"
        )
        assert detect_caps(tok).handles_tool_role is True

    def test_true_for_tool_responses_template(self):
        tok = MagicMock()
        tok.chat_template = "{{ message['tool_responses'] }}"
        assert detect_caps(tok).handles_tool_role is True

    def test_false_when_only_assistant_tool_calls_no_tool_role(self):
        # A template that iterates assistant `tool_calls` but has no
        # role=="tool" branch cannot render a tool-role message — it must be
        # detected as NOT handling the tool role (so tool turns get rewritten),
        # rather than trusted on the bare `tool_calls` substring.
        tok = MagicMock()
        tok.chat_template = (
            "{% for m in messages %}"
            "{% if m['role'] == 'assistant' and m.tool_calls %}{{ m.tool_calls }}"
            "{% endif %}{% endfor %}"
        )
        assert detect_caps(tok).handles_tool_role is False
