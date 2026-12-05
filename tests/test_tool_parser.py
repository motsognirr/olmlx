"""Tests for applerum.engine.tool_parser."""

import json

from applerum.engine.tool_parser import (
    _extract_think_blocks,
    _parse_json_call,
    _try_bare_json,
    _try_deepseek,
    _try_gemma4,
    _try_llama,
    _try_minimax,
    _try_mistral,
    _try_qwen,
    _try_xml_func,
    parse_model_output,
)


class TestParseJsonCall:
    def test_valid_call(self):
        data = {"name": "get_weather", "arguments": {"city": "Tokyo"}}
        result = _parse_json_call(data)
        assert result is not None
        assert result["type"] == "tool_use"
        assert result["name"] == "get_weather"
        assert result["input"] == {"city": "Tokyo"}
        assert result["id"].startswith("toolu_")

    def test_parameters_key(self):
        data = {"name": "search", "parameters": {"q": "test"}}
        result = _parse_json_call(data)
        assert result is not None
        assert result["input"] == {"q": "test"}

    def test_string_arguments(self):
        data = {"name": "func", "arguments": '{"key": "val"}'}
        result = _parse_json_call(data)
        assert result is not None
        assert result["input"] == {"key": "val"}

    def test_invalid_string_arguments(self):
        data = {"name": "func", "arguments": "not json"}
        result = _parse_json_call(data)
        assert result is None

    def test_no_name(self):
        data = {"arguments": {"x": 1}}
        result = _parse_json_call(data)
        assert result is None

    def test_empty_name(self):
        data = {"name": "", "arguments": {}}
        result = _parse_json_call(data)
        assert result is None

    def test_empty_arguments(self):
        data = {"name": "noop"}
        result = _parse_json_call(data)
        assert result is not None
        assert result["input"] == {}


class TestTryQwen:
    def test_single_tool_call(self):
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "NYC"}}</tool_call>'
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "NYC"}
        assert "_span" in tool_uses[0]

    def test_multiple_tool_calls(self):
        text = (
            '<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
            '<tool_call>{"name": "b", "arguments": {"y": 2}}</tool_call>'
        )
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 2
        assert tool_uses[0]["name"] == "a"
        assert tool_uses[1]["name"] == "b"

    def test_tool_call_with_surrounding_text(self):
        text = 'Let me help. <tool_call>{"name": "search", "arguments": {"q": "test"}}</tool_call> Done.'
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 1
        assert "Let me help." in remaining
        assert "Done." in remaining

    def test_xml_style_inside_tool_call(self):
        text = "<tool_call><function=get_weather><parameter=city>NYC</parameter></function></tool_call>"
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "NYC"}

    def test_no_tool_call(self):
        text = "Just a normal response."
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 0
        assert remaining == text

    def test_invalid_json_in_tool_call(self):
        text = "<tool_call>not json</tool_call>"
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 0  # can't parse as JSON or XML

    def test_empty_name_in_xml_style(self):
        text = (
            "<tool_call><function= ><parameter=x>1</parameter></function></tool_call>"
        )
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 0

    def test_multiple_xml_functions_in_one_tool_call(self):
        text = (
            "<tool_call>"
            "<function=read_file><parameter=path>a.py</parameter></function>"
            "<function=read_file><parameter=path>b.py</parameter></function>"
            "</tool_call>"
        )
        tool_uses, remaining = _try_qwen(text)
        assert len(tool_uses) == 2
        assert tool_uses[0]["name"] == "read_file"
        assert tool_uses[0]["input"] == {"path": "a.py"}
        assert tool_uses[1]["name"] == "read_file"
        assert tool_uses[1]["input"] == {"path": "b.py"}


class TestTryMistral:
    def test_single_tool_call(self):
        text = '[TOOL_CALLS] [{"name": "search", "arguments": {"q": "test"}}]'
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "search"

    def test_multiple_tool_calls(self):
        calls = [
            {"name": "a", "arguments": {"x": 1}},
            {"name": "b", "arguments": {"y": 2}},
        ]
        text = f"[TOOL_CALLS] {json.dumps(calls)}"
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 2

    def test_no_match(self):
        tool_uses, remaining = _try_mistral("normal text")
        assert len(tool_uses) == 0
        assert remaining == "normal text"

    def test_invalid_json(self):
        text = "[TOOL_CALLS] not json"
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 0

    def test_array_valued_arguments(self):
        """Issue #607: array-valued arguments must not truncate at the first ']'."""
        text = '[TOOL_CALLS] [{"name": "search", "arguments": {"tags": ["a", "b"]}}]'
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "search"
        assert tool_uses[0]["input"] == {"tags": ["a", "b"]}

    def test_bracket_inside_string_value(self):
        """Issue #607: a ']' inside a string value must not end the array."""
        text = '[TOOL_CALLS] [{"name": "bash", "arguments": {"cmd": "echo ]"}}]'
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"] == {"cmd": "echo ]"}

    def test_nested_arrays(self):
        text = (
            '[TOOL_CALLS] [{"name": "plot", "arguments": {"points": [[1, 2], [3, 4]]}}]'
        )
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"] == {"points": [[1, 2], [3, 4]]}

    def test_trailing_text_after_array(self):
        text = '[TOOL_CALLS] [{"name": "a", "arguments": {"x": [1, 2]}}] Done.'
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"] == {"x": [1, 2]}

    def test_unclosed_array(self):
        text = '[TOOL_CALLS] [{"name": "a", "arguments": {"x": [1, 2]}}'
        tool_uses, remaining = _try_mistral(text)
        assert len(tool_uses) == 0

    def test_array_args_via_parse_model_output(self):
        """Issue #607: the raw [TOOL_CALLS] markup must not leak into content."""
        text = '[TOOL_CALLS] [{"name": "search", "arguments": {"tags": ["a", "b"]}}]'
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "search"
        assert tools[0]["input"] == {"tags": ["a", "b"]}
        assert "[TOOL_CALLS]" not in visible


class TestTryLlama:
    def test_single_call(self):
        text = '<|python_tag|>{"name": "get_info", "parameters": {"id": 42}}<|eom_id|>'
        tool_uses, remaining = _try_llama(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_info"
        assert tool_uses[0]["input"] == {"id": 42}

    def test_no_eom_tag(self):
        text = '<|python_tag|>{"name": "func", "arguments": {"x": 1}}'
        tool_uses, remaining = _try_llama(text)
        assert len(tool_uses) == 1

    def test_no_match(self):
        tool_uses, remaining = _try_llama("normal text")
        assert len(tool_uses) == 0

    def test_call_followed_by_prose(self):
        """Issue #621: the JSON is not always terminal — trailing prose must
        not drop the call."""
        text = (
            '<|python_tag|>{"name": "f", "parameters": {"a": 1}}\n'
            "Let me know if you need anything else."
        )
        tool_uses, remaining = _try_llama(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "f"
        assert tool_uses[0]["input"] == {"a": 1}

    def test_brace_in_string_value_with_trailing_prose(self):
        text = (
            '<|python_tag|>{"name": "echo", "parameters": {"msg": "a } b"}} And done.'
        )
        tool_uses, remaining = _try_llama(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"] == {"msg": "a } b"}

    def test_prose_stripped_via_parse_model_output(self):
        text = (
            '<|python_tag|>{"name": "f", "parameters": {"a": 1}}<|eom_id|>\n'
            "Checking the result now."
        )
        _, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert "<|python_tag|>" not in visible
        assert "<|eom_id|>" not in visible
        assert "Checking the result now." in visible


class TestTryDeepseek:
    def test_single_call(self):
        text = (
            "<|tool_calls_begin|>"
            "<|tool_call_begin|>function\nget_weather\n"
            '{"city": "Berlin"}'
            "<|tool_call_end|>"
            "<|tool_calls_end|>"
        )
        tool_uses, remaining = _try_deepseek(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "Berlin"}

    def test_no_match(self):
        tool_uses, remaining = _try_deepseek("normal text")
        assert len(tool_uses) == 0

    def test_empty_args(self):
        text = (
            "<|tool_calls_begin|>"
            "<|tool_call_begin|>function\nlist_items\n"
            "<|tool_call_end|>"
            "<|tool_calls_end|>"
        )
        tool_uses, remaining = _try_deepseek(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"] == {}

    def test_official_v3_rendering(self):
        """Issue #621: the official DeepSeek V3/R1 template emits fullwidth-bar
        markers (U+FF5C / U+2581), a <tool_sep> between type and name, and
        arguments inside a ```json fence."""
        text = (
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
            "```json\n"
            '{"city": "Tokyo"}\n'
            "```<｜tool▁call▁end｜>"
            "<｜tool▁calls▁end｜>"
        )
        tool_uses, remaining = _try_deepseek(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "Tokyo"}

    def test_official_v3_rendering_multiple_calls(self):
        text = (
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n"
            "```json\n"
            '{"q": "cats"}\n'
            "```<｜tool▁call▁end｜>\n"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>fetch\n"
            "```json\n"
            '{"url": "http://x"}\n'
            "```<｜tool▁call▁end｜>"
            "<｜tool▁calls▁end｜>"
        )
        tool_uses, remaining = _try_deepseek(text)
        assert len(tool_uses) == 2
        assert tool_uses[0]["name"] == "search"
        assert tool_uses[0]["input"] == {"q": "cats"}
        assert tool_uses[1]["name"] == "fetch"
        assert tool_uses[1]["input"] == {"url": "http://x"}

    def test_v31_rendering_name_sep_args(self):
        """DeepSeek V3.1 renders name<tool_sep>args with no fence."""
        text = (
            "<｜tool▁calls▁begin｜>"
            '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Berlin"}'
            "<｜tool▁call▁end｜>"
            "<｜tool▁calls▁end｜>"
        )
        tool_uses, remaining = _try_deepseek(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "Berlin"}

    def test_official_rendering_via_parse_model_output(self):
        text = (
            "Let me check.\n"
            "<｜tool▁calls▁begin｜>"
            "<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
            "```json\n"
            '{"city": "Oslo"}\n'
            "```<｜tool▁call▁end｜>"
            "<｜tool▁calls▁end｜>"
        )
        _, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "get_weather"
        assert tools[0]["input"] == {"city": "Oslo"}
        assert "tool▁calls" not in visible
        assert "Let me check." in visible


class TestTryBareJson:
    def test_bare_json_at_start(self):
        text = '{"name": "func", "arguments": {"x": 1}}'
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "func"

    def test_bare_json_on_own_line(self):
        text = 'Some text\n{"name": "func", "arguments": {"x": 1}}'
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 1

    def test_no_match(self):
        tool_uses, remaining = _try_bare_json("just text")
        assert len(tool_uses) == 0

    def test_invalid_json(self):
        text = '{"name": "func", "arguments": {invalid}}'
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 0


class TestTryMinimax:
    def test_single_tool_call(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="get_weather">\n'
            '<parameter name="city">Tokyo</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "Tokyo"}
        assert tool_uses[0]["id"].startswith("toolu_")
        assert "_span" in tool_uses[0]

    def test_multiple_tool_call_blocks(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="read_file">\n'
            '<parameter name="path">a.py</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>\n"
            "<minimax:tool_call>\n"
            '<invoke name="read_file">\n'
            '<parameter name="path">b.py</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 2
        assert tool_uses[0]["input"] == {"path": "a.py"}
        assert tool_uses[1]["input"] == {"path": "b.py"}

    def test_multiple_invokes_in_one_block(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="foo"><parameter name="x">1</parameter></invoke>\n'
            '<invoke name="bar"><parameter name="y">2</parameter></invoke>\n'
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 2
        assert tool_uses[0]["name"] == "foo"
        assert tool_uses[1]["name"] == "bar"
        # Both share the same span (entire block)
        assert tool_uses[0]["_span"] == tool_uses[1]["_span"]

    def test_multiple_parameters(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="Agent">\n'
            '<parameter name="description">Explore codebase</parameter>\n'
            '<parameter name="prompt">Look at the code</parameter>\n'
            '<parameter name="subagent_type">Explore</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "Agent"
        assert tool_uses[0]["input"] == {
            "description": "Explore codebase",
            "prompt": "Look at the code",
            "subagent_type": "Explore",
        }

    def test_multiline_parameter_value(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="Agent">\n'
            '<parameter name="description">Explore</parameter>\n'
            '<parameter name="prompt">Explore the codebase:\n'
            "1. Architecture\n"
            "2. Design patterns\n"
            "3. Code quality</parameter>\n"
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 1
        assert "1. Architecture" in tool_uses[0]["input"]["prompt"]
        assert "3. Code quality" in tool_uses[0]["input"]["prompt"]

    def test_with_surrounding_text(self):
        text = (
            "I'll explore the codebase.\n"
            "<minimax:tool_call>\n"
            '<invoke name="Agent">\n'
            '<parameter name="description">Explore</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>\n"
            "Let me know if you need more."
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 1
        assert "I'll explore the codebase." in remaining
        assert "Let me know if you need more." in remaining

    def test_no_match(self):
        tool_uses, remaining = _try_minimax("just normal text")
        assert len(tool_uses) == 0
        assert remaining == "just normal text"

    def test_empty_name_skipped(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="">\n'
            '<parameter name="x">1</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 0

    def test_invoke_with_extra_attributes(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="foo" type="function">\n'
            '<parameter name="x">1</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "foo"
        assert tool_uses[0]["input"] == {"x": 1}

    def test_json_parameter_value_parsed(self):
        text = (
            "<minimax:tool_call>\n"
            '<invoke name="search">\n'
            '<parameter name="limit">10</parameter>\n'
            '<parameter name="verbose">true</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        tool_uses, remaining = _try_minimax(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"]["limit"] == 10
        assert tool_uses[0]["input"]["verbose"] is True

    def test_via_parse_model_output(self):
        text = (
            "<think>Let me check</think>"
            "<minimax:tool_call>\n"
            '<invoke name="get_weather">\n'
            '<parameter name="city">Berlin</parameter>\n'
            "</invoke>\n"
            "</minimax:tool_call>"
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert thinking == "Let me check"
        assert len(tools) == 1
        assert tools[0]["name"] == "get_weather"
        assert tools[0]["input"] == {"city": "Berlin"}
        assert "_span" not in tools[0]
        assert "<minimax:tool_call>" not in visible


class TestGlmToolCall:
    """GLM-4.5/4.6 native format: <tool_call>name\\n<arg_key>k</arg_key><arg_value>v</arg_value>."""

    def test_glm_string_args_via_try_qwen(self):
        text = (
            "<tool_call>task\n"
            "<arg_key>description</arg_key>\n"
            "<arg_value>Explore repository structure</arg_value>\n"
            "<arg_key>subagent_type</arg_key>\n"
            "<arg_value>explore</arg_value>\n"
            "</tool_call>"
        )
        tool_uses, _ = _try_qwen(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "task"
        assert tool_uses[0]["input"] == {
            "description": "Explore repository structure",
            "subagent_type": "explore",
        }
        assert "_span" in tool_uses[0]

    def test_glm_non_string_values_json_coerced(self):
        # Per GLM template: string values are raw, non-string values are tojson-encoded.
        text = (
            "<tool_call>search\n"
            "<arg_key>query</arg_key>\n"
            "<arg_value>find files</arg_value>\n"
            "<arg_key>limit</arg_key>\n"
            "<arg_value>10</arg_value>\n"
            "<arg_key>recursive</arg_key>\n"
            "<arg_value>true</arg_value>\n"
            "<arg_key>tags</arg_key>\n"
            '<arg_value>["a", "b"]</arg_value>\n'
            "</tool_call>"
        )
        tool_uses, _ = _try_qwen(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"] == {
            "query": "find files",
            "limit": 10,
            "recursive": True,
            "tags": ["a", "b"],
        }

    def test_glm_stray_close_tag_not_hijacked(self):
        # A block containing a stray "</arg_value>" but no real arg pairs must
        # NOT be parsed as a GLM call (detection requires both tag types), so it
        # falls through to the "unparseable block" path instead of producing a
        # tool with a garbage name that halts the parser chain.
        text = "<tool_call>Status: </arg_value> done</tool_call>"
        tool_uses, _ = _try_qwen(text)
        assert tool_uses == []

    def test_glm_zero_arg_call(self):
        # GLM renders a no-argument call as just the bare name, e.g.
        # "<tool_call>ls\n</tool_call>". It must parse as a zero-arg tool call
        # rather than being dropped.
        text = "<tool_call>ls\n</tool_call>"
        tool_uses, _ = _try_qwen(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "ls"
        assert tool_uses[0]["input"] == {}
        assert "_span" in tool_uses[0]

    def test_glm_bare_identifier_body_parsed(self):
        # A bare single-identifier body is a valid GLM zero-arg call.
        text = "<tool_call>list_models</tool_call>"
        tool_uses, _ = _try_qwen(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "list_models"
        assert tool_uses[0]["input"] == {}

    def test_glm_json_literal_body_not_parsed(self):
        # A JSON literal (true/false/null) matches the identifier pattern but is
        # not a real tool name — it must not become a zero-arg call.
        for literal in ("true", "false", "null"):
            text = f"<tool_call>{literal}</tool_call>"
            tool_uses, _ = _try_qwen(text)
            assert tool_uses == [], literal

    def test_glm_prose_body_not_parsed(self):
        # A non-identifier body (contains spaces) is prose, not a tool name, and
        # must NOT be parsed — preserves the <tool_call>GARBAGE</tool_call>
        # contract for anything that isn't a bare identifier.
        text = "<tool_call>Let me check the files</tool_call>"
        tool_uses, _ = _try_qwen(text)
        assert tool_uses == []

    def test_glm_via_parse_model_output(self):
        text = (
            "I'll explore the repo.\n"
            "<tool_call>task\n"
            "<arg_key>description</arg_key>\n"
            "<arg_value>Explore repo</arg_value>\n"
            "</tool_call>"
        )
        _, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "task"
        assert tools[0]["input"] == {"description": "Explore repo"}
        assert "<tool_call>" not in visible
        assert "_span" not in tools[0]


class TestTryXmlFunc:
    def test_single_tool_call(self):
        text = "<function=get_weather><parameter=city>NYC</parameter></function>"
        tool_uses, remaining = _try_xml_func(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "NYC"}
        assert "_span" in tool_uses[0]

    def test_multiple_tool_calls(self):
        text = (
            "<function=read_file><parameter=path>/tmp/a.txt</parameter></function>"
            "<function=read_file><parameter=path>/tmp/b.txt</parameter></function>"
        )
        tool_uses, remaining = _try_xml_func(text)
        assert len(tool_uses) == 2
        assert tool_uses[0]["input"] == {"path": "/tmp/a.txt"}
        assert tool_uses[1]["input"] == {"path": "/tmp/b.txt"}

    def test_multiline_parameter_value(self):
        file_content = "def hello():\n    print('hello')\n    return True"
        text = (
            f"<function=write_file>"
            f"<parameter=path>/tmp/hello.py</parameter>"
            f"<parameter=content>{file_content}</parameter>"
            f"</function>"
        )
        tool_uses, remaining = _try_xml_func(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "write_file"
        assert tool_uses[0]["input"]["path"] == "/tmp/hello.py"
        assert tool_uses[0]["input"]["content"] == file_content

    def test_json_parameter_value(self):
        text = "<function=search><parameter=query>test</parameter><parameter=limit>10</parameter></function>"
        tool_uses, remaining = _try_xml_func(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"]["query"] == "test"
        assert tool_uses[0]["input"]["limit"] == 10  # parsed as JSON int

    def test_empty_name_skipped(self):
        text = "<function= ><parameter=x>1</parameter></function>"
        tool_uses, remaining = _try_xml_func(text)
        assert len(tool_uses) == 0

    def test_no_match(self):
        tool_uses, remaining = _try_xml_func("just normal text")
        assert len(tool_uses) == 0
        assert remaining == "just normal text"

    def test_span_tracking(self):
        text = "Before <function=f><parameter=x>1</parameter></function> After"
        tool_uses, remaining = _try_xml_func(text)
        assert len(tool_uses) == 1
        # Parsers no longer strip text; they track spans for parse_model_output
        start, end = tool_uses[0]["_span"]
        assert text[start:end] == "<function=f><parameter=x>1</parameter></function>"

    def test_closing_tag_in_param_value_truncates(self):
        """Known limitation: </parameter> in a parameter value causes truncation.

        The lazy regex (.*?) stops at the first </parameter>, so content
        containing this substring is silently truncated. A proper fix would
        require a state-machine parser. This test documents the current behavior.
        """
        text = (
            "<function=write_file>"
            "<parameter=content>x = '</parameter> still here'</parameter>"
            "</function>"
        )
        tool_uses, remaining = _try_xml_func(text)
        assert len(tool_uses) == 1
        # Value is truncated at the first </parameter>
        assert tool_uses[0]["input"]["content"] == "x = '"

    def test_matches_in_prose(self):
        """Known limitation: <function=Name> in prose is matched as a tool call.

        _FUNC_TAG_RE is intentionally broad — the format only appears in model
        output when tools are enabled, and models using this format emit it as
        actual tool calls, not in explanatory prose. If false positives become
        an issue, the regex could be anchored to line boundaries.
        """
        text = "You can call <function=get_weather><parameter=city>NYC</parameter></function> like this."
        tool_uses, _ = _try_xml_func(text)
        # Currently matches — this is accepted behavior
        assert len(tool_uses) == 1


class TestParseModelOutputXmlFunc:
    def test_does_not_corrupt_orphaned_tool_call_wrappers(self):
        """When text mixes an unparseable <tool_call>GARBAGE</tool_call> block
        with a standalone <function> block, only the standalone block is removed.

        Verified via parse_model_output because parsers no longer strip text —
        they annotate spans for parse_model_output to handle.
        """
        # Body has spaces, so it is not a bare identifier / zero-arg call.
        text = "<tool_call>not a tool</tool_call><function=my_tool><parameter=x>1</parameter></function>"
        _, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "my_tool"
        # The orphaned <tool_call> skeleton must remain in visible text
        assert "<tool_call>not a tool</tool_call>" in visible
        # The <function> tag must be stripped
        assert "<function=" not in visible

    def test_standalone_xml_func_via_parse_model_output(self):
        text = "<function=get_weather><parameter=city>Tokyo</parameter></function>"
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "get_weather"
        assert tools[0]["input"] == {"city": "Tokyo"}
        assert "_span" not in tools[0]  # internal field must be cleaned up
        assert visible == ""

    def test_surrounding_text_preserved(self):
        text = (
            "I'll read the file for you.\n"
            "<function=read_file><parameter=path>/tmp/test.py</parameter></function>\n"
            "Let me know if you need more."
        )
        _, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "read_file"
        assert "I'll read the file for you." in visible
        assert "Let me know if you need more." in visible
        assert "<function=" not in visible

    def test_thinking_with_standalone_xml_func(self):
        text = (
            "<think>Let me check the weather</think>"
            "<function=get_weather><parameter=city>Berlin</parameter></function>"
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert thinking == "Let me check the weather"
        assert len(tools) == 1
        assert tools[0]["name"] == "get_weather"


class TestBareJsonMultiline:
    def test_bare_json_multiline(self):
        text = (
            '{\n  "name": "get_weather",\n  "arguments": {\n    "city": "NYC"\n  }\n}'
        )
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["name"] == "get_weather"
        assert tool_uses[0]["input"] == {"city": "NYC"}

    def test_bare_json_deeply_nested(self):
        text = '{"name": "create", "arguments": {"config": {"nested": {"deep": true}}}}'
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"]["config"]["nested"]["deep"] is True

    def test_bare_json_braces_in_string_values(self):
        text = '{"name": "echo", "arguments": {"msg": "a { b } c"}}'
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 1
        assert tool_uses[0]["input"]["msg"] == "a { b } c"

    def test_bare_json_multiple_multiline(self):
        text = (
            '{\n  "name": "a",\n  "arguments": {"x": 1}\n}\n'
            '{\n  "name": "b",\n  "arguments": {"y": 2}\n}'
        )
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 2
        assert tool_uses[0]["name"] == "a"
        assert tool_uses[1]["name"] == "b"

    def test_bare_json_unclosed_brace(self):
        text = '{"name": "func", "arguments": {"x": 1}'
        tool_uses, remaining = _try_bare_json(text)
        assert len(tool_uses) == 0


class TestParseModelOutput:
    def test_plain_text(self):
        thinking, visible, tools = parse_model_output("Hello world", has_tools=False)
        assert thinking == ""
        assert visible == "Hello world"
        assert tools == []

    def test_thinking_block(self):
        text = "<think>Let me reason about this...</think>The answer is 42."
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == "Let me reason about this..."
        assert visible == "The answer is 42."
        assert tools == []

    def test_multiple_thinking_blocks(self):
        text = "<think>First thought</think>Middle<think>Second thought</think>End"
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert "First thought" in thinking
        assert "Second thought" in thinking
        assert "End" in visible

    def test_thinking_with_less_than_inside(self):
        """Issue #621: a '<' inside thinking (code/comparison/HTML) must not
        break extraction — the tags must not leak into visible text."""
        text = "<think>if a < b: return early</think>The answer is 5."
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == "if a < b: return early"
        assert visible == "The answer is 5."
        assert "<think>" not in visible
        assert "</think>" not in visible

    def test_thinking_with_less_than_expected_true(self):
        """Issue #621: with thinking_expected=True a literal <think> must not
        leak into the thinking channel when thinking contains '<'."""
        text = "<think>if a < b: return early</think>The answer is 5."
        thinking, visible, tools = parse_model_output(
            text, has_tools=False, thinking_expected=True
        )
        assert thinking == "if a < b: return early"
        assert "<think>" not in thinking
        assert visible == "The answer is 5."

    def test_multiple_thinking_blocks_with_less_than(self):
        """Issue #621: the fix uses a non-greedy (.*?), so multiple <think>
        blocks each containing '<' still split correctly (no greedy merge)."""
        text = "<think>a < b</think>Middle<think>c < d</think>End"
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == "a < b\nc < d"
        assert "Middle" in visible
        assert "End" in visible
        assert "<think>" not in visible

    def test_thinking_inner_near_miss_close_tag(self):
        """The linear scan must match the close tag literally: a near-miss like
        </thinkable> inside the block (plus '<' and newlines) must not be
        mistaken for the real </think> closer."""
        text = "<think>note: </thinkable> and x < y\nz < w</think>Result."
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == "note: </thinkable> and x < y\nz < w"
        assert visible == "Result."

    def test_tool_call_with_thinking(self):
        text = (
            "<think>I need to search</think>"
            '<tool_call>{"name": "search", "arguments": {"q": "test"}}</tool_call>'
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert thinking == "I need to search"
        assert len(tools) == 1
        assert tools[0]["name"] == "search"

    def test_thinking_without_opening_tag(self):
        """When the chat template opens <think> in the prompt, generated text
        starts mid-think with only a closing </think> tag.  The orphan
        heuristic is opt-in (issue #307 review): callers that know thinking
        is active pass `thinking_expected=True`."""
        text = "reasoning about the problem\n</think>\nThe answer is 42."
        thinking, visible, tools = parse_model_output(
            text, has_tools=False, thinking_expected=True
        )
        assert "reasoning about the problem" in thinking
        assert "<think>" not in visible
        assert "</think>" not in visible
        assert "The answer is 42." in visible

    def test_thinking_without_opening_tag_with_tool_call(self):
        """Orphaned </think> followed by a tool call."""
        text = (
            "I should search for this\n</think>\n"
            '<tool_call>\n{"name": "search", "arguments": {"q": "test"}}\n</tool_call>'
        )
        thinking, visible, tools = parse_model_output(
            text, has_tools=True, thinking_expected=True
        )
        assert "I should search" in thinking
        assert len(tools) == 1
        assert tools[0]["name"] == "search"

    def test_thinking_expected_false_preserves_literal_close_think(self):
        """Issue #307 review round 11: a non-thinking caller (the new
        default) must not have its prefix stripped by the orphan
        heuristic when the model mentions the literal `</think>` token."""
        text = "Use </think> to close the thought block."
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == ""
        assert visible == text
        assert tools == []

    def test_no_tool_parsing_when_has_tools_false(self):
        text = '<tool_call>{"name": "search", "arguments": {"q": "test"}}</tool_call>'
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert len(tools) == 0
        assert "<tool_call>" in visible

    def test_unknown_tool_names_not_filtered(self):
        """Unknown tool names should be returned as-is, not filtered out."""
        text = (
            '<tool_call>{"name": "search", "arguments": {"q": "test"}}</tool_call>'
            '<tool_call>{"name": "TodoWrite", "arguments": {"todos": []}}</tool_call>'
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 2
        assert tools[0]["name"] == "search"
        assert tools[1]["name"] == "TodoWrite"

    def test_qwen_format_priority(self):
        """Qwen format should be tried first and win."""
        text = '<tool_call>{"name": "func_a", "arguments": {"x": 1}}</tool_call>'
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "func_a"

    def test_empty_text(self):
        thinking, visible, tools = parse_model_output("", has_tools=False)
        assert thinking == ""
        assert visible == ""
        assert tools == []

    def test_gemma4_channel_thinking(self):
        """Gemma4 uses <|channel>thought\\n...<channel|> for thinking blocks."""
        text = "<|channel>thought\nLet me think about this.\n<channel|>Hello!"
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == "Let me think about this."
        assert visible == "Hello!"
        assert tools == []

    def test_gemma4_empty_thought_channel(self):
        """Gemma4 empty thought channel (enable_thinking=False)."""
        text = "<|channel>thought\n<channel|>Hello! How can I help?"
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == ""
        assert visible == "Hello! How can I help?"
        assert tools == []

    def test_gemma4_channel_with_tool_call(self):
        """Gemma4 thinking channel followed by tool call."""
        text = (
            "<|channel>thought\nI should search.\n<channel|>"
            '<tool_call>{"name": "search", "arguments": {"q": "test"}}</tool_call>'
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert thinking == "I should search."
        assert len(tools) == 1
        assert tools[0]["name"] == "search"

    def test_gemma4_tool_call(self):
        """Parse gemma4 <|tool_call>call:Name{...}<tool_call|> format."""
        text = (
            "<|channel>thought\nI should search.\n<channel|>"
            '<|tool_call>call:Grep{pattern:<|"|>EXPERIMENTAL<|"|>}<tool_call|>'
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert thinking == "I should search."
        assert len(tools) == 1
        assert tools[0]["name"] == "Grep"
        assert tools[0]["input"] == {"pattern": "EXPERIMENTAL"}

    def test_gemma4_tool_call_multiple_params(self):
        text = '<|tool_call>call:Read{path:<|"|>/tmp/foo.txt<|"|>,offset:<|"|>10<|"|>}<tool_call|>'
        _, _, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "Read"
        assert tools[0]["input"]["path"] == "/tmp/foo.txt"

    def test_gemma4_tool_call_nested_object(self):
        """Nested object args must not lose inner closing braces (rstrip bug)."""
        text = '<|tool_call>call:Func{data:{nested:<|"|>val<|"|>}}<tool_call|>'
        _, _, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "Func"
        assert tools[0]["input"]["data"] == {"nested": "val"}

    def test_whitespace_stripping(self):
        thinking, visible, tools = parse_model_output("  hello  ", has_tools=False)
        assert visible == "hello"


class TestGemma4:
    def test_basic_tool_call(self):
        text = '<|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>}<tool_call|>'
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["name"] == "get_weather"
        assert tools[0]["input"] == {"location": "Tokyo"}

    def test_multiple_params(self):
        text = '<|tool_call>call:search{query:<|"|>cats<|"|>,limit:10}<tool_call|>'
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["name"] == "search"
        assert tools[0]["input"]["query"] == "cats"
        assert tools[0]["input"]["limit"] == 10

    def test_no_params(self):
        text = "<|tool_call>call:get_time{}<tool_call|>"
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["name"] == "get_time"
        assert tools[0]["input"] == {}

    def test_nested_object(self):
        text = '<|tool_call>call:create{data:{name:<|"|>test<|"|>,count:5}}<tool_call|>'
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["name"] == "create"
        assert tools[0]["input"]["data"] == {"name": "test", "count": 5}

    def test_multiple_tool_calls(self):
        text = (
            '<|tool_call>call:func_a{x:<|"|>1<|"|>}<tool_call|>'
            '<|tool_call>call:func_b{y:<|"|>2<|"|>}<tool_call|>'
        )
        tools, _ = _try_gemma4(text)
        assert len(tools) == 2
        assert tools[0]["name"] == "func_a"
        assert tools[1]["name"] == "func_b"

    def test_not_call_prefix_skipped(self):
        text = "<|tool_call>response:func{}<tool_call|>"
        tools, _ = _try_gemma4(text)
        assert len(tools) == 0

    def test_boolean_values(self):
        text = "<|tool_call>call:toggle{enabled:true}<tool_call|>"
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["input"]["enabled"] is True

    def test_inner_quotes_stripped(self):
        """Values with unescaped inner quotes must not carry outer delimiters."""
        text = '<|tool_call>call:Bash{command:<|"|>find . -name "*.py" | wc -l<|"|>}<tool_call|>'
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["input"]["command"] == 'find . -name "*.py" | wc -l'

    def test_inner_quotes_with_multiple_params(self):
        """Unescaped inner quotes in a multi-parameter call must not break splitting."""
        text = '<|tool_call>call:Bash{command:<|"|>a "b" c<|"|>,limit:5}<tool_call|>'
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["input"]["command"] == 'a "b" c'
        assert tools[0]["input"]["limit"] == 5

    def test_array_parameter(self):
        """Array-valued parameters like ids:[1,2,3] parse correctly."""
        text = "<|tool_call>call:func{ids:[1,2,3]}<tool_call|>"
        tools, _ = _try_gemma4(text)
        assert len(tools) == 1
        assert tools[0]["name"] == "func"
        assert tools[0]["input"]["ids"] == [1, 2, 3]


class TestGemma4Thinking:
    # Note: basic channel thinking is tested in TestParseModelOutput.test_gemma4_channel_thinking

    def test_gemma4_thinking_with_tool_call(self):
        text = (
            "<|channel>thought\nLet me search<channel|>"
            '<|tool_call>call:search{q:<|"|>test<|"|>}<tool_call|>'
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert "Let me search" in thinking
        assert len(tools) == 1
        assert tools[0]["name"] == "search"
        assert visible == ""

    def test_gemma4_thinking_priority(self):
        """Gemma4 format is tried first in parse_model_output."""
        text = '<|tool_call>call:func{x:<|"|>1<|"|>}<tool_call|>'
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "func"


class TestTruncatedThinking:
    def test_unclosed_think_opener_classifies_as_thinking(self):
        """max_tokens hits mid-reasoning: raw <think> must not leak into content."""
        text = '<think>\nOkay, the user said "Say hi." I need to respond'
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert "Okay, the user" in thinking
        assert "<think>" not in visible
        assert visible == ""

    def test_unclosed_think_with_prior_content(self):
        """Non-thinking preamble before the opener survives; partial thinking is
        classified as thinking."""
        text = "Sure! <think>Let me reason about"
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert "Let me reason" in thinking
        assert visible.strip() == "Sure!"

    def test_complete_pair_still_works(self):
        """Regression guard: complete pairs still extracted correctly."""
        text = "<think>reasoning</think>The answer is 42."
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert thinking == "reasoning"
        assert visible == "The answer is 42."

    def test_truncated_gemma4_block_classifies_as_thinking(self):
        """Gemma4 opener without closer must not silently drop partial content."""
        text = "<|channel>thought\nThis is partial reasoning without a close tag"
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert "partial reasoning" in thinking
        assert "<|channel>" not in visible


class TestGptOssCommentaryChannel:
    """Issue #621 item 4: recipient-less Harmony commentary is user-visible
    preamble, not a tool call; dotted/hyphenated tool names must resolve."""

    def test_recipient_less_commentary_visible_no_tools(self):
        """With has_tools=False, a recipient-less commentary block must go to
        visible text, not vanish from all channels."""
        text = (
            "<|start|>assistant<|channel|>commentary<|message|>"
            "I will now update the files."
            "<|end|>"
        )
        thinking, visible, tools = parse_model_output(text, has_tools=False)
        assert visible == "I will now update the files."
        assert thinking == ""
        assert tools == []

    def test_recipient_less_commentary_visible_with_tools(self):
        """With has_tools=True, a commentary block lacking a to=functions.
        header must NOT become a bogus 'unknown' tool call — it is visible."""
        text = (
            "<|start|>assistant<|channel|>commentary<|message|>"
            "I will now update the files."
            "<|end|>"
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert visible == "I will now update the files."
        assert tools == []

    def test_recipient_less_commentary_then_final(self):
        """Recipient-less commentary preamble coexists with a final block."""
        text = (
            "<|start|>assistant<|channel|>commentary<|message|>"
            "Let me start."
            "<|end|>"
            "<|start|>assistant<|channel|>final<|message|>"
            "Done."
            "<|end|>"
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert "Let me start." in visible
        assert "Done." in visible
        assert tools == []

    def test_dotted_hyphenated_tool_name(self):
        """to=functions.NAME must accept dotted/hyphenated names (not just \\w+)."""
        text = (
            "<|start|>assistant<|channel|>commentary to=functions.my.tool-name<|message|>"
            '{"x": 1}'
            "<|call|>"
        )
        thinking, visible, tools = parse_model_output(text, has_tools=True)
        assert len(tools) == 1
        assert tools[0]["name"] == "my.tool-name"
        assert tools[0]["input"] == {"x": 1}


class TestExtractThinkBlocks:
    """Issue #621 / CodeQL py/polynomial-redos: the <think> extractor is a
    linear, non-backtracking index scan (no regex)."""

    def test_single_block_with_less_than_and_newlines(self):
        text = "<think>x < y\nif a <b then</think>Result."
        cleaned, blocks = _extract_think_blocks(text)
        assert blocks == ["x < y\nif a <b then"]
        assert cleaned == "Result."

    def test_multiple_blocks_split_linearly(self):
        text = "<think>a < b</think>mid<think>c < d</think>end"
        cleaned, blocks = _extract_think_blocks(text)
        assert blocks == ["a < b", "c < d"]
        assert cleaned == "midend"

    def test_near_miss_close_tag_not_matched(self):
        text = "<think>see </thinkable> here</think>tail"
        cleaned, blocks = _extract_think_blocks(text)
        assert blocks == ["see </thinkable> here"]
        assert cleaned == "tail"

    def test_unclosed_opener_text_preserved(self):
        """No matching </think>: the remainder (including <think>) is left
        untouched — the old regex simply didn't match, so downstream orphan/
        truncated handlers still see it."""
        text = "before <think>partial with < and\nnewline, no close"
        cleaned, blocks = _extract_think_blocks(text)
        assert cleaned == text
        assert blocks == []

    def test_no_think_tag_passthrough(self):
        text = "just a plain answer with < and > chars"
        cleaned, blocks = _extract_think_blocks(text)
        assert cleaned == text
        assert blocks == []

    def test_complete_block_before_unclosed_opener(self):
        """A complete block is extracted; a trailing unclosed opener and its
        text are preserved for the downstream truncated-thinking handler."""
        text = "<think>done</think>visible <think>partial no close"
        cleaned, blocks = _extract_think_blocks(text)
        assert blocks == ["done"]
        assert cleaned == "visible <think>partial no close"


def _gcml(*invokes: str) -> str:
    return "<｜GCML｜tool_calls>\n" + "\n".join(invokes) + "\n</｜GCML｜tool_calls>"


def _gcml_invoke(name: str, *params: str) -> str:
    body = "".join(p + "\n" for p in params)
    return f'<｜GCML｜invoke name="{name}">\n{body}</｜GCML｜invoke>'


def _gcml_param(name: str, value: str, string: bool) -> str:
    flag = "true" if string else "false"
    return (
        f'<｜GCML｜parameter name="{name}" string="{flag}">{value}</｜GCML｜parameter>'
    )


class TestTryGcml:
    """GigaChat 4: <｜GCML｜tool_calls> with typed <｜GCML｜parameter> values."""

    def test_string_and_json_parameters(self):
        text = _gcml(
            _gcml_invoke(
                "read_file",
                _gcml_param("path", "/tmp/a.txt", True),
                _gcml_param("limit", "20", False),
                _gcml_param("opts", '{"follow": true}', False),
            )
        )
        thinking, visible, tool_uses = parse_model_output(text, has_tools=True)
        assert visible == ""
        assert [(t["name"], t["input"]) for t in tool_uses] == [
            (
                "read_file",
                {"path": "/tmp/a.txt", "limit": 20, "opts": {"follow": True}},
            )
        ]

    def test_string_parameter_is_never_json_decoded(self):
        # string="true" marks the value as text even when it looks like JSON.
        text = _gcml(
            _gcml_invoke(
                "write",
                _gcml_param("content", "123", True),
                _gcml_param("flag", "true", True),
                _gcml_param("body", '{"a": 1}', True),
            )
        )
        _, _, tool_uses = parse_model_output(text, has_tools=True)
        assert tool_uses[0]["input"] == {
            "content": "123",
            "flag": "true",
            "body": '{"a": 1}',
        }

    def test_string_parameter_keeps_whitespace_and_newlines(self):
        code = "def f():\n    return 1\n"
        text = _gcml(_gcml_invoke("write", _gcml_param("content", code, True)))
        _, _, tool_uses = parse_model_output(text, has_tools=True)
        assert tool_uses[0]["input"] == {"content": code}

    def test_parallel_calls_and_surrounding_text(self):
        text = "Let me check both.\n\n" + _gcml(
            _gcml_invoke("a", _gcml_param("x", "1", False)),
            _gcml_invoke("b"),
        )
        _, visible, tool_uses = parse_model_output(text, has_tools=True)
        assert visible == "Let me check both."
        assert [(t["name"], t["input"]) for t in tool_uses] == [
            ("a", {"x": 1}),
            ("b", {}),
        ]

    def test_block_cut_off_before_its_closing_tag(self):
        # Generation can stop at the last </invoke> (max_tokens, or EOS
        # emitted in place of the closing tag).
        text = "<｜GCML｜tool_calls>\n" + _gcml_invoke(
            "a", _gcml_param("x", "hi", True)
        )
        _, visible, tool_uses = parse_model_output(text, has_tools=True)
        assert visible == ""
        assert [(t["name"], t["input"]) for t in tool_uses] == [("a", {"x": "hi"})]

    def test_text_after_an_unterminated_block_is_kept(self):
        # Only the block up to its last complete invoke is a tool call.
        text = (
            "<｜GCML｜tool_calls>\n"
            + _gcml_invoke("a", _gcml_param("x", "hi", True))
            + "\n\nAnd then some prose."
        )
        _, visible, tool_uses = parse_model_output(text, has_tools=True)
        assert [t["name"] for t in tool_uses] == ["a"]
        assert visible == "And then some prose."

    def test_many_unclosed_openers_parse_in_linear_time(self):
        # A regex ``<open>(.*?)<close>`` rescans to the end from every
        # opener; 20k unclosed ones took minutes that way.
        import time

        opener = '<｜GCML｜invoke name="a">\n<｜GCML｜parameter name="x" string="true">'
        text = "<｜GCML｜tool_calls>\n" + opener * 20000
        start = time.perf_counter()
        _, _, tool_uses = parse_model_output(text, has_tools=True)
        assert tool_uses == []
        assert time.perf_counter() - start < 2.0

    def test_invoke_missing_its_closing_tag_does_not_take_the_next_calls_params(
        self,
    ):
        # Pairing "a" with the next </invoke> would give it b's parameter
        # and lose "b". The malformed call is dropped instead.
        text = (
            "<｜GCML｜tool_calls>\n"
            '<｜GCML｜invoke name="a">\n'
            + _gcml_param("x", "1", False)
            + "\n"
            + _gcml_invoke("b", _gcml_param("y", "2", False))
            + "\n</｜GCML｜tool_calls>"
        )
        _, _, tool_uses = parse_model_output(text, has_tools=True)
        assert [(t["name"], t["input"]) for t in tool_uses] == [("b", {"y": 2})]

    def test_invoke_cut_off_mid_call_is_dropped(self):
        text = (
            '<｜GCML｜tool_calls>\n<｜GCML｜invoke name="a">\n'
            '<｜GCML｜parameter name="x" string="true">hal'
        )
        _, _, tool_uses = parse_model_output(text, has_tools=True)
        assert tool_uses == []

    def test_malformed_json_parameter_falls_back_to_text(self):
        text = _gcml(_gcml_invoke("a", _gcml_param("x", "{not json", False)))
        _, _, tool_uses = parse_model_output(text, has_tools=True)
        assert tool_uses[0]["input"] == {"x": "{not json"}

    def test_thinking_before_the_call_is_split_off(self):
        text = "need the file</think>\n\n" + _gcml(_gcml_invoke("a"))
        thinking, visible, tool_uses = parse_model_output(
            text, has_tools=True, thinking_expected=True
        )
        assert thinking == "need the file"
        assert visible == ""
        assert [t["name"] for t in tool_uses] == ["a"]

    def test_not_parsed_without_tools(self):
        text = _gcml(_gcml_invoke("a"))
        _, visible, tool_uses = parse_model_output(text, has_tools=False)
        assert tool_uses == []
        assert "GCML" in visible
