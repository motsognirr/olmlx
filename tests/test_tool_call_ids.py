"""Templates that validate tool-call ids (GigaChat 4).

GigaChat 4's template pairs tool results with calls by id and
``raise_exception``s on anything inconsistent: a call without an id beside
one with, duplicate ids, a result whose id matches no call, calls with ids
and no results. Clients are rarely that tidy (the Ollama API has no ids at
all, and applerum's own normalisation fills a missing id with ``""``), so applerum
probes the template for the check and, where a tool round's ids don't line
up, drops them from that round: the template then pairs by position.
"""

import pytest

from applerum.engine.chat_templating import (
    ChatTemplateRejectedError,
    _apply_chat_template,
    _normalize_tool_calls_in_messages,
    _reconcile_tool_call_ids,
)
from applerum.engine.template_caps import detect_caps

# The id checks of the real GigaChat 4 chat_template.jinja, trimmed.
STRICT_ID_TEMPLATE = """
{%- set ns = namespace(skip=0, names=[]) -%}
{%- for message in messages -%}
{%- if ns.skip > 0 -%}{%- set ns.skip = ns.skip - 1 -%}{%- continue -%}{%- endif -%}
{%- if message.role == 'tool' -%}
    {%- set run = namespace(messages=[]) -%}
    {%- for k in range(loop.index0, messages | length) -%}
        {%- if messages[k].role != 'tool' -%}{%- break -%}{%- endif -%}
        {%- set run.messages = run.messages + [messages[k]] -%}
    {%- endfor -%}
    {%- set ns.skip = (run.messages | length) - 1 -%}
    {%- set calls = messages[loop.index0 - 1].tool_calls -%}
    {%- set ids = namespace(pairs=[], enabled=false) -%}
    {%- for reply in run.messages -%}
        {%- set id = reply.get('tool_call_id') -%}
        {%- set ids.enabled = ids.enabled or id is not none -%}
        {%- set ids.pairs = ids.pairs + [(id, reply)] -%}
    {%- endfor -%}
    {%- if ids.enabled or calls[0].get('id') is not none -%}
        {%- set by_id = dict(ids.pairs) -%}
        {%- if none in by_id or by_id | length != run.messages | length or calls | length != by_id | length -%}
            {{- raise_exception('v5.1: missing, duplicate or partial tool result IDs') -}}
        {%- endif -%}
        {%- set run.messages = [] -%}
        {%- for call in calls -%}
            {%- if call.get('id') not in by_id -%}
                {{- raise_exception('v5.1: tool_call_id does not match preceding calls') -}}
            {%- endif -%}
            {%- set run.messages = run.messages + [by_id[call.id]] -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if (run.messages | length) != (ns.names | length) -%}
        {{- raise_exception('FR items count mismatch') -}}
    {%- endif -%}
    {{- 'results[' -}}
    {%- for reply in run.messages -%}{{- ns.names[loop.index0] ~ '=' ~ reply.content ~ ';' -}}{%- endfor -%}
    {{- ']' -}}
{%- elif message.role == 'assistant' and message.tool_calls -%}
    {%- if message.tool_calls[0].get('id') is not none and not loop.last and loop.nextitem.role != 'tool' -%}
        {{- raise_exception('v5.1: missing replies after tool calls with IDs') -}}
    {%- endif -%}
    {%- set seen = namespace(ids=[]) -%}
    {%- set ns.names = [] -%}
    {%- for tc in message.tool_calls -%}
        {%- set id = tc.get('id') -%}
        {%- if (id is none) != (message.tool_calls[0].get('id') is none) or (id is not none and id in seen.ids) -%}
            {{- raise_exception('v5.1: partial or duplicate tool call IDs') -}}
        {%- endif -%}
        {%- if id is not none -%}{%- set seen.ids = seen.ids + [id] -%}{%- endif -%}
        {%- set ns.names = ns.names + [tc.function.name] -%}
    {%- endfor -%}
    {{- 'calls[' ~ (ns.names | join(',')) ~ ']' -}}
{%- else -%}
    {{- message.role ~ ':' ~ message.content ~ '|' -}}
{%- endif -%}
{%- endfor -%}
"""

LENIENT_TEMPLATE = """
{%- for message in messages -%}
    {{- message.role ~ ':' ~ message.content ~ '|' -}}
    {%- for tc in message.tool_calls or [] -%}{{- tc.id ~ ',' -}}{%- endfor -%}
{%- endfor -%}
"""


class _JinjaTokenizer:
    """Minimal tokenizer that renders its chat_template like transformers."""

    def __init__(self, template: str):
        self.chat_template = template

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        from transformers.utils.chat_template_utils import _compile_jinja_template

        return _compile_jinja_template(self.chat_template).render(
            messages=messages, **kwargs
        )


def _call(name, call_id=None):
    call = {"type": "function", "function": {"name": name, "arguments": {}}}
    if call_id is not None:
        call["id"] = call_id
    return call


def _result(content, call_id=None):
    msg = {"role": "tool", "content": content}
    if call_id is not None:
        msg["tool_call_id"] = call_id
    return msg


def _round(calls, results):
    return [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        *results,
    ]


def _render(messages):
    tok = _JinjaTokenizer(STRICT_ID_TEMPLATE)
    caps = detect_caps(tok)
    messages = _normalize_tool_calls_in_messages(messages)
    if caps.validates_tool_call_ids:
        messages = _reconcile_tool_call_ids(messages)
    return _apply_chat_template(tok, messages, None, caps)


class TestProbe:
    def test_strict_template_is_flagged(self):
        assert detect_caps(_JinjaTokenizer(STRICT_ID_TEMPLATE)).validates_tool_call_ids

    def test_lenient_template_is_not_flagged(self):
        caps = detect_caps(_JinjaTokenizer(LENIENT_TEMPLATE))
        assert caps.validates_tool_call_ids is False

    def test_template_without_raise_is_not_rendered(self):
        class Exploding(_JinjaTokenizer):
            def apply_chat_template(self, *args, **kwargs):
                raise AssertionError("probe must not render this template")

        caps = detect_caps(Exploding("{{ messages }}"))
        assert caps.validates_tool_call_ids is False


class TestStrictTemplateRenders:
    def test_matching_ids_are_kept_and_pair_by_id(self):
        # Results arrive in the other order; ids put them back in call order.
        out = _render(
            _round(
                [_call("a", "1"), _call("b", "2")],
                [_result("rb", "2"), _result("ra", "1")],
            )
        )
        assert out.endswith("calls[a,b]results[a=ra;b=rb;]")

    def test_no_ids_anywhere(self):
        # The Ollama API shape. Normalisation used to fill "" for both calls,
        # which the template rejects as duplicates.
        out = _render(_round([_call("a"), _call("b")], [_result("ra"), _result("rb")]))
        assert out.endswith("calls[a,b]results[a=ra;b=rb;]")

    def test_results_without_ids_for_calls_with_ids(self):
        out = _render(
            _round([_call("a", "1"), _call("b", "2")], [_result("ra"), _result("rb")])
        )
        assert out.endswith("calls[a,b]results[a=ra;b=rb;]")

    def test_result_ids_that_match_no_call(self):
        out = _render(
            _round(
                [_call("a", "1"), _call("b", "2")],
                [_result("ra", "x"), _result("rb", "y")],
            )
        )
        assert out.endswith("calls[a,b]results[a=ra;b=rb;]")

    def test_duplicate_call_ids(self):
        out = _render(
            _round(
                [_call("a", "1"), _call("b", "1")],
                [_result("ra", "1"), _result("rb", "1")],
            )
        )
        assert out.endswith("calls[a,b]results[a=ra;b=rb;]")

    def test_calls_with_ids_and_no_results(self):
        messages = _round([_call("a", "1")], []) + [{"role": "user", "content": "x"}]
        assert _render(messages).endswith("calls[a]user:x|")

    def test_each_round_is_judged_on_its_own(self):
        messages = _round([_call("a", "1")], [_result("ra", "1")]) + _round(
            [_call("b")], [_result("rb")]
        )
        out = _render(messages)
        assert "calls[a]results[a=ra;]" in out
        assert out.endswith("calls[b]results[b=rb;]")

    def test_result_count_mismatch_is_still_a_client_error(self):
        # No ids to pair by and no way to guess which result is missing.
        with pytest.raises(ChatTemplateRejectedError):
            _render(_round([_call("a"), _call("b")], [_result("ra")]))


class TestCountTokens:
    def test_counting_accepts_what_generation_accepts(self):
        """``/v1/messages/count_tokens`` renders through the same template.
        Clients count before they send, so a 400 here blocks a request the
        server would have served."""
        from applerum.engine.inference import count_chat_tokens

        class Tok(_JinjaTokenizer):
            def apply_chat_template(self, messages, tokenize=False, **kwargs):
                text = super().apply_chat_template(messages, **kwargs)
                return list(text.encode()) if tokenize else text

        tok = Tok(STRICT_ID_TEMPLATE)
        caps = detect_caps(tok)
        messages = [
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {"name": "a", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": "ra", "tool_call_id": "other"},
        ]
        assert count_chat_tokens(tok, messages, caps=caps) > 0


class TestReconcile:
    def test_consistent_round_is_returned_untouched(self):
        messages = _normalize_tool_calls_in_messages(
            _round([_call("a", "1")], [_result("ra", "1")])
        )
        assert _reconcile_tool_call_ids(messages) == messages

    def test_input_messages_are_not_mutated(self):
        messages = _normalize_tool_calls_in_messages(
            _round([_call("a", "1")], [_result("ra", "zzz")])
        )
        before = [dict(m) for m in messages]
        out = _reconcile_tool_call_ids(messages)
        assert messages == before
        assert "tool_call_id" not in out[2]
        assert "id" not in out[1]["tool_calls"][0]
