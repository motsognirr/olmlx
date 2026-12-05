"""Detect chat template capabilities by inspecting the Jinja2 template string."""

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TemplateCaps:
    supports_tools: bool = False
    supports_enable_thinking: bool = False
    #: The template variable that switches thinking. Most templates read
    #: ``enable_thinking``; GigaChat 4 reads a boolean ``reasoning``. Only the
    #: text path honours it: the mlx-vlm path passes ``enable_thinking``, and
    #: no VLM template with another switch name is known.
    thinking_kwarg: str = "enable_thinking"
    #: Channel-format reasoners (gpt-oss / Harmony) take a ``reasoning_effort``
    #: kwarg ("low"/"medium"/"high") instead of a boolean ``enable_thinking``.
    supports_reasoning_effort: bool = False
    has_thinking_tags: bool = False
    has_channel_format: bool = False
    #: Inkling 2 output: a run of typed messages, each
    #: ``<|message_model|>[name]<|content_KIND|>...<|end_message|>``, where the
    #: kind says whether it is thinking, text or a JSON tool call. Routed like
    #: the channel format (structured thinking chunks, raw text kept for the
    #: tool-call parser).
    has_message_format: bool = False
    uses_tool_responses: bool = False
    # Whether the template can render tool turns at all — via a ``tool`` role,
    # ``tool_calls`` iteration, ``[TOOL_RESULTS]`` markers, or ``tool_responses``.
    # Minimal templates (e.g. Devstral/Mistral) only allow user/system/assistant
    # and raise on anything else; for those we fold tool turns into user text.
    handles_tool_role: bool = False
    # Whether the template raises on a system turn that isn't the first message
    # (Qwen3.5/3.6: "System message must be at the beginning."). For those,
    # late system/developer turns are folded into the leading one (#740);
    # templates that render a positional system turn keep it in place.
    rejects_positional_system: bool = False
    # Whether the template raises on tool-call ids that don't line up
    # (GigaChat 4). For those, a tool round with inconsistent ids has them
    # dropped, and the template pairs calls and results by position.
    validates_tool_call_ids: bool = False


def _generation_tag_extension() -> type:
    """A Jinja extension that parses transformers' ``{% generation %}`` block
    (it marks assistant spans for training masks) as its plain body."""
    import jinja2.ext

    class _GenerationTag(jinja2.ext.Extension):
        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    return _GenerationTag


def _find_template_variables(tpl: str) -> set[str] | None:
    """Parse a Jinja2 template and return its undeclared variables.

    Returns None if parsing fails (caller should fall back to substring matching).
    """
    try:
        import jinja2
        import jinja2.meta

        # The dialect transformers renders with: ``{% break %}`` and
        # ``{% continue %}`` (GigaChat 4) don't parse without the extension,
        # nor does ``{% generation %}`` (Inkling 2).
        env = jinja2.Environment(
            extensions=["jinja2.ext.loopcontrols", _generation_tag_extension()]
        )
        ast = env.parse(tpl)
        return jinja2.meta.find_undeclared_variables(ast)
    except Exception:
        return None


def _is_template_raise(exc: BaseException) -> bool:
    """True for the exception transformers' ``raise_exception`` throws.

    That is exactly ``jinja2.exceptions.TemplateError`` — its subclasses
    (syntax errors, undefined variables) are template bugs, not a deliberate
    rejection of the conversation.
    """
    try:
        import jinja2
    except ImportError:  # pragma: no cover - jinja2 ships with transformers
        return False
    return type(exc) is jinja2.exceptions.TemplateError


_PROBE_LEADING_SYSTEM = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": "u"},
    {"role": "assistant", "content": "a"},
    {"role": "user", "content": "u"},
]
_PROBE_LATE_SYSTEM = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": "u"},
    {"role": "assistant", "content": "a"},
    {"role": "system", "content": "s"},
    {"role": "user", "content": "u"},
]


def _probe_rejects_positional_system(tokenizer: Any, tpl: str) -> bool:
    """Render a late-system probe and report whether only it is rejected.

    A static scan can't tell "raise on a non-first system turn" from other
    ``raise_exception`` guards, so render the template: the conversation with
    a leading system turn must render and the same conversation with an extra
    late system turn must ``raise_exception``. A template that rejects both
    (no system role at all) or neither is not flagged — folding wouldn't
    change the outcome.
    """
    if "raise_exception" not in tpl:
        return False
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply):
        return False
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    # Fresh copies per render: some renderers (mlx-vlm processors) rewrite
    # messages in place, which would corrupt the shared probe constants.
    try:
        apply([dict(m) for m in _PROBE_LEADING_SYSTEM], **kwargs)
    except Exception as exc:
        # Visible by default so "probe couldn't render" is distinguishable from
        # "positional system is fine"; either way the fold stays off and a
        # real rejection still surfaces as a 400.
        logger.info(
            "Positional-system probe could not render template (late system "
            "turns will not be folded): %s",
            exc,
        )
        return False
    try:
        apply([dict(m) for m in _PROBE_LATE_SYSTEM], **kwargs)
    except Exception as exc:
        # Only the template's deliberate ``raise_exception`` counts; a template
        # bug on the late render must not reorder the client's messages.
        if _is_template_raise(exc):
            logger.debug("Template rejects a non-leading system turn: %s", exc)
            return True
    return False


def _probe_tool_round(with_ids: bool) -> list[dict]:
    """A two-call tool round in the layout ``_normalize_tool_calls_in_messages``
    produces; with ids, both are the ``""`` it fills in for a missing one."""

    def call(name: str) -> dict:
        tc: dict = {
            "name": name,
            "arguments": {},
            "function": {"name": name, "arguments": {}},
            "type": "function",
        }
        if with_ids:
            tc["id"] = ""
        return tc

    return [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "content": "r"},
        {"role": "tool", "content": "r"},
    ]


def _probe_validates_tool_call_ids(tokenizer: Any, tpl: str) -> bool:
    """Render a tool round with and without ids; report whether only the one
    with (empty, hence duplicate) ids is rejected.

    Like ``_probe_rejects_positional_system``: a template that rejects both
    (no tool role) or neither isn't flagged, since dropping ids wouldn't
    change the outcome.
    """
    if "raise_exception" not in tpl or "tool_call" not in tpl:
        return False
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply):
        return False
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        apply(_probe_tool_round(with_ids=False), **kwargs)
    except Exception as exc:
        # Info, like the positional-system probe: an unrenderable round and
        # "doesn't validate ids" both leave the flag off.
        logger.info(
            "Tool-id probe could not render a tool round (tool-call ids will "
            "be passed through as sent): %s",
            exc,
        )
        return False
    try:
        apply(_probe_tool_round(with_ids=True), **kwargs)
    except Exception as exc:
        if _is_template_raise(exc):
            logger.debug("Template validates tool-call ids: %s", exc)
            return True
    return False


def detect_caps(tokenizer: Any) -> TemplateCaps:
    """Inspect the tokenizer's chat_template to determine supported features."""
    tpl = getattr(tokenizer, "chat_template", None)
    if tpl is None:
        # VLM processors may keep the template (and its renderer) on the
        # wrapped tokenizer — same lookup as ``_get_chat_template_text``.
        inner = getattr(tokenizer, "tokenizer", None)
        inner_tpl = getattr(inner, "chat_template", None)
        if isinstance(inner_tpl, (str, list)):
            tokenizer, tpl = inner, inner_tpl
    if tpl is None:
        return TemplateCaps()

    # Handle list-of-dicts format (named templates)
    if isinstance(tpl, list):
        tpl = " ".join(t.get("template", "") for t in tpl if isinstance(t, dict))

    variables = _find_template_variables(tpl)

    if variables is not None:
        # AST-based detection: only match actual template variables
        supports_tools = "tools" in variables
        supports_enable_thinking = "enable_thinking" in variables
        supports_reasoning_effort = "reasoning_effort" in variables
    else:
        # Fallback: substring matching (for malformed templates)
        logger.debug("Jinja2 parsing failed, falling back to substring matching")
        supports_tools = "tools" in tpl
        supports_enable_thinking = "enable_thinking" in tpl
        supports_reasoning_effort = "reasoning_effort" in tpl

    # has_thinking_tags checks for literal output, not a variable — keep string check
    has_thinking_tags = "<think>" in tpl or "thinking" in tpl.lower()

    # GigaChat 4 switches thinking with a boolean ``reasoning`` variable.
    # Accepted only from the parsed template (a substring would match
    # ``message.reasoning``) and only beside literal ``<think>`` output, so
    # an unrelated variable of that name isn't handed a boolean.
    thinking_kwarg = "enable_thinking"
    if (
        not supports_enable_thinking
        and variables is not None
        and "reasoning" in variables
        and "<think>" in tpl
    ):
        supports_enable_thinking = True
        thinking_kwarg = "reasoning"

    has_channel_format = "<|channel|>" in tpl
    has_message_format = "<|content_invoke_tool_json|>" in tpl

    # tool_responses is accessed as message.tool_responses (dot notation) or
    # message['tool_responses'] (bracket notation, e.g. Gemma 4).  Use dot
    # prefix and bracket patterns to avoid false-matching comments or literals.
    uses_tool_responses = (
        ".tool_responses" in tpl
        or "['tool_responses']" in tpl
        or '["tool_responses"]' in tpl
    )

    # The template can natively render a tool-result turn only if it branches on
    # the tool role itself — a quoted ``'tool'``/``"tool"`` role literal, Mistral's
    # ``[TOOL_RESULTS]`` block, or Gemma's ``tool_responses``.  A bare
    # ``tool_calls`` reference is NOT sufficient: templates iterate assistant
    # ``tool_calls`` while still rejecting a separate ``role: "tool"`` message, so
    # keying on it would skip the rewrite and reintroduce the crash.  Absent all
    # of these (e.g. the minimal Devstral template), ``role: "tool"`` raises.
    handles_tool_role = (
        uses_tool_responses
        or "'tool'" in tpl
        or '"tool"' in tpl
        or "[TOOL_RESULTS]" in tpl
    )

    return TemplateCaps(
        supports_tools=supports_tools,
        supports_enable_thinking=supports_enable_thinking,
        thinking_kwarg=thinking_kwarg,
        supports_reasoning_effort=supports_reasoning_effort,
        has_thinking_tags=has_thinking_tags,
        has_channel_format=has_channel_format,
        has_message_format=has_message_format,
        uses_tool_responses=uses_tool_responses,
        handles_tool_role=handles_tool_role,
        rejects_positional_system=_probe_rejects_positional_system(tokenizer, tpl),
        validates_tool_call_ids=_probe_validates_tool_call_ids(tokenizer, tpl),
    )
