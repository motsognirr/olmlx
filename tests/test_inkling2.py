"""Inkling 2 Mini (``inkling2_loop``, served through mlx-vlm).

The model answers with typed messages rather than plain text, has no
generation prompt, switches thinking with an effort level, and keeps a
``CacheList(AttentionSinkKVCache, ArraysCache)`` per layer visit that mlx-vlm
can't roll back. The tiny model below is mlx-vlm's real ``inkling2_loop``
language model (looped core, windowed and global attention, short
convolutions), small enough for CPU.
"""

import asyncio
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_map

from applerum.engine import inference
from applerum.engine.cache_capabilities import (
    _cache_supports_checkpoint_persistence,
    _cache_supports_trim,
    _vlm_checkpoint_capable,
)
from applerum.engine.chat_templating import (
    _message_boundary_token_ids,
    tokenize_segmented_chat,
)
from applerum.engine.loaded_model import LoadedModel
from applerum.engine.logits_processors import _InklingMessageFilter
from applerum.engine.prompt_cache.checkpoint import snapshot_cache_for_persistence
from applerum.engine.prompt_cache.store import PromptCacheStore
from applerum.engine.template_caps import (
    TemplateCaps,
    _find_template_variables,
    detect_caps,
)
from applerum.engine.tool_parser import _parse_inkling_messages, parse_model_output

THINK = "<|message_model|><|content_thinking|>"
TEXT = "<|message_model|><|content_text|>"
END = "<|end_message|>"


def _call(name: str, args: str) -> str:
    return (
        f"<|message_model|>{name}<|content_invoke_tool_json|>"
        f'{{"name":"{name}","args":{args}}}{END}'
    )


# --- chat template ---------------------------------------------------------

_TEMPLATE = (
    "{%- if tools -%}<|message_system|>tool_declare<|content_xml|>"
    "{{ tools | tojson }}<|end_message|>{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- set rendered -%}"
    "<|message_{{ message.role }}|><|content_text|>{{ message.content }}<|end_message|>"
    "{%- if message.tool_calls -%}<|content_invoke_tool_json|>{%- endif -%}"
    "{%- endset -%}"
    "{%- if message.role == 'assistant' -%}"
    "{%- generation -%}{{ rendered }}{%- endgeneration -%}"
    "{%- else -%}{{ rendered }}{%- endif -%}"
    "{%- endfor -%}"
    "{%- if reasoning_effort is defined -%}{{ reasoning_effort }}{%- endif -%}"
)


def test_generation_tag_parses_instead_of_falling_back_to_substrings():
    """``{% generation %}`` is a transformers extension; without it the
    template didn't parse and detection matched substrings."""
    variables = _find_template_variables(_TEMPLATE)
    assert variables is not None
    assert {"messages", "tools", "reasoning_effort"} <= variables


def test_caps_detect_the_message_format():
    caps = detect_caps(SimpleNamespace(chat_template=_TEMPLATE))
    assert caps.has_message_format is True
    assert caps.has_channel_format is False
    assert caps.supports_reasoning_effort is True
    assert caps.supports_enable_thinking is False
    assert caps.supports_tools is True


def test_other_templates_are_not_message_format():
    caps = detect_caps(SimpleNamespace(chat_template="{{ messages }}<|channel|>"))
    assert caps.has_message_format is False


# --- reasoning effort -------------------------------------------------------

_INKLING_CAPS = TemplateCaps(supports_reasoning_effort=True, has_message_format=True)


@pytest.mark.parametrize(
    ("caps", "enable_thinking", "effort", "expected"),
    [
        (_INKLING_CAPS, None, None, None),  # template default
        (_INKLING_CAPS, True, None, None),
        (_INKLING_CAPS, False, None, "none"),
        # Off beats the per-model level: a request must be able to switch
        # thinking off.
        (_INKLING_CAPS, False, "high", "none"),
        (_INKLING_CAPS, True, "minimal", "minimal"),
        (_INKLING_CAPS, None, "low", "low"),
        # Harmony-style effort has no "none" level: off is not mapped.
        (TemplateCaps(supports_reasoning_effort=True), False, None, None),
        (TemplateCaps(has_message_format=True), False, "low", None),
    ],
)
def test_vlm_reasoning_effort(caps, enable_thinking, effort, expected):
    assert inference._vlm_reasoning_effort(caps, enable_thinking, effort) == expected


@pytest.mark.parametrize(
    ("caps", "effort", "forwarded"),
    [
        (TemplateCaps(supports_reasoning_effort=True), "high", True),
        # models.json accepts Inkling 2's extra levels for every model; a
        # Harmony template must not be handed one.
        (TemplateCaps(supports_reasoning_effort=True), "none", False),
        (TemplateCaps(supports_reasoning_effort=True), "xhigh", False),
        (_INKLING_CAPS, "none", True),
        (_INKLING_CAPS, "xhigh", True),
    ],
)
def test_text_template_only_gets_a_level_it_takes(caps, effort, forwarded):
    from applerum.engine.chat_templating import apply_chat_template_text

    seen: dict = {}

    class _Tok:
        def apply_chat_template(self, messages, **kwargs):
            seen.update(kwargs)
            return "prompt"

    apply_chat_template_text(
        _Tok(), [{"role": "user", "content": "hi"}], caps=caps, reasoning_effort=effort
    )
    assert ("reasoning_effort" in seen) is forwarded


def test_vlm_template_receives_the_effort():
    seen: dict = {}

    class _Tok:
        def apply_chat_template(self, messages, **kwargs):
            seen.update(kwargs)
            return "prompt"

    from applerum.engine.chat_templating import _render_vlm_prompt

    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    _render_vlm_prompt(
        SimpleNamespace(tokenizer=_Tok()),
        SimpleNamespace(config={}),
        [{"role": "user", "content": "hi"}],
        tools=tools,
        reasoning_effort="none",
    )
    assert seen["reasoning_effort"] == "none"
    assert "enable_thinking" not in seen


# --- streaming filter -------------------------------------------------------


def _feed_all(pieces: list[str]) -> tuple[str, str, _InklingMessageFilter]:
    flt = _InklingMessageFilter()
    thinking, content = "", ""
    for piece in pieces:
        t, c = flt.feed(piece)
        thinking += t
        content += c
    return thinking, content, flt


def test_filter_routes_thinking_and_text():
    pieces = [
        "<|message_model|>",
        "<|content_thinking|>",
        "17*20",
        "=340",
        END,
        "<|message_model|>",
        "<|content_text|>",
        "391",
        END,
    ]
    thinking, content, flt = _feed_all(pieces)
    assert thinking == "17*20=340"
    assert content == "391"
    assert flt.get_full_text() == "".join(pieces)


def test_filter_handles_markers_split_across_pieces():
    raw = f"{THINK}a<b{END}{TEXT}x <| y{END}"
    for size in (1, 2, 3, 5, 7):
        pieces = [raw[i : i + size] for i in range(0, len(raw), size)]
        thinking, content, _ = _feed_all(pieces)
        assert (thinking, content) == ("a<b", "x <| y"), size


def test_filter_handles_one_piece_spanning_messages():
    thinking, content, _ = _feed_all([f"{THINK}t{END}{TEXT}c{END}"])
    assert (thinking, content) == ("t", "c")


def test_filter_drops_tool_calls_and_headers():
    raw = f"{THINK}plan{END}" + _call("get_weather", '{"city":"Paris"}')
    thinking, content, flt = _feed_all([raw[i : i + 4] for i in range(0, len(raw), 4)])
    assert thinking == "plan"
    assert content == ""
    # The routers parse the calls from the raw text.
    assert "get_weather" in flt.get_full_text()


def test_filter_streams_a_truncated_message():
    thinking, content, _ = _feed_all([THINK, "still thin", "king"])
    assert thinking == "still thinking"
    assert content == ""


def test_filter_passes_plain_text_from_a_model_without_the_framing():
    thinking, content, _ = _feed_all(["Hello ", "world"])
    assert (thinking, content) == ("", "Hello world")


def test_unframed_text_is_not_cut_at_an_angle_bracket():
    """A ``<`` held back as a possible marker start must not swallow the rest
    of an answer that never uses the framing."""
    raw = "if a < b and b <| c: print('<div>')"
    for size in (1, 2, 5, len(raw)):
        pieces = [raw[i : i + size] for i in range(0, len(raw), size)]
        thinking, content, flt = _feed_all(pieces)
        assert thinking == ""
        assert content + flt.flush()[1] == raw, size


def test_flush_returns_a_trailing_possible_marker_start():
    thinking, content, flt = _feed_all(["a <|cont"])
    assert content == "a "
    assert flt.flush() == ("", "<|cont")
    assert flt.flush() == ("", "")


def test_flush_never_emits_framing():
    _, content, flt = _feed_all([f"{TEXT}done{END}", "<|message_model|>get_w"])
    assert content == "done"
    assert flt.flush() == ("", "")
    # An output cut off inside its first header is not content either.
    _, content, flt = _feed_all(["<|message_model|>get_w"])
    assert content == ""
    assert flt.flush() == ("", "")


def test_unframed_preamble_before_a_framed_message_is_kept():
    raw = f"Sure. {THINK}t{END}{TEXT}c{END}"
    # However the detokenizer splits it, also with the first marker in the
    # same piece as the preamble.
    for size in (1, 3, 6, 11, len(raw)):
        pieces = [raw[i : i + size] for i in range(0, len(raw), size)]
        thinking, content, _ = _feed_all(pieces)
        assert (thinking, content) == ("t", "Sure. c"), size


def test_headerless_first_marker_keeps_its_preamble():
    thinking, content, _ = _feed_all([f"Sure. <|content_text|>hi{END}"])
    assert (thinking, content) == ("", "Sure. hi")


def test_channel_chunks_emits_thinking_before_content():
    flt = _InklingMessageFilter()
    chunks = inference._channel_chunks(flt, f"{THINK}t{END}{TEXT}c{END}")
    assert chunks == [
        {"thinking": "t", "done": False},
        {"text": "c", "done": False},
    ]


def test_filter_selection_is_mock_safe():
    from unittest.mock import MagicMock

    assert isinstance(
        inference._make_channel_filter(_INKLING_CAPS), _InklingMessageFilter
    )
    assert inference._make_channel_filter(TemplateCaps()) is None
    mock_caps = MagicMock()
    mock_caps.has_channel_format = False
    assert inference._make_channel_filter(mock_caps) is None


# --- output parser ----------------------------------------------------------


def test_parse_thinking_and_text():
    out = _parse_inkling_messages(f"{THINK}work{END}{TEXT}391{END}", has_tools=False)
    assert out == ("work", "391", [])


def test_parse_parallel_tool_calls():
    raw = (
        f"{THINK}two calls{END}"
        + _call("get_weather", '{"city":"Paris"}')
        + _call("get_weather", '{"city":"Oslo"}')
    )
    thinking, visible, calls = parse_model_output(raw, has_tools=True)
    assert thinking == "two calls"
    assert visible == ""
    assert [(c["name"], c["input"]) for c in calls] == [
        ("get_weather", {"city": "Paris"}),
        ("get_weather", {"city": "Oslo"}),
    ]
    assert all(c["type"] == "tool_use" and c["id"] for c in calls)


def test_parse_keeps_nested_json_and_markup_like_arguments():
    raw = _call("write", '{"path":"a.txt","body":"x <|y|> {z}","opts":{"n":[1,2]}}')
    _, _, calls = parse_model_output(raw, has_tools=True)
    assert calls[0]["input"] == {
        "path": "a.txt",
        "body": "x <|y|> {z}",
        "opts": {"n": [1, 2]},
    }


def test_parse_drops_a_truncated_tool_call():
    raw = f'{TEXT}ok{END}<|message_model|>f<|content_invoke_tool_json|>{{"name":"f","ar'
    thinking, visible, calls = parse_model_output(raw, has_tools=True)
    assert (thinking, visible, calls) == ("", "ok", [])


def test_parse_drops_tool_calls_when_no_tools_were_declared():
    raw = f"{TEXT}hi{END}" + _call("f", "{}")
    assert parse_model_output(raw, has_tools=False) == ("", "hi", [])


def test_parse_truncated_thinking_is_not_promoted_to_content():
    assert parse_model_output(f"{THINK}half a thou", has_tools=False) == (
        "half a thou",
        "",
        [],
    )


def test_parse_leaves_other_formats_alone():
    assert _parse_inkling_messages("plain <think>x</think> text", True) is None


def test_parse_ignores_a_marker_mentioned_inside_ordinary_text():
    """The parser runs for every model: only output that opens with the
    framing is in this format."""
    text = "Inkling writes <|content_text|>like this<|end_message|> in its output."
    assert _parse_inkling_messages(text, True) is None
    assert parse_model_output(text, has_tools=False) == ("", text, [])


def test_parse_and_stream_filter_agree_on_a_preamble_before_the_framing():
    raw = f"Sure. {THINK}t{END}" + _call("f", '{"a":1}') + f"{TEXT}done{END}"
    thinking, visible, calls = parse_model_output(raw, has_tools=True)
    assert (thinking, visible) == ("t", "Sure. done")
    assert [(c["name"], c["input"]) for c in calls] == [("f", {"a": 1})]
    stream_thinking, stream_content, _ = _feed_all(
        [raw[i : i + 5] for i in range(0, len(raw), 5)]
    )
    assert (stream_thinking, stream_content) == (thinking, visible)


def test_parse_accepts_leading_whitespace_and_a_headerless_first_message():
    assert _parse_inkling_messages(f"\n<|content_text|>hi{END}", False) == (
        "",
        "hi",
        [],
    )


def test_vlm_stream_without_a_cache_is_not_wrapped():
    from applerum.utils.streaming import _finalize_vlm_caches

    gen = iter(())
    assert _finalize_vlm_caches(gen, {}) is gen
    assert _finalize_vlm_caches(gen, {"prompt_cache_state": object()}) is not gen
    assert _finalize_vlm_caches(gen, {"prompt_cache": []}) is not gen


# --- segmentation -----------------------------------------------------------

_EOM = 9
_EOS = 8


class _Tok:
    """1 token per character. Each message is [role, *chars, EOM]; an
    assistant message also ends with EOS, and there is no generation prompt,
    as in Inkling 2's template."""

    bos_token_id = None
    eos_token_id = _EOS
    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return _EOM if token == "<|end_message|>" else None

    def apply_chat_template(self, messages, **kwargs):
        role = {"system": 1, "user": 2, "assistant": 3, "tool": 4}
        out: list[int] = []
        for m in messages:
            out.append(role[m["role"]])
            out.extend(ord(c) for c in m["content"])
            out.append(_EOM)
            if m["role"] == "assistant":
                out.append(_EOS)
        return out


_TURN1 = [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "How is the house?"},
]
_TURN2 = _TURN1 + [
    {"role": "assistant", "content": "All fine."},
    {"role": "user", "content": "And the heat pump?"},
]


def test_end_message_is_a_message_boundary():
    assert _message_boundary_token_ids(_Tok()) == {_EOM, _EOS}


def test_prompt_without_generation_prompt_snapshots_before_its_last_token():
    ids = _Tok().apply_chat_template(_TURN1)
    sp = tokenize_segmented_chat(_Tok(), _TURN1, full_tokens=ids, extends_verbatim=True)
    assert sp.flatten() == ids
    assert sp.trailing_tokens == 1
    # The next request extends the prompt as is, so everything but the token
    # left to mlx-vlm is a shared prefix.
    assert sp.final_message_end() == len(ids) - 1
    next_ids = _Tok().apply_chat_template(_TURN2)
    assert next_ids[: len(ids)] == ids


def test_default_segmentation_is_unchanged():
    ids = _Tok().apply_chat_template(_TURN1)
    sp = tokenize_segmented_chat(_Tok(), _TURN1, full_tokens=ids)
    assert sp.trailing_tokens == 0
    assert sp.final_message_end() is None


# --- the real cache layout --------------------------------------------------

_WINDOW = 8


def _tiny_inkling2():
    from mlx_vlm.models.inkling2.config import ModelConfig, TextConfig, VisionConfig
    from mlx_vlm.models.inkling2.language import LanguageModel

    mx.random.seed(0)
    text = TextConfig(
        model_type="inkling2_loop_text",
        hidden_size=32,
        num_hidden_layers=6,
        vocab_size=128,
        unpadded_vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=_WINDOW,
        local_layer_ids=[0, 2, 4],
        d_rel=4,
        rel_extent=_WINDOW,
        log_scaling_n_floor=16,
        intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_config={"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 4},
    )
    config = ModelConfig(
        model_type="inkling2_loop", text_config=text, vision_config=VisionConfig()
    )
    language_model = LanguageModel(text)

    def _init(a):
        if a.dtype in (mx.bfloat16, mx.float16, mx.float32):
            return mx.random.normal(a.shape, dtype=mx.float32) * 0.1
        return a

    language_model.update(tree_map(_init, language_model.parameters()))
    mx.eval(language_model.parameters())
    return SimpleNamespace(language_model=language_model, config=config)


@pytest.fixture(scope="module")
def vlm():
    return _tiny_inkling2()


def _loaded(vlm) -> LoadedModel:
    return LoadedModel(
        name="tiny-inkling2",
        hf_path="tiny/inkling2",
        model=vlm,
        tokenizer=SimpleNamespace(tokenizer=_Tok()),
        is_vlm=True,
        prompt_cache_store=PromptCacheStore(max_slots=8),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
        template_caps=_INKLING_CAPS,
    )


def _one_forward_logits(vlm, ids):
    language_model = vlm.language_model
    out = language_model(mx.array([ids]), cache=language_model.make_cache())
    return out.logits[:, -1]


def _finish_like_mlx_vlm(vlm, state, ids):
    """What mlx-vlm's stream_generate does on a prefix hit."""
    from mlx_vlm.generate import dispatch

    from applerum.engine.mlx_vlm_fixes import install_prefix_trim_guard

    install_prefix_trim_guard()
    prefix = state.find_prefix_length(ids)
    assert prefix == len(ids) - 1
    assert dispatch._prefix_cache_trim_amount(state.cache, prefix) == 0
    out = vlm.language_model(mx.array([ids[prefix:]]), cache=state.cache)
    return out.logits[:, -1]


def _setup(lm, messages, monkeypatch):
    ids = _Tok().apply_chat_template(messages)
    monkeypatch.setattr(inference, "_vlm_prompt_token_ids", lambda _lm, _p: list(ids))
    gen_kwargs: dict = {}

    async def run():
        cs = await inference._setup_vlm_via_checkpoint_path(
            lm, "the prompt", gen_kwargs, messages=messages
        )
        if cs.deferred_prefill is not None:
            cs.deferred_prefill(None)
        await asyncio.sleep(0)  # checkpoint inserts are marshalled to the loop
        return cs

    return asyncio.run(run()), gen_kwargs, ids


def test_layout_is_checkpoint_persistable_but_not_trimmable(vlm):
    layout = vlm.language_model.make_cache()
    assert {type(c).__name__ for c in layout} == {"CacheList"}
    assert _cache_supports_checkpoint_persistence(layout)
    assert not _cache_supports_trim(layout)


def test_inkling2_loop_takes_the_vlm_checkpoint_path(vlm):
    assert _vlm_checkpoint_capable(_loaded(vlm))


def test_mlx_vlm_would_reuse_a_stale_cache_without_the_guard(vlm):
    """Why the guard exists: the conversation in the cache is longer than
    the shared prefix, the layout can't be trimmed, and mlx-vlm still said
    "no trim needed"."""
    from applerum.engine import mlx_vlm_fixes
    from applerum.engine.mlx_vlm_fixes import install_prefix_trim_guard

    install_prefix_trim_guard()
    cache = vlm.language_model.make_cache()
    vlm.language_model(mx.array([list(range(1, 21))]), cache=cache)
    assert mlx_vlm_fixes._original_trim_amount is not None
    assert mlx_vlm_fixes._original_trim_amount(cache, 5) == 0
    assert mlx_vlm_fixes._guarded_trim_amount(cache, 5) is None
    assert mlx_vlm_fixes._guarded_trim_amount(cache, 20) == 0


def test_snapshot_keeps_the_token_count_of_windowed_layers(vlm):
    cache = vlm.language_model.make_cache()
    tokens = 3 * _WINDOW
    vlm.language_model(mx.array([list(range(1, tokens + 1))]), cache=cache)
    snapshot = snapshot_cache_for_persistence(cache, eager_eval=True)
    offsets = {layer.caches[0].offset for layer in snapshot}
    assert offsets == {tokens}
    windowed = [c.caches[0] for c in snapshot if c.caches[0].max_size is not None]
    assert windowed and all(c.keys.shape[2] == _WINDOW for c in windowed)


def test_cold_start_hands_mlx_vlm_a_cache_matching_one_forward(vlm, monkeypatch):
    lm = _loaded(vlm)
    cs, gen_kwargs, ids = _setup(lm, _TURN1, monkeypatch)

    assert len(ids) > 2 * _WINDOW  # the windowed layers have compacted
    assert cs.cache_read_tokens == 0
    assert cs.full_prompt_tokens == ids
    state = gen_kwargs["prompt_cache_state"]
    assert state.token_ids == ids[:-1]
    got = _finish_like_mlx_vlm(vlm, state, ids)
    assert mx.allclose(got, _one_forward_logits(vlm, ids), atol=1e-4).item()


def test_next_turn_resumes_just_before_the_previous_prompts_last_token(
    vlm, monkeypatch
):
    lm = _loaded(vlm)
    _, _, ids1 = _setup(lm, _TURN1, monkeypatch)
    cs, gen_kwargs, ids2 = _setup(lm, _TURN2, monkeypatch)

    assert cs.cache_read_tokens == len(ids1) - 1
    assert cs.cache_creation_tokens == len(ids2) - cs.cache_read_tokens
    got = _finish_like_mlx_vlm(vlm, gen_kwargs["prompt_cache_state"], ids2)
    assert mx.allclose(got, _one_forward_logits(vlm, ids2), atol=1e-4).item()


def test_resuming_leaves_the_stored_checkpoint_untouched(vlm, monkeypatch):
    lm = _loaded(vlm)
    _setup(lm, _TURN1, monkeypatch)
    _setup(lm, _TURN2, monkeypatch)
    cs, gen_kwargs, ids2 = _setup(lm, _TURN2, monkeypatch)

    assert cs.cache_read_tokens == len(ids2) - 1
    got = _finish_like_mlx_vlm(vlm, gen_kwargs["prompt_cache_state"], ids2)
    assert mx.allclose(got, _one_forward_logits(vlm, ids2), atol=1e-4).item()


# --- manifest ---------------------------------------------------------------


def test_param_estimate_counts_experts_sized_by_intermediate_size():
    """Inkling 2 has no ``moe_intermediate_size``; its 128 experts were
    counted as one dense MLP (1.1B for a ~26B model)."""
    from applerum.models.store import _estimate_param_count

    cfg = {
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "n_routed_experts": 128,
            "n_shared_experts": 0,
            "intermediate_size": 1152,
        },
    }
    params = _estimate_param_count(cfg)
    assert params is not None
    assert 24e9 < params < 28e9
