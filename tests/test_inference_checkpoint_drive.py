"""Tests for segment-aware tokenization and the segmented-prefill drive."""

import asyncio
import threading
from types import SimpleNamespace

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

import pytest

from applerum.engine.inference import (
    _drive_segmented_prefill,
    _message_boundary_token_ids,
    _store_prompt_cache_after_generation,
    tokenize_segmented_chat,
)
from applerum.engine.model_manager import LoadedModel
from applerum.engine.prompt_cache.checkpoint import Segment, SegmentedPrompt
from applerum.engine.prompt_cache.store import PromptCacheStore


class _FakeTokenizer:
    """Minimal tokenizer stub: tokens are 1 per character, role-tagged via
    the chat template adding a fixed-length wrapper per message.

    Token 9 is the end-of-message marker (``eos_token_id``), so
    ``_message_boundary_token_ids`` returns ``{9}`` and the EOM-boundary
    segmentation strategy correctly detects one boundary per message.
    """

    bos_token_id = None
    eos_token_id = 9

    def apply_chat_template(self, messages, **kwargs):
        # Each message expands to [role_marker, *content_chars, end_marker].
        # We encode role as 1=system, 2=user, 3=assistant. End marker is 9.
        ROLE = {"system": 1, "user": 2, "assistant": 3}
        out = []
        for m in messages:
            out.append(ROLE[m["role"]])
            out.extend(ord(c) for c in m["content"])
            out.append(9)
        return out


class _DummyModel:
    """Records call-by-call which tokens were fed in. Cache pretends to grow."""

    def __init__(self):
        self.calls: list[list[int]] = []

    def __call__(self, tokens, cache=None):
        # mlx-lm's contract: model(input_tokens_batched[None], cache=cache).
        # tokens is a 2D mx.array, batch dim first.
        self.calls.append(list(tokens.flatten().tolist()))
        # Grow each layer's "state" by len(tokens) — using KVCache primitives.
        S = tokens.shape[-1]
        keys = mx.zeros((1, 1, S, 4))
        values = mx.zeros((1, 1, S, 4))
        for layer in cache:
            layer.update_and_fetch(keys, values)
        # Return a dummy logits tensor of the right shape.
        return mx.zeros((1, S, 32))


def test_drive_two_segment_cold_start():
    """Two segments, cold start: one chunk per side of the single interior
    boundary, one snapshot at that boundary. With only one interior
    boundary this case is identical under both the per-segment and the
    deepest-only chunking strategies."""
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3], role="system"),
            Segment(tokens=[4, 5], role="user"),
        ]
    )
    cache = [KVCache()]
    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
    )
    # Two chunks split at the single interior boundary (depth 3): the
    # system tokens, then the user segment minus its reserved trailing
    # token.
    assert model.calls == [[1, 2, 3], [4]]
    # System boundary (depth 3) is snapshotted; the final boundary
    # (depth 5 = len(flat)) is always skipped — KV depth there is 4
    # because the trailing token is reserved for stream_generate.
    assert len(store) == 1
    hit = store.fetch_nearest([1, 2, 3, 4, 5, 99])
    assert hit is not None
    state, _ = hit
    assert len(state.tokens) == 3
    # The drive returns the suffix to be fed to stream_generate: the last token only.
    assert suffix == [5]


def test_drive_skips_segments_below_already_covered():
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3], role="system"),
            Segment(tokens=[4, 5], role="user"),
        ]
    )
    cache = [KVCache()]
    # Pretend the cache is already warmed to position 3 (end of system).
    # Drive should NOT re-process [1,2,3]; only [4,5].
    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
        already_covered_tokens=3,
    )
    assert len(model.calls) == 1
    assert model.calls[0] == [4]  # [4,5] minus the trailing token reserved for decode
    assert suffix == [5]


def test_drive_resolves_generation_stream_at_call_time(monkeypatch):
    """The drive must resolve mlx-lm's ``generation_stream`` when it RUNS —
    not from a module-load-time capture. Under mlx >= 0.31.2 the stream is a
    ThreadLocalStream proxy; resolving at call time (on the generation
    worker thread) is what keeps prefill and decode on one stream (#284,
    #499)."""
    import importlib

    import applerum.engine.inference as inf

    mlg = importlib.import_module("mlx_lm.generate")

    recorded: list = []
    real_stream = mx.stream

    def spy_stream(s):
        recorded.append(s)
        return real_stream(s)

    monkeypatch.setattr(inf.mx, "stream", spy_stream)
    sentinel = mx.new_stream(mx.default_device())
    monkeypatch.setattr(mlg, "generation_stream", sentinel)

    model = _DummyModel()
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3], role="system"),
            Segment(tokens=[4, 5], role="user"),
        ]
    )
    cache = [KVCache()]
    inserted: list = []
    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=inserted.append,
    )
    assert suffix == [5]
    assert sentinel in recorded, (
        "drive did not resolve mlx_lm.generate.generation_stream at call time"
    )
    assert len(inserted) == 1 and list(inserted[0].tokens) == [1, 2, 3]


def test_async_mlx_stream_runs_deferred_prefill_in_worker_thread(monkeypatch):
    """The deferred prefill closure must run on the SAME thread that decodes
    (the CancellableStream worker), before generation starts."""
    import applerum.utils.streaming as streaming_mod

    events: list[tuple[str, int]] = []

    def fake_stream_generate(model, tokenizer, **kwargs):
        events.append(("generate", threading.get_ident()))
        yield SimpleNamespace(
            text="x",
            token=1,
            prompt_tokens=1,
            generation_tokens=1,
            prompt_tps=0.0,
            generation_tps=0.0,
            finish_reason="stop",
        )

    monkeypatch.setattr("mlx_lm.stream_generate", fake_stream_generate)

    def deferred(cancel_event):
        assert cancel_event is not None  # worker passes its cancel_event
        events.append(("prefill", threading.get_ident()))

    async def _go():
        stream = streaming_mod.async_mlx_stream(
            object(),
            object(),
            [1],
            max_tokens=4,
            deferred_prefill=deferred,
        )
        async for _tok in stream:
            pass
        await stream.drain_and_join()

    asyncio.run(_go())
    assert [e[0] for e in events] == ["prefill", "generate"], (
        "deferred prefill must run exactly once, before generation"
    )
    assert events[0][1] == events[1][1], "prefill and decode on different threads"
    assert events[0][1] != threading.get_ident(), (
        "deferred prefill ran on the event-loop thread"
    )


def test_drive_subchunks_long_prefill(monkeypatch):
    """A long uncovered span is fed to the model in sub-chunks bounded by
    ``_PREFILL_CHUNK`` (matching mlx-lm's prefill loop), not one giant
    ``model()`` call.

    Regression for the ~70k-token chunk-1 prefill that OOM'd Metal (123 GB) in
    ``_run`` on Qwen3.6-35B-A3B-6bit: feeding the whole span in one forward
    materializes activations for every token at once. Sub-chunking bounds that.
    Pure sliding-window layouts are sub-chunked the same way (see
    ``test_drive_subchunks_pure_rotating_prefill``).
    """
    import applerum.engine.inference as inf

    monkeypatch.setattr(inf, "_PREFILL_CHUNK", 2)

    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    # Single user segment of 7 tokens. No interior boundary -> one _run(0, 6)
    # (token 7 reserved for decode). With chunk size 2: [1,2], [3,4], [5,6].
    sp = SegmentedPrompt(segments=[Segment(tokens=[1, 2, 3, 4, 5, 6, 7], role="user")])
    cache = [KVCache()]  # not pure-rotating -> sub-chunked
    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
    )
    assert model.calls == [[1, 2], [3, 4], [5, 6]]
    assert suffix == [7]


def test_tokenize_segmented_chat_accepts_extra_eom_boundaries():
    """For templates like gpt-oss Harmony that inject a baseline
    system/developer message, the EOM-boundary count exceeds the input
    message count by 1+. The function must accept extras and treat them
    as preamble segments rather than falling back to a single segment."""

    class _HarmonyLikeTokenizer:
        eos_token_id = 9
        unk_token_id = None

        def convert_tokens_to_ids(self, tok_str):
            return None

        def apply_chat_template(self, messages, **kwargs):
            # Template emits: <PREAMBLE_ROLE 7> ... <EOM 9>, then the
            # caller's messages each as <ROLE_TAG> ... <EOM 9>.
            ROLE = {"system": 1, "user": 2, "assistant": 3}
            out = [7, 100, 101, 9]  # preamble emitted by the template
            for m in messages:
                out.append(ROLE[m["role"]])
                out.extend(ord(c) for c in m["content"])
                out.append(9)
            return out

    tok = _HarmonyLikeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))
    # 3 EOMs in `full`: one for the template-injected preamble plus one
    # per caller message. Result: 3 segments.
    assert len(sp.segments) == 3, (
        f"expected 3 segments (1 preamble + 2 caller), got {len(sp.segments)}"
    )
    # The flatten() must still equal the input.
    assert sp.flatten() == list(full)
    # Preamble role takes the first caller-supplied role.
    assert sp.segments[0].role == "system"
    assert sp.segments[1].role == "system"  # caller's first message
    assert sp.segments[2].role == "user"  # caller's second message


class _QwenToolGroupingTokenizer:
    """Qwen3-style template: consecutive ``tool`` messages share one
    ``<|im_start|>user`` block and one end-of-message marker (9), so a turn
    with parallel tool calls has fewer EOMs than messages. A generation
    prompt ``[3, 50]`` follows the final message."""

    bos_token_id = None
    eos_token_id = 9
    unk_token_id = None

    def convert_tokens_to_ids(self, tok_str):
        return None

    def apply_chat_template(self, messages, **kwargs):
        ROLE = {"system": 1, "user": 2, "assistant": 3}
        out: list[int] = []
        for i, m in enumerate(messages):
            if m["role"] == "tool":
                if i == 0 or messages[i - 1]["role"] != "tool":
                    out.append(ROLE["user"])
                out.extend([4, *(ord(c) for c in m["content"]), 5])
                if i == len(messages) - 1 or messages[i + 1]["role"] != "tool":
                    out.append(9)
            else:
                out.append(ROLE[m["role"]])
                out.extend(ord(c) for c in m["content"])
                out.append(9)
        return out + [3, 50]


_PARALLEL_TOOL_TURN = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U"},
    {"role": "assistant", "content": "A"},
    {"role": "tool", "content": "r1"},
    {"role": "tool", "content": "r2"},
]


def test_tokenize_segmented_chat_groups_consecutive_tool_messages():
    """A turn with parallel tool calls must keep a snapshot point at the end
    of its final message. Falling back to one segment there left every later
    turn of an agent loop without a checkpoint, so each turn re-prefilled
    everything since the last single-call turn."""
    tok = _QwenToolGroupingTokenizer()
    full = tok.apply_chat_template(_PARALLEL_TOOL_TURN)
    sp = tokenize_segmented_chat(tok, _PARALLEL_TOOL_TURN, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.role for s in sp.segments] == ["system", "user", "assistant", "tool"]
    # The tool block (both results) ends just before the generation prompt.
    assert sp.final_message_end() == len(full) - 2
    assert sp.segments[-1].tokens[:-2] == [2, 4, 114, 49, 5, 4, 114, 50, 5, 9]
    assert sp.snapshot_points(0) == [(3, "system"), (len(full) - 2, "tool")]


def test_tokenize_segmented_chat_groups_three_consecutive_tool_messages():
    tok = _QwenToolGroupingTokenizer()
    messages = [*_PARALLEL_TOOL_TURN, {"role": "tool", "content": "r3"}]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.role for s in sp.segments] == ["system", "user", "assistant", "tool"]
    assert sp.final_message_end() == len(full) - 2


def test_tokenize_segmented_chat_groups_each_tool_run_separately():
    """Two parallel-call turns: each run of tool results is its own segment,
    with the assistant turn between them kept as its own segment."""
    tok = _QwenToolGroupingTokenizer()
    messages = [
        *_PARALLEL_TOOL_TURN,
        {"role": "assistant", "content": "B"},
        {"role": "tool", "content": "r3"},
        {"role": "tool", "content": "r4"},
    ]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.role for s in sp.segments] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert sp.segments[4].tokens == [3, 66, 9]
    assert sp.final_message_end() == len(full) - 2


def test_tokenize_segmented_chat_groups_tools_after_injected_preamble():
    """A template that injects a default system block (Qwen2.5 does when the
    caller sends none) and groups tool results: the preamble is the extra
    leading segment, and the roles after it stay aligned."""

    class _PreambleQwenTokenizer(_QwenToolGroupingTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return [7, 100, 9, *super().apply_chat_template(messages, **kwargs)]

    tok = _PreambleQwenTokenizer()
    messages = [
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "A"},
        {"role": "tool", "content": "r1"},
        {"role": "tool", "content": "r2"},
        {"role": "tool", "content": "r3"},
    ]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.tokens for s in sp.segments[:3]] == [[7, 100, 9], [2, 85, 9], [3, 65, 9]]
    assert [s.role for s in sp.segments] == ["user", "user", "assistant", "tool"]
    assert sp.final_message_end() == len(full) - 2


def test_tokenize_segmented_chat_falls_back_on_unexplained_eom_shortfall():
    """Fewer EOMs than messages that tool grouping does not explain still
    falls back to one segment: the roles can't be aligned safely."""
    tok = _QwenToolGroupingTokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "A"},
    ]
    full = [1, 83, 9, 2, 85, 3, 65, 9, 3, 50]  # the user message lost its EOM
    sp = tokenize_segmented_chat(tok, messages, full_tokens=full)

    assert len(sp.segments) == 1
    assert sp.snapshot_points(0) == []


class _Gemma4Tokenizer:
    """Gemma 4-style template. ``<turn|>`` (106) ends a turn and ``eos_token_id``
    is the base ``<eos>`` (1), which never appears in a prompt. Tool calls and
    their responses render inside the model turn. An assistant message that
    carries ``tool_responses`` and no content leaves that turn open, with no
    ``<turn|>`` and no generation prompt, because the model continues it. A
    following assistant message continues the same turn without reopening it.
    Mirrors the shipped ``chat_template.jinja`` of gemma-4-31b-it."""

    bos_token_id = None
    eos_token_id = 1
    unk_token_id = 3

    def convert_tokens_to_ids(self, tok_str):
        return {"<turn|>": 106}.get(tok_str, self.unk_token_id)

    def apply_chat_template(self, messages, **kwargs):
        ROLE = {"system": 10, "user": 11, "assistant": 12}
        out: list[int] = []
        prev = None
        for m in messages:
            if not (m["role"] == "assistant" and prev == "assistant"):
                out.append(ROLE[m["role"]])
            for call in m.get("tool_calls", []):
                out.extend([20, *(ord(c) for c in call), 21])
            for resp in m.get("tool_responses", []):
                out.extend([22, *(ord(c) for c in resp), 23])
            content = (m.get("content") or "").strip()
            out.extend(ord(c) for c in content)
            if content or not m.get("tool_responses"):
                out.append(106)
            prev = m["role"]
        if not messages[-1].get("tool_responses"):
            out.extend([12, 30, 31])  # <|turn>model\n<|channel>thought\n<channel|>
        return out


def _gemma4_tool_turn(call: str, resp: str, content: str = "") -> dict:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [call],
        "tool_responses": [resp],
    }


_GEMMA4_SYSTEM_USER = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "U"},
]


def test_message_boundary_token_ids_picks_up_gemma4_turn_end():
    """Gemma 4 ends a turn with ``<turn|>``, not the ``<end_of_turn>`` of
    Gemma 1-3 (which its vocabulary maps to unk). Without it a Gemma 4 prompt
    has no boundary at all, so the text path never stores a checkpoint."""
    assert _message_boundary_token_ids(_Gemma4Tokenizer()) == {1, 106}


class _GigaChat4Tokenizer:
    """GigaChat 4-style template. A message ends with ``<|message_sep|>\\n\\n``
    (one token, 201, newlines included); ``eos_token_id`` is ``</s>`` (2),
    which a prompt never contains. Declared tools render as an extra
    ``function descriptions`` turn after the system message, and consecutive
    tool results share one ``function result`` turn."""

    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = None

    def convert_tokens_to_ids(self, tok_str):
        return {"<|message_sep|>\n\n": 201}.get(tok_str, self.unk_token_id)

    def render(self, messages, tools=False):
        ROLE = {"system": 10, "user": 11, "assistant": 12, "tool": 13}
        out = [1]
        prev = None
        for k, m in enumerate(messages):
            if m["role"] == "tool" and prev == "tool":
                out.pop()  # the run's separator moves after this result
            else:
                out.append(ROLE[m["role"]])
            out.extend(ord(c) for c in m["content"])
            out.append(201)
            if tools and k == 0:
                out.extend([14, 99, 201])  # function descriptions turn
            prev = m["role"]
        return out + [12, 30]  # assistant<|role_sep|>\n<think>


def test_message_boundary_token_ids_picks_up_gigachat4_message_sep():
    """Without it the only boundary token is ``</s>``, which no prompt
    contains: every request falls back to one segment and stores nothing."""
    assert _message_boundary_token_ids(_GigaChat4Tokenizer()) == {2, 201}


def test_tokenize_segmented_chat_gigachat4_tool_round():
    tok = _GigaChat4Tokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "r1"},
        {"role": "tool", "content": "r2"},
    ]
    full = tok.render(messages, tools=True)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert sp.flatten() == full
    # system, function descriptions, user, assistant, one tool run.
    assert len(sp.segments) == 5
    assert sp.final_message_end() == len(full) - 2
    assert full[sp.final_message_end() - 1] == 201


def test_tokenize_segmented_chat_gemma4_first_turn_ends_at_user_message():
    tok = _Gemma4Tokenizer()
    full = tok.apply_chat_template(_GEMMA4_SYSTEM_USER)
    sp = tokenize_segmented_chat(tok, _GEMMA4_SYSTEM_USER, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.role for s in sp.segments] == ["system", "user"]
    assert sp.final_message_end() == len(full) - 3


def test_tokenize_segmented_chat_keeps_gemma4_open_tool_turn():
    """After a tool call the prompt ends inside the still-open model turn: no
    ``<turn|>`` and no generation prompt. The next request extends the whole
    prompt, so the open turn is the final segment, and its deepest snapshot
    is just before the token the drive leaves to stream_generate. Falling
    back to one segment here left the pure-rotating drive unused, so no
    Gemma 4 agent turn ever stored a checkpoint."""
    tok = _Gemma4Tokenizer()
    messages = [*_GEMMA4_SYSTEM_USER, _gemma4_tool_turn("c1", "r1")]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.role for s in sp.segments] == ["system", "user", "assistant"]
    assert sp.segments[-1].tokens == [12, 20, 99, 49, 21, 22, 114, 49, 23]
    assert sp.trailing_tokens == 1
    assert sp.final_message_end() == len(full) - 1
    assert sp.snapshot_points(0) == [(3, "system"), (len(full) - 1, "assistant")]
    assert sp.snapshot_points(6) == [(len(full) - 1, "assistant")]


def test_gemma4_open_turn_snapshot_is_a_prefix_of_the_next_round():
    """Each tool round extends the open turn verbatim, so the round's deepest
    checkpoint lets the next round prefill only the new call and response.
    Snapshotting only up to the user message re-prefilled the whole open
    turn, every earlier call and response, on every round."""
    tok = _Gemma4Tokenizer()
    round1 = [*_GEMMA4_SYSTEM_USER, _gemma4_tool_turn("c1", "r1")]
    round2 = [
        *_GEMMA4_SYSTEM_USER,
        _gemma4_tool_turn("c1", "r1", content="\n"),
        _gemma4_tool_turn("c2", "r2"),
    ]
    full1 = tok.apply_chat_template(round1)
    full2 = tok.apply_chat_template(round2)
    sp1 = tokenize_segmented_chat(tok, round1, full_tokens=list(full1))

    ((deepest, role),) = sp1.snapshot_points(6)
    assert (deepest, role) == (len(full1) - 1, "assistant")
    assert full2[:deepest] == full1[:deepest]

    sp2 = tokenize_segmented_chat(tok, round2, full_tokens=list(full2))
    assert sp2.snapshot_points(deepest) == [(len(full2) - 1, "assistant")]


def test_tokenize_segmented_chat_gemma4_open_turn_spans_continued_messages():
    """Each later tool round is another assistant message that continues the
    same open model turn, with no ``<turn|>`` between them (the converter's
    ``"\\n"`` placeholder trims to nothing), so they share one segment."""
    tok = _Gemma4Tokenizer()
    messages = [
        *_GEMMA4_SYSTEM_USER,
        _gemma4_tool_turn("c1", "r1", content="\n"),
        _gemma4_tool_turn("c2", "r2"),
    ]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.role for s in sp.segments] == ["system", "user", "assistant"]
    assert sp.segments[-1].tokens[0] == 12
    assert sp.trailing_tokens == 1


def test_tokenize_segmented_chat_gemma4_closed_round_keeps_its_own_segment():
    """A round whose message has content closes the turn with ``<turn|>``; the
    open round after it is then its own segment, with every role aligned."""
    tok = _Gemma4Tokenizer()
    messages = [
        *_GEMMA4_SYSTEM_USER,
        _gemma4_tool_turn("c1", "r1", content="A"),
        _gemma4_tool_turn("c2", "r2"),
    ]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert sp.flatten() == full
    assert [s.role for s in sp.segments] == ["system", "user", "assistant", "assistant"]
    assert sp.segments[2].tokens[-1] == 106
    assert sp.trailing_tokens == 1


def test_tokenize_segmented_chat_open_turn_without_any_boundary_falls_back():
    tok = _Gemma4Tokenizer()
    messages = [_gemma4_tool_turn("c1", "r1")]
    full = tok.apply_chat_template(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=list(full))

    assert len(sp.segments) == 1
    assert sp.snapshot_points(0) == []


def test_tokenize_segmented_chat_returns_one_segment_per_message():
    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    sp = tokenize_segmented_chat(tok, messages)
    assert isinstance(sp, SegmentedPrompt)
    assert len(sp.segments) == 2
    assert sp.segments[0].role == "system"
    assert sp.segments[1].role == "user"
    # System segment tokens = [1, 'A', 'B', 9] = [1, 65, 66, 9]
    assert sp.segments[0].tokens == [1, 65, 66, 9]
    # User segment tokens = [2, 'C', 'D', 9]
    assert sp.segments[1].tokens == [2, 67, 68, 9]


def test_tokenize_segmented_chat_flatten_matches_full_apply():
    """The concatenation of per-segment tokens must equal a full template
    application on all messages at once. If this fails the segment boundaries
    are off and snapshots would be misaligned."""
    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
        {"role": "assistant", "content": "EF"},
        {"role": "user", "content": "GH"},
    ]
    sp = tokenize_segmented_chat(tok, messages)
    full = tok.apply_chat_template(messages)
    assert sp.flatten() == full


def test_setup_prompt_cache_drives_segments_when_lm_uses_checkpoint_path(monkeypatch):
    """When lm.uses_checkpoint_persistence is True and messages+tokenizer
    are provided, _setup_prompt_cache routes through the checkpoint path
    and the returned suffix is the one-token tail."""
    from applerum.engine import inference as inference_mod
    from applerum.engine.inference import _setup_prompt_cache

    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    full_tokens = tok.apply_chat_template(messages)
    model = _DummyModel()
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=model,
        tokenizer=tok,
        prompt_cache_store=PromptCacheStore(max_slots=4),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )
    # Patch _make_prompt_cache_for_lm to return a plain [KVCache()] for the
    # dummy model (avoids needing a real mlx-lm model object).
    monkeypatch.setattr(
        inference_mod, "_make_prompt_cache_for_lm", lambda m: [KVCache()]
    )
    gen_kwargs: dict = {}
    cs = asyncio.run(
        _setup_prompt_cache(
            lm,
            "ignored",
            gen_kwargs,
            prompt_tokens=full_tokens,
            cache_id="test",
            messages=messages,
            tokenizer=tok,
        )
    )
    # Cold start: drive ran both segments, returned single-token suffix.
    assert cs.cache_setup_done is True
    assert isinstance(cs.prompt, list) and len(cs.prompt) == 1
    assert cs.prompt[0] == full_tokens[-1]
    assert gen_kwargs["prompt_cache"] is not None
    assert cs.cache_read_tokens == 0
    assert cs.cache_creation_tokens == len(full_tokens)


def test_deferred_checkpoint_prefill_records_its_time_and_tokens(monkeypatch):
    """The drive replaces mlx-lm's prefill, so mlx-lm's prompt_tps covers only
    the last token. The deferred closure must record the drive's own wall time
    and token count, or the server reports a 30 s prefill as ~0.1 s."""
    from applerum.engine import inference as inference_mod
    from applerum.engine.inference import _setup_prompt_cache

    clock = {"ns": 0}

    class _OneSecondPerForward(_DummyModel):
        def __call__(self, tokens, cache=None):
            clock["ns"] += 1_000_000_000
            return super().__call__(tokens, cache=cache)

    import time as _real_time

    class _FakeClockTime:
        """inference.py's ``time`` with only perf_counter_ns faked, so the
        patch can't reach any other module's clock."""

        def __getattr__(self, name):
            return getattr(_real_time, name)

        @staticmethod
        def perf_counter_ns():
            return clock["ns"]

    monkeypatch.setattr(inference_mod, "time", _FakeClockTime())
    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    full_tokens = tok.apply_chat_template(messages)
    model = _OneSecondPerForward()
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=model,
        tokenizer=tok,
        prompt_cache_store=PromptCacheStore(max_slots=4),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )
    monkeypatch.setattr(
        inference_mod, "_make_prompt_cache_for_lm", lambda m: [KVCache()]
    )

    async def _go():
        cs = await _setup_prompt_cache(
            lm,
            "ignored",
            {},
            prompt_tokens=full_tokens,
            cache_id="test",
            messages=messages,
            tokenizer=tok,
        )
        assert cs.deferred_prefill_timing is not None
        assert cs.deferred_prefill_timing.duration_ns == 0  # nothing ran yet
        cs.deferred_prefill(None)
        return cs

    cs = asyncio.run(_go())
    assert len(model.calls) > 0
    assert cs.deferred_prefill_timing.duration_ns == len(model.calls) * 1_000_000_000
    # Cold start: everything except the last token, which mlx-lm prefills.
    assert cs.deferred_prefill_timing.tokens == len(full_tokens) - 1


def test_cancelled_checkpoint_drive_claims_no_tokens(monkeypatch):
    """A cancel makes the drive return early with only a prefix prefilled.
    Its time is real, but claiming the whole span as prefilled tokens would
    report a fictitious prefill rate for a request that never finished."""
    from applerum.engine import inference as inference_mod
    from applerum.engine.inference import _setup_prompt_cache

    monkeypatch.setattr(inference_mod, "_PREFILL_CHUNK", 2)
    cancel = threading.Event()

    class _CancelAfterFirst(_DummyModel):
        def __call__(self, tokens, cache=None):
            out = super().__call__(tokens, cache=cache)
            cancel.set()
            return out

    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "ABCDEF"},
        {"role": "user", "content": "GH"},
    ]
    full_tokens = tok.apply_chat_template(messages)
    model = _CancelAfterFirst()
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=model,
        tokenizer=tok,
        prompt_cache_store=PromptCacheStore(max_slots=4),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )
    monkeypatch.setattr(
        inference_mod, "_make_prompt_cache_for_lm", lambda m: [KVCache()]
    )

    async def _go():
        cs = await _setup_prompt_cache(
            lm,
            "ignored",
            {},
            prompt_tokens=full_tokens,
            cache_id="test",
            messages=messages,
            tokenizer=tok,
        )
        cs.deferred_prefill(cancel)
        return cs

    cs = asyncio.run(_go())
    assert len(model.calls) == 1  # the cancel cut the drive short
    assert cs.deferred_prefill_timing.tokens == 0


def test_drive_does_not_snapshot_last_segment_boundary():
    """The last segment's KV depth is N-1 (the trailing token is reserved
    for stream_generate); storing a checkpoint with tokens length N would
    misalign future warm-starts (KV state would lag the claimed depth by 1)."""
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3], role="system"),
            Segment(tokens=[4, 5], role="user"),
        ]
    )
    cache = [KVCache()]
    _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
    )
    # System boundary (3 tokens) is snapshotted; last boundary (5 tokens) is not.
    assert store.fetch_nearest([1, 2, 3, 99]) is not None, (
        "system-boundary checkpoint must be present"
    )
    # A query whose prefix exactly matches the full flat tokens must NOT
    # find a 5-token checkpoint — that would mean the bug is back.
    hit = store.fetch_nearest([1, 2, 3, 4, 5, 99])
    assert hit is not None
    state, _ = hit
    assert len(state.tokens) == 3, (
        f"expected 3-token (system) checkpoint as deepest hit, got "
        f"{len(state.tokens)}-token checkpoint — last-segment snapshot bug"
    )


def test_store_prompt_cache_after_generation_is_noop_for_checkpoint_path():
    """With uses_checkpoint_persistence=True, the post-generation store
    must not write to the cache store."""
    store = PromptCacheStore(max_slots=4)
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=None,
        tokenizer=None,
        prompt_cache_store=store,
        uses_checkpoint_persistence=True,
    )
    # Build a minimal call — only the early-return path is exercised, so
    # most args can be no-ops.  The real signature uses gen_kwargs (not
    # prompt_cache directly).
    asyncio.run(
        _store_prompt_cache_after_generation(
            lm=lm,
            gen_kwargs={"prompt_cache": [KVCache()]},
            full_prompt_tokens=[1, 2, 3],
            generated_tokens=[4],
            eval_count=1,
            cache_id="test",
        )
    )
    assert len(store) == 0


def test_message_boundary_token_ids_returns_eos_token_id():
    """_message_boundary_token_ids should return {eos_token_id} when set."""
    tok = _FakeTokenizer()
    assert _message_boundary_token_ids(tok) == {9}


def test_message_boundary_token_ids_returns_empty_when_none():
    """_message_boundary_token_ids should return empty set when eos_token_id is None."""

    class _NoEos:
        eos_token_id = None

    assert _message_boundary_token_ids(_NoEos()) == set()


def test_message_boundary_token_ids_picks_up_harmony_end_token():
    """For gpt-oss / Harmony format, eos_token_id is <|return|> (end of
    generation, never in input prompts). The actual per-message marker
    is <|end|>. The helper must include any known per-template marker
    that the tokenizer can resolve to a real (non-UNK) token id."""

    class _HarmonyTokenizer:
        eos_token_id = 200002  # <|return|>
        unk_token_id = None

        def convert_tokens_to_ids(self, tok_str):
            mapping = {
                "<|end|>": 200007,
                "<end_of_turn>": None,  # not present in this template
            }
            return mapping.get(tok_str)

    ids = _message_boundary_token_ids(_HarmonyTokenizer())
    assert ids == {200002, 200007}, (
        f"expected eos + <|end|>, got {ids} — Harmony-format models won't "
        f"see message boundaries without the extra lookup"
    )


def test_message_boundary_token_ids_skips_unk_lookups():
    """Tokenizers return unk_token_id for unknown strings — these must
    NOT pollute the boundary set."""

    class _UnkReturningTokenizer:
        eos_token_id = 9
        unk_token_id = 0

        def convert_tokens_to_ids(self, _):
            return self.unk_token_id

    ids = _message_boundary_token_ids(_UnkReturningTokenizer())
    assert ids == {9}, f"unk leaked into boundary set: {ids}"


def test_tokenize_segmented_chat_falls_back_when_no_eos():
    """Without eos_token_id, falls back to a single segment."""

    class _NoEosTok:
        eos_token_id = None

        def apply_chat_template(self, messages, **kwargs):
            out = []
            for m in messages:
                out.extend(ord(c) for c in m["content"])
            return out

    tok = _NoEosTok()
    messages = [
        {"role": "system", "content": "Hi"},
        {"role": "user", "content": "Bye"},
    ]
    sp = tokenize_segmented_chat(tok, messages)
    assert len(sp.segments) == 1
    assert sp.segments[0].role == "user"
    assert sp.flatten() == tok.apply_chat_template(messages)


def test_tokenize_segmented_chat_handles_batchencoding_dict_return():
    """Some tokenizers return a BatchEncoding mapping with input_ids,
    not a flat list. The helper must extract input_ids transparently."""

    class _DictReturnTok:
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            # Encode the same way as _FakeTokenizer but wrap in a dict
            # to mimic a BatchEncoding-like return.
            ROLE = {"system": 1, "user": 2, "assistant": 3}
            out = []
            for m in messages:
                out.append(ROLE[m["role"]])
                out.extend(ord(c) for c in m["content"])
                out.append(9)
            return {"input_ids": out, "attention_mask": [1] * len(out)}

    tok = _DictReturnTok()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    sp = tokenize_segmented_chat(tok, messages)
    assert len(sp.segments) == 2
    assert sp.flatten() == [1, 65, 66, 9, 2, 67, 68, 9]


def test_tokenize_segmented_chat_handles_nested_list_return():
    """Some tokenizers return a batch-of-1 nested list. Unwrap it."""

    class _NestedListTok:
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            ROLE = {"system": 1, "user": 2}
            out = []
            for m in messages:
                out.append(ROLE[m["role"]])
                out.extend(ord(c) for c in m["content"])
                out.append(9)
            return [out]  # batch dim of 1

    tok = _NestedListTok()
    messages = [{"role": "system", "content": "X"}, {"role": "user", "content": "Y"}]
    sp = tokenize_segmented_chat(tok, messages)
    assert len(sp.segments) == 2
    assert sp.flatten() == [1, ord("X"), 9, 2, ord("Y"), 9]


def test_tokenize_segmented_chat_full_tokens_bypasses_apply_chat_template():
    """When full_tokens is provided, the function MUST use those tokens
    directly and not call apply_chat_template — the caller's tokenization
    is authoritative.

    This regression test guards against the BOS-handling mismatch where
    apply_chat_template(tokenize=True) and tokenize_for_cache produce
    different leading-token sequences on tokenizers like Llama 3's,
    which would silently disable the checkpoint path for every request.
    """

    class _BosMismatchTok:
        """Returns a token list with one extra leading token when called
        directly — simulates the apply_chat_template-vs-tokenize_for_cache
        BOS mismatch."""

        eos_token_id = 9
        applied = False

        def apply_chat_template(self, messages, **kwargs):
            type(self).applied = True
            ROLE = {"system": 1, "user": 2}
            out = [999]  # leading BOS that the caller's tokenization lacks
            for m in messages:
                out.append(ROLE[m["role"]])
                out.extend(ord(c) for c in m["content"])
                out.append(9)
            return out

    tok = _BosMismatchTok()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    # Caller passes its own tokenization WITHOUT the leading 999.
    caller_tokens = [1, 65, 66, 9, 2, 67, 68, 9]
    sp = tokenize_segmented_chat(tok, messages, full_tokens=caller_tokens)
    assert tok.applied is False, (
        "apply_chat_template must not be called when full_tokens is provided"
    )
    assert sp.flatten() == caller_tokens, (
        "segments must reconstruct exactly the caller's tokens"
    )
    assert len(sp.segments) == 2


def test_tokenize_segmented_chat_coerces_arraylike_to_list_of_int():
    """Tokenizers that return numpy-style array-likes (anything with
    int elements) must NOT silently fall back to an empty segment."""

    class _IntArray:
        """Minimal array-like: iterable + indexable + len, returns ints."""

        def __init__(self, data):
            self._data = data

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

        def __getitem__(self, i):
            return self._data[i]

    class _ArrayLikeTok:
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            ROLE = {"system": 1, "user": 2}
            out = []
            for m in messages:
                out.append(ROLE[m["role"]])
                out.extend(ord(c) for c in m["content"])
                out.append(9)
            return _IntArray(out)

    tok = _ArrayLikeTok()
    messages = [{"role": "system", "content": "AB"}, {"role": "user", "content": "CD"}]
    sp = tokenize_segmented_chat(tok, messages)
    assert len(sp.segments) == 2, (
        "array-like tokenizer output must be coerced, not dropped"
    )
    assert sp.flatten() == [1, 65, 66, 9, 2, 67, 68, 9]


def test_tokenize_segmented_chat_returns_empty_segment_for_unrecognised_shape():
    """Anything we can't unpack to list[int] becomes an empty single
    segment so the caller's prompt_tokens != segmented.flatten() check
    catches it cleanly."""

    class _StringReturnTok:
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            return "not a token list"

    tok = _StringReturnTok()
    sp = tokenize_segmented_chat(tok, [{"role": "user", "content": "hi"}])
    assert len(sp.segments) == 1
    assert sp.segments[0].tokens == []


@pytest.mark.slow
@pytest.mark.real_model
def test_tokenize_segmented_chat_real_qwen3_5_template():
    """Real-template test: Qwen3.5 chat template should produce one
    segment per message, with token boundaries at <|im_end|> positions."""
    try:
        from mlx_lm import load

        _, tok = load("mlx-community/Qwen3.5-0.8B-MLX-4bit")
    except Exception as e:
        pytest.skip(f"model not available: {e}")
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello."},
    ]
    sp = tokenize_segmented_chat(
        tok, messages, tokenize=True, add_generation_prompt=True
    )
    assert len(sp.segments) == 2
    assert sp.segments[0].role == "system"
    assert sp.segments[1].role == "user"
    # Flatten must match full tokenization.
    full = list(
        tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    )
    assert sp.flatten() == full


def test_setup_prompt_cache_single_segment_request_still_uses_existing_checkpoint(
    monkeypatch,
):
    """Regression for aider Finding on aabc3aa: a single-message request
    that is a strict extension of a previously-stored checkpoint must
    still warm-start. The previous code short-circuited on the
    single-segment guard before consulting fetch_nearest, so
    single-message requests got zero benefit from existing checkpoints.
    """
    from applerum.engine.inference import _setup_prompt_cache
    from applerum.engine.model_manager import LoadedModel
    from applerum.engine.prompt_cache.checkpoint import (
        snapshot_cache_for_persistence,
    )
    from applerum.engine.prompt_cache.state import CachedPromptState
    from applerum.engine.prompt_cache.store import PromptCacheStore

    tok = _FakeTokenizer()
    # Single-message request: just one user turn — yields 1 segment under
    # the EOM split.
    messages = [{"role": "user", "content": "EXTRA"}]
    full_tokens = tok.apply_chat_template(messages)
    # Pre-populate the store with a checkpoint that is a strict prefix
    # of `full_tokens`. (In real usage this came from an earlier multi-
    # segment request that shared the prefix.)
    store = PromptCacheStore(max_slots=4)
    prefix_len = 3
    stored_cache = [KVCache()]
    stored_cache[0].update_and_fetch(
        mx.zeros((1, 1, prefix_len, 4)), mx.zeros((1, 1, prefix_len, 4))
    )
    store.insert_checkpoint(
        CachedPromptState(
            tokens=full_tokens[:prefix_len],
            cache=snapshot_cache_for_persistence(stored_cache, eager_eval=False),
            cache_type="system",
            is_checkpoint=True,
        )
    )

    model = _DummyModel()
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=model,
        tokenizer=tok,
        prompt_cache_store=store,
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )
    monkeypatch.setattr(
        "applerum.engine.inference._make_prompt_cache_for_lm",
        lambda lm: [KVCache()],
    )
    gen_kwargs: dict = {}
    cs = asyncio.run(
        _setup_prompt_cache(
            lm,
            "ignored",
            gen_kwargs,
            prompt_tokens=full_tokens,
            cache_id="test",
            messages=messages,
            tokenizer=tok,
        )
    )
    assert cs.cache_setup_done is True
    assert cs.cache_read_tokens == prefix_len, (
        f"expected cache_read={prefix_len} (warm-start), got "
        f"{cs.cache_read_tokens} — single-segment request didn't take "
        f"the hit"
    )
    # The drive is deferred to the generation worker thread now; run it
    # explicitly before asserting on its side effects.
    cs.deferred_prefill(None)
    # Drive should have run on the un-covered tokens only.
    assert len(model.calls) == 1
    assert model.calls[0] == full_tokens[prefix_len : len(full_tokens) - 1], (
        "drive should process only tokens between hit_depth and the "
        "reserved trailing token"
    )


class _MixedRotatingArraysModel:
    """Dummy model for Qwen3-Next-style mixed RotatingKVCache + ArraysCache
    layouts (#396).  Advances each layer per its real update API so the
    checkpoint snapshot captures meaningful state.
    """

    def __init__(self):
        self.calls: list[list[int]] = []

    def __call__(self, tokens, cache=None):
        self.calls.append(list(tokens.flatten().tolist()))
        S = tokens.shape[-1]
        for layer in cache:
            if isinstance(layer, RotatingKVCache):
                keys = mx.zeros((1, 1, S, 4))
                values = mx.zeros((1, 1, S, 4))
                layer.update_and_fetch(keys, values)
            elif isinstance(layer, ArraysCache):
                # Simulate SSM state evolution: overwrite each slot with a
                # tensor whose values encode how many tokens have flowed
                # through.  The exact values don't matter for the round-trip
                # check — what matters is that deepcopy + continued mutation
                # works without crashing.
                for i in range(len(layer.cache)):
                    prev = layer.cache[i]
                    base = mx.ones((1, 4, 8)) * float(S)
                    layer.cache[i] = base if prev is None else prev + base
        return mx.zeros((1, S, 32))


def test_drive_handles_mixed_rotating_arrays_layout():
    """Regression for #396 (Qwen3-Next mixed layout).

    The checkpoint path must drive prefill correctly over a layer list
    that mixes RotatingKVCache (SWA) and ArraysCache (Gated-DeltaNet SSM)
    in alternating order.  ``snapshot_cache_for_persistence`` deepcopies
    each layer independently, so the joint snapshot survives a continued
    forward pass on the snapshot without disturbing the original.
    """
    from applerum.engine.prompt_cache.checkpoint import (
        snapshot_cache_for_persistence,
    )

    model = _MixedRotatingArraysModel()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3, 4], role="system"),
            Segment(tokens=[5, 6], role="user"),
        ]
    )
    cache = [
        RotatingKVCache(max_size=32, keep=2),
        ArraysCache(2),
        RotatingKVCache(max_size=32, keep=2),
    ]
    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
    )
    # Two segments: one model call per uncovered segment, last token
    # reserved for stream_generate's decode init.
    assert model.calls == [[1, 2, 3, 4], [5]]
    assert suffix == [6]
    # System-boundary checkpoint should be in the store; final-boundary
    # snapshot is deliberately skipped (see test above).
    hit = store.fetch_nearest([1, 2, 3, 4, 5, 6, 99])
    assert hit is not None
    state, _ = hit
    assert len(state.tokens) == 4, "deepest hit should be the system boundary"
    # Round-trip: warm-start by deepcopying the stored snapshot and feeding
    # one more token.  This is what _setup_via_checkpoint_path does for a
    # request whose prompt strictly extends the stored prefix.
    warm = snapshot_cache_for_persistence(state.cache, eager_eval=True)
    assert [type(layer).__name__ for layer in warm] == [
        "RotatingKVCache",
        "ArraysCache",
        "RotatingKVCache",
    ]
    # Rotating layers carry the snapshot's offset; arrays slots are populated.
    rotating_layers = [layer for layer in warm if isinstance(layer, RotatingKVCache)]
    assert all(layer.offset == 4 for layer in rotating_layers)
    arrays_layer = next(layer for layer in warm if isinstance(layer, ArraysCache))
    assert all(slot is not None for slot in arrays_layer.cache)
    # Drive the uncovered tail through the warmed cache.
    warm_model = _MixedRotatingArraysModel()
    suffix2 = _drive_segmented_prefill(
        model=warm_model,
        segmented=sp,
        cache=warm,
        insert_checkpoint=PromptCacheStore(max_slots=4).insert_checkpoint,
        already_covered_tokens=4,
    )
    # Only the user segment's prefill tokens get fed; the trailing token
    # is reserved.
    assert warm_model.calls == [[5]]
    assert suffix2 == [6]
    assert all(layer.offset == 5 for layer in rotating_layers)


def test_drive_uses_two_chunks_and_one_snapshot_for_multi_segment_request():
    """Regression for chunking-induced GDN drift (issue: Qwen3.6 MoE
    repetition on 2nd request).

    For a multi-turn prompt the drive must:
      - feed the uncovered prefix up to the deepest interior message
        boundary in ONE model call,
      - take ONE snapshot there,
      - feed the rest (up to the reserved trailing token) in ONE more
        model call.

    Per-segment chunking is what was causing the bug: mlx-lm's
    ``gated_delta_kernel`` is not exactly chunking-invariant, and the
    error compounded with conversation depth until MoE routing
    thresholds were crossed.
    """
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    # 4 segments — sys (covered by an earlier hit), user1, asst1, user2.
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3], role="system"),
            Segment(tokens=[4, 5, 6], role="user"),
            Segment(tokens=[7, 8, 9, 10], role="assistant"),
            Segment(tokens=[11, 12, 13], role="user"),
        ]
    )
    cache = [KVCache()]
    cache[0].update_and_fetch(mx.zeros((1, 1, 3, 4)), mx.zeros((1, 1, 3, 4)))
    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
        already_covered_tokens=3,
    )
    # Deepest interior boundary > 3 and < 13 is the assistant boundary (10).
    # Chunk 1: tokens [4..10) = [4,5,6,7,8,9,10].
    # Chunk 2: tokens [10..12) = [11,12]  (13 reserved for stream_generate).
    assert model.calls == [[4, 5, 6, 7, 8, 9, 10], [11, 12]], (
        "drive must chunk the uncovered tail at the deepest interior "
        "boundary only, not per segment"
    )
    assert suffix == [13]
    # Only ONE snapshot, taken at the assistant boundary (depth 10).
    assert len(store) == 1, (
        f"expected exactly one snapshot at the deepest interior boundary, "
        f"got {len(store)}"
    )
    hit = store.fetch_nearest([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99])
    assert hit is not None
    state, _ = hit
    assert len(state.tokens) == 10, (
        f"snapshot should be at the assistant boundary (depth 10), "
        f"got {len(state.tokens)}"
    )
    assert state.cache_type == "assistant"


def test_drive_no_snapshot_when_only_final_segment_remains():
    """Warm-start where everything but the final segment is already covered
    yields a single chunk and zero snapshots — there is no usable interior
    boundary strictly less than ``len(flat)``."""
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3], role="system"),
            Segment(tokens=[4, 5, 6], role="user"),
            Segment(tokens=[7, 8, 9], role="assistant"),
            Segment(tokens=[10, 11, 12], role="user"),
        ]
    )
    cache = [KVCache()]
    cache[0].update_and_fetch(mx.zeros((1, 1, 9, 4)), mx.zeros((1, 1, 9, 4)))
    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
        already_covered_tokens=9,  # end of assistant
    )
    # Single chunk = [10, 11] (12 reserved). No snapshot.
    assert model.calls == [[10, 11]]
    assert suffix == [12]
    assert len(store) == 0


def test_drive_cancel_mid_chunk1_does_not_insert_partial_checkpoint(monkeypatch):
    """#761 item 1: a cancel between chunk-1 sub-chunks must not store the
    partially-filled cache under the full ``flat[:deepest_boundary]`` key.

    Otherwise a retry warm-starts with ``already_covered == boundary`` while
    the cache only holds a prefix, and the skipped context is never prefilled.
    """
    import applerum.engine.inference as inf

    monkeypatch.setattr(inf, "_PREFILL_CHUNK", 2)
    cancel = threading.Event()

    class _CancelAfterFirst(_DummyModel):
        def __call__(self, tokens, cache=None):
            out = super().__call__(tokens, cache=cache)
            cancel.set()
            return out

    model = _CancelAfterFirst()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3, 4, 5, 6], role="system"),
            Segment(tokens=[7, 8], role="user"),
        ]
    )
    cache = [KVCache()]
    _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
        cancel_event=cancel,
    )
    # Only the first sub-chunk ran before the cancel was observed.
    assert model.calls == [[1, 2]]
    assert len(store) == 0


def test_insert_checkpoint_refuses_cache_shorter_than_key():
    """#761 item 1 guard: a checkpoint whose KV depth disagrees with its token
    key is refused rather than served as covering the whole key."""
    from applerum.engine.prompt_cache.state import CachedPromptState

    store = PromptCacheStore(max_slots=8)
    layer = KVCache()
    layer.update_and_fetch(mx.zeros((1, 1, 2, 4)), mx.zeros((1, 1, 2, 4)))
    store.insert_checkpoint(
        CachedPromptState(tokens=[1, 2, 3, 4], cache=[layer], is_checkpoint=True)
    )
    assert len(store) == 0
    store.insert_checkpoint(
        CachedPromptState(tokens=[1, 2], cache=[layer], is_checkpoint=True)
    )
    assert len(store) == 1


def test_fetch_nearest_drops_checkpoint_shorter_than_key():
    """#766 review: entries that bypass insert_checkpoint (disk restore, spills
    from before the guard) must not be served as covering their whole key."""
    from applerum.engine.prompt_cache.state import CachedPromptState

    store = PromptCacheStore(max_slots=8)
    layer = KVCache()
    layer.update_and_fetch(mx.zeros((1, 1, 2, 4)), mx.zeros((1, 1, 2, 4)))
    cid = store._checkpoint_cache_id([1, 2, 3, 4])
    store.set(
        cid, CachedPromptState(tokens=[1, 2, 3, 4], cache=[layer], is_checkpoint=True)
    )
    assert store.fetch_nearest([1, 2, 3, 4, 5, 6]) is None
    assert len(store) == 0


def test_drive_subchunks_pure_rotating_prefill(monkeypatch):
    """Pure sliding-window layouts (Gemma 3/4, gpt-oss) used to be prefilled
    in one forward. On the generation stream a chunked prefill matches it to
    bf16 noise (Gemma 4 at 19k tokens: KL 3.6e-7, identical greedy output), and
    one forward made the sliding layers attend over the whole prompt: a 19k
    Gemma 4 prefill took 54 s instead of 29 s."""
    import applerum.engine.inference as inf

    monkeypatch.setattr(inf, "_PREFILL_CHUNK", 2)
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(segments=[Segment(tokens=[1, 2, 3, 4, 5, 6, 7], role="user")])

    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=[RotatingKVCache(max_size=4, keep=0)],
        insert_checkpoint=store.insert_checkpoint,
    )

    assert model.calls == [[1, 2], [3, 4], [5, 6]]
    assert suffix == [7]


def test_drive_pure_rotating_cold_start_keeps_the_usual_checkpoints():
    """A pure sliding-window layout snapshots where every other layout does:
    the system prompt and the end of the final message. Its old snapshot of
    the whole prompt included the generation prompt, which the next turn
    replaces, so turn 2 of every conversation missed the cache."""
    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    flat = _prompt_with_generation_suffix(messages)
    end_of_system = len(tok.apply_chat_template(messages[:1]))
    end_of_user = len(tok.apply_chat_template(messages))
    sp = tokenize_segmented_chat(tok, messages, full_tokens=flat)
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)

    _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=[RotatingKVCache(max_size=4, keep=0)],
        insert_checkpoint=store.insert_checkpoint,
    )

    assert model.calls == [
        flat[:end_of_system],
        flat[end_of_system:end_of_user],
        flat[end_of_user:-1],
    ]
    hit = store.fetch_nearest(flat[:end_of_user] + [3, 99])
    assert hit is not None
    assert hit[0].tokens == flat[:end_of_user]
    assert len(store) == 2


def test_drive_pure_rotating_cancel_before_prefill_skips_snapshot():
    cancel = threading.Event()
    cancel.set()
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    sp = SegmentedPrompt(
        segments=[
            Segment(tokens=[1, 2, 3], role="system"),
            Segment(tokens=[4, 5], role="user"),
        ]
    )
    _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=[RotatingKVCache(max_size=64, keep=0)],
        insert_checkpoint=store.insert_checkpoint,
        cancel_event=cancel,
    )
    assert model.calls == []
    assert len(store) == 0


def test_async_mlx_stream_skips_generation_after_cancelled_prefill(monkeypatch):
    """#766 review: a cancel during the deferred prefill must not go on to
    decode from a cache that covers only a prefix of the prompt."""
    import applerum.utils.streaming as streaming_mod

    generated: list[int] = []

    def fake_stream_generate(model, tokenizer, **kwargs):
        generated.append(1)
        yield from ()

    monkeypatch.setattr("mlx_lm.stream_generate", fake_stream_generate)

    def deferred(cancel_event):
        cancel_event.set()  # client disconnected mid-prefill

    async def _go():
        stream = streaming_mod.async_mlx_stream(
            object(), object(), [1], max_tokens=4, deferred_prefill=deferred
        )
        async for _tok in stream:
            pass
        await stream.drain_and_join()

    asyncio.run(_go())
    assert generated == []


def test_checkpoint_kv_depth_unknown_when_layers_disagree():
    """#766 review: a layout whose offset-bearing layers disagree (e.g. a
    model-specific cache with a different offset meaning) must not make every
    checkpoint insert be refused; the guard only applies to a clear depth."""
    from applerum.engine.prompt_cache.store import _checkpoint_kv_depth

    a, b = SimpleNamespace(offset=4), SimpleNamespace(offset=2)
    assert _checkpoint_kv_depth([a, a]) == 4
    assert _checkpoint_kv_depth([a, b]) is None
    assert _checkpoint_kv_depth([SimpleNamespace(), a]) == 4


# The template's generation prompt after the final message's end marker
# (Qwen: "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"). Real requests
# always end with one; next turn it is replaced by the assistant's reply.
_GEN_PROMPT = [3, 50]


def _prompt_with_generation_suffix(messages):
    return _FakeTokenizer().apply_chat_template(messages) + _GEN_PROMPT


def test_checkpoint_path_next_turn_reuses_whole_previous_final_message(monkeypatch):
    """Each turn must leave a checkpoint covering its final message, so the
    next turn only prefills what is new (the reply and the next message).

    Before the fix the only snapshot was taken at the *start* of the final
    message, and a single-message request took none at all: turn 2 of a chat
    re-prefilled the whole first message, and every later turn re-prefilled
    the previous turn's final message (in an agent loop, the tool result).
    """
    from applerum.engine import inference as inference_mod
    from applerum.engine.inference import _setup_prompt_cache

    monkeypatch.setattr(
        inference_mod, "_make_prompt_cache_for_lm", lambda m: [KVCache()]
    )
    tok = _FakeTokenizer()
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=_DummyModel(),
        tokenizer=tok,
        prompt_cache_store=PromptCacheStore(max_slots=8),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )

    async def _turn(messages):
        cs = await _setup_prompt_cache(
            lm,
            "ignored",
            {},
            prompt_tokens=_prompt_with_generation_suffix(messages),
            cache_id="t",
            messages=messages,
            tokenizer=tok,
        )
        if cs.deferred_prefill is not None:
            # Production runs the drive on the generation worker thread and
            # marshals the checkpoint insert back onto the loop.
            await asyncio.to_thread(cs.deferred_prefill, None)
            await asyncio.sleep(0)
        return cs

    turn1 = [{"role": "user", "content": "CD"}]
    turn2 = turn1 + [
        {"role": "assistant", "content": "EF"},
        {"role": "user", "content": "GH"},
    ]
    turn3 = turn2 + [
        {"role": "assistant", "content": "IJ"},
        {"role": "user", "content": "KL"},
    ]

    async def _conversation():
        await _turn(turn1)
        cs2 = await _turn(turn2)
        cs3 = await _turn(turn3)
        return cs2, cs3

    cs2, cs3 = asyncio.run(_conversation())

    turn1_messages_len = len(tok.apply_chat_template(turn1))
    turn2_messages_len = len(tok.apply_chat_template(turn2))
    assert cs2.cache_read_tokens == turn1_messages_len, (
        f"turn 2 should reuse all {turn1_messages_len} tokens of turn 1's "
        f"message, read {cs2.cache_read_tokens}"
    )
    assert cs3.cache_read_tokens == turn2_messages_len, (
        f"turn 3 should reuse all {turn2_messages_len} tokens of turn 2's "
        f"messages, read {cs3.cache_read_tokens}"
    )


def test_drive_snapshots_at_end_of_final_message_before_generation_prompt():
    """Warm start: the drive's snapshot point is the end of the final message
    (its end-of-message marker), not its start, and it uses two chunks."""
    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
        {"role": "assistant", "content": "EF"},
        {"role": "user", "content": "GH"},
    ]
    flat = _prompt_with_generation_suffix(messages)
    covered = len(tok.apply_chat_template(messages[:2]))
    end_of_user = len(tok.apply_chat_template(messages))
    sp = tokenize_segmented_chat(tok, messages, full_tokens=flat)
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)
    cache = [KVCache()]
    cache[0].update_and_fetch(
        mx.zeros((1, 1, covered, 4)), mx.zeros((1, 1, covered, 4))
    )

    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=cache,
        insert_checkpoint=store.insert_checkpoint,
        already_covered_tokens=covered,
    )

    assert model.calls == [flat[covered:end_of_user], flat[end_of_user:-1]]
    assert suffix == [flat[-1]]
    assert len(store) == 1
    hit = store.fetch_nearest(flat[:end_of_user] + [3, 99])
    assert hit is not None
    state, _ = hit
    assert state.tokens == flat[:end_of_user]
    assert state.cache_type == "user"


def test_drive_cold_start_also_keeps_the_shared_system_prompt_checkpoint():
    """A cold first turn must still leave a checkpoint at the end of the system
    prompt: it is the prefix every new conversation (or subagent) with the
    same system prompt and tools shares. It is kept alongside the end of the
    final message, which serves this conversation's next turn."""
    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
    ]
    flat = _prompt_with_generation_suffix(messages)
    end_of_system = len(tok.apply_chat_template(messages[:1]))
    end_of_user = len(tok.apply_chat_template(messages))
    sp = tokenize_segmented_chat(tok, messages, full_tokens=flat)
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)

    _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=[KVCache()],
        insert_checkpoint=store.insert_checkpoint,
    )

    assert model.calls == [
        flat[:end_of_system],
        flat[end_of_system:end_of_user],
        flat[end_of_user:-1],
    ]
    # A different conversation with the same system prompt reuses it.
    other_conversation = flat[:end_of_system] + [2, 88, 9, 3, 50]
    hit = store.fetch_nearest(other_conversation)
    assert hit is not None
    assert hit[0].tokens == flat[:end_of_system]
    assert hit[0].cache_type == "system"
    # This conversation's next turn reuses the whole first turn.
    hit = store.fetch_nearest(flat[:end_of_user] + [3, 99])
    assert hit is not None
    assert hit[0].tokens == flat[:end_of_user]


def test_setup_drives_pure_rotating_single_message(monkeypatch):
    """A pure sliding-window layout takes the drive for a single message
    followed by a generation prompt, like any other layout: the drive
    sub-chunks now, and the end of that message is what turn 2 reuses."""
    from applerum.engine import inference as inference_mod
    from applerum.engine.inference import _setup_prompt_cache

    monkeypatch.setattr(
        inference_mod,
        "_make_prompt_cache_for_lm",
        lambda m: [RotatingKVCache(max_size=8)],
    )
    tok = _FakeTokenizer()
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=_DummyModel(),
        tokenizer=tok,
        prompt_cache_store=PromptCacheStore(max_slots=8),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )
    messages = [{"role": "user", "content": "CD"}]
    tokens = _prompt_with_generation_suffix(messages)

    cs = asyncio.run(
        _setup_prompt_cache(
            lm,
            "ignored",
            {},
            prompt_tokens=tokens,
            cache_id="t",
            messages=messages,
            tokenizer=tok,
        )
    )

    assert cs.deferred_prefill is not None
    assert cs.prompt == [tokens[-1]]


def test_drive_aborts_with_memory_error_past_the_memory_limit(monkeypatch):
    """The drive replaces stream_generate's prefill, so it must keep the same
    safety net: stop before the next forward once Metal memory passes the
    limit, rather than run on into an OOM or a GPU timeout."""
    monkeypatch.setattr(mx, "get_active_memory", lambda: 10_000)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    tok = _FakeTokenizer()
    messages = [{"role": "user", "content": "CD"}]
    sp = tokenize_segmented_chat(
        tok, messages, full_tokens=_prompt_with_generation_suffix(messages)
    )
    model = _DummyModel()
    store = PromptCacheStore(max_slots=8)

    with pytest.raises(MemoryError):
        _drive_segmented_prefill(
            model=model,
            segmented=sp,
            cache=[KVCache()],
            insert_checkpoint=store.insert_checkpoint,
            memory_limit=5_000,
        )
    assert model.calls == []
    assert len(store) == 0


def test_checkpoint_setup_passes_the_memory_limit_to_the_drive(monkeypatch):
    from applerum.engine import inference as inference_mod
    from applerum.engine.inference import _setup_prompt_cache

    monkeypatch.setattr(
        inference_mod, "_make_prompt_cache_for_lm", lambda m: [KVCache()]
    )
    monkeypatch.setattr(inference_mod, "_prefill_memory_limit", lambda: 5_000)
    tok = _FakeTokenizer()
    lm = LoadedModel(
        name="x",
        hf_path="y",
        model=_DummyModel(),
        tokenizer=tok,
        prompt_cache_store=PromptCacheStore(max_slots=8),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )
    messages = [{"role": "user", "content": "CD"}]

    cs = asyncio.run(
        _setup_prompt_cache(
            lm,
            "ignored",
            {},
            prompt_tokens=_prompt_with_generation_suffix(messages),
            cache_id="t",
            messages=messages,
            tokenizer=tok,
        )
    )

    # Memory passes the limit only once generation starts, after setup's own
    # pressure check.
    monkeypatch.setattr(mx, "get_active_memory", lambda: 10_000)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    assert cs.deferred_prefill is not None
    with pytest.raises(MemoryError):
        cs.deferred_prefill(None)


def test_prefill_memory_limit_follows_the_memory_limit_fraction(monkeypatch):
    from unittest.mock import MagicMock

    from applerum.engine import inference as inference_mod

    monkeypatch.setattr(
        inference_mod.memory_utils, "get_system_memory_bytes", lambda: 1_000
    )
    monkeypatch.setattr(inference_mod.settings, "memory_limit_fraction", 0.5)
    assert inference_mod._prefill_memory_limit() == 500

    # A MagicMock settings object must disable the guard, not yield int() == 1.
    monkeypatch.setattr(inference_mod, "settings", MagicMock())
    assert inference_mod._prefill_memory_limit() == 0


def test_drive_cold_start_keeps_the_first_segment_not_the_second_to_last():
    """On a cold start of a longer conversation the extra snapshot is the end
    of the first segment (the shared system prompt), not the end of the
    second-to-last message, which no other request shares."""
    tok = _FakeTokenizer()
    messages = [
        {"role": "system", "content": "AB"},
        {"role": "user", "content": "CD"},
        {"role": "assistant", "content": "EF"},
        {"role": "user", "content": "GH"},
    ]
    flat = _prompt_with_generation_suffix(messages)
    end_of_system = len(tok.apply_chat_template(messages[:1]))
    end_of_last_user = len(tok.apply_chat_template(messages))
    sp = tokenize_segmented_chat(tok, messages, full_tokens=flat)
    model = _DummyModel()
    stored: list = []

    _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=[KVCache()],
        insert_checkpoint=stored.append,
    )

    assert [s.tokens for s in stored] == [
        flat[:end_of_system],
        flat[:end_of_last_user],
    ]
    assert model.calls == [
        flat[:end_of_system],
        flat[end_of_system:end_of_last_user],
        flat[end_of_last_user:-1],
    ]


def test_drive_skips_a_snapshot_whose_copy_would_pass_the_memory_limit(monkeypatch):
    """The snapshot deep copy is the drive's largest allocation. When the copy
    would push memory past the limit the snapshot is skipped (caching is
    optional); prefill itself carries on while memory stays under the limit."""
    monkeypatch.setattr(mx, "get_active_memory", lambda: 1_000)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    tok = _FakeTokenizer()
    messages = [{"role": "user", "content": "CD"}]
    flat = _prompt_with_generation_suffix(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=flat)
    model = _DummyModel()
    stored: list = []

    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=[KVCache()],
        insert_checkpoint=stored.append,
        memory_limit=1_001,  # forwards fit; a copy of the cache does not
    )

    assert stored == []
    assert sum(len(c) for c in model.calls) == len(flat) - 1
    assert suffix == [flat[-1]]


def test_prefill_memory_limit_accepts_a_float_system_memory(monkeypatch):
    from applerum.engine import inference as inference_mod

    monkeypatch.setattr(
        inference_mod.memory_utils, "get_system_memory_bytes", lambda: 1_000.0
    )
    monkeypatch.setattr(inference_mod.settings, "memory_limit_fraction", 0.5)
    assert inference_mod._prefill_memory_limit() == 500


def test_drive_memory_probe_failure_disables_the_guard(monkeypatch):
    """Like stream_generate's prompt_progress_callback, a failing Metal memory
    query switches the guard off instead of failing the request."""

    def _broken():
        raise RuntimeError("metal query failed")

    monkeypatch.setattr(mx, "get_active_memory", _broken)
    tok = _FakeTokenizer()
    messages = [{"role": "user", "content": "CD"}]
    flat = _prompt_with_generation_suffix(messages)
    sp = tokenize_segmented_chat(tok, messages, full_tokens=flat)
    model = _DummyModel()
    stored: list = []

    suffix = _drive_segmented_prefill(
        model=model,
        segmented=sp,
        cache=[KVCache()],
        insert_checkpoint=stored.append,
        memory_limit=1_000,
    )

    assert suffix == [flat[-1]]
    assert sum(len(c) for c in model.calls) == len(flat) - 1
    assert len(stored) == 1


def test_chunked_prefill_with_snapshot_matches_one_forward_on_wrapped_window():
    """The premise for chunking pure-RotatingKVCache layouts like any other:
    prefilling up to a message boundary, snapshotting there, and continuing
    in sub-chunks from the snapshot gives the logits of one forward, even
    after the sliding window has wrapped. (#414 forced one forward for these
    layouts; the corruption it was chasing came from the wrong Metal stream.)
    """
    from mlx_lm.models import gemma3_text

    from applerum.engine.kv_budget import _is_pure_rotating_cache
    from applerum.engine.prompt_cache.checkpoint import snapshot_cache_for_persistence

    mx.random.seed(0)
    args = gemma3_text.ModelArgs(
        model_type="gemma3_text",
        hidden_size=32,
        num_hidden_layers=3,
        intermediate_size=64,
        num_attention_heads=2,
        head_dim=16,
        num_key_value_heads=1,
        vocab_size=64,
        query_pre_attn_scalar=16,
        sliding_window=8,
        sliding_window_pattern=3,  # layers 0-1 sliding, layer 2 global
    )
    model = gemma3_text.Model(args)
    tokens = mx.array([[(7 * i + 3) % 64 for i in range(26)]])
    ref = model(tokens, cache=model.make_cache())[:, -1]

    cache = model.make_cache()
    assert _is_pure_rotating_cache(cache)
    boundary, chunk = 11, 4  # boundary is past the 8-token window
    model(tokens[:, :boundary], cache=cache)
    resumed = snapshot_cache_for_persistence(cache, eager_eval=True)
    for start in range(boundary, tokens.shape[1], chunk):
        out = model(tokens[:, start : start + chunk], cache=resumed)
    assert mx.allclose(out[:, -1], ref, atol=1e-4).item()
