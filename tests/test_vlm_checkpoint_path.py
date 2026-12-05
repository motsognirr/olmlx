"""#745: cross-request prompt-cache reuse for ``qwen4_exp`` VLMs
(Qwen3.8-Flash-Next, Edge0).

mlx-vlm keeps the post-generation state, which a hybrid ``ArraysCache`` +
``QSAKVCache`` layout can't roll back to the next prompt, so every agent turn
re-prefilled the whole conversation. Text-only requests on these models now
take the checkpoint path: the drive prefills through ``model.language_model``
and snapshots at message boundaries, and mlx-vlm gets the deepest snapshot as
a ``PromptCacheState`` it reuses without a trim.

The tiny model is a real mlx-vlm ``qwen4_exp`` language model (GDN + PLE
n-gram layers, QSA sparse attention), small enough for CPU.
"""

import asyncio
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx.utils import tree_map

from applerum.engine import inference
from applerum.engine.cache_capabilities import (
    _cache_supports_checkpoint_persistence,
    _cache_supports_persistence,
    _cache_supports_trim,
)
from applerum.engine.loaded_model import LoadedModel
from applerum.engine.prompt_cache.store import PromptCacheStore

_EOM = 9
_GEN = [3, 10]  # generation prompt after the final message


class _Tok:
    """1 token per character; each message is [role, *chars, EOM]."""

    bos_token_id = None
    eos_token_id = _EOM

    def apply_chat_template(self, messages, **kwargs):
        role = {"system": 1, "user": 2, "assistant": 3}
        out: list[int] = []
        for m in messages:
            out.append(role[m["role"]])
            out.extend(ord(c) for c in m["content"])
            out.append(_EOM)
        return out


def _prompt_ids(messages):
    return _Tok().apply_chat_template(messages) + _GEN


def _tiny_qwen4_exp():
    from mlx_vlm.models.qwen4_exp.config import ModelConfig, TextConfig, VisionConfig
    from mlx_vlm.models.qwen4_exp.language import LanguageModel

    mx.random.seed(0)
    text = TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=32,
        moe_intermediate_size=32,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        head_dim=16,
        full_attention_interval=2,  # linear, QSA, linear, QSA
        ple_layer_ids=[1, 3],
        ple_embed_dim=16,
        ngram_vocab_size_base=1000,
        split_ngram_parts=4,
        hc_lowrank=8,
        indexer_head_dim=16,
        indexer_budget=8,  # below the prompt length, so QSA really selects
        eos_token_id=1,
        rope_parameters={
            "type": "default",
            "mrope_section": [1, 1, 0],
            "rope_theta": 10000,
            "partial_rotary_factor": 0.25,
        },
    )
    config = ModelConfig(
        text_config=text, vision_config=VisionConfig(), model_type="qwen4_exp"
    )
    language_model = LanguageModel(text, config)
    language_model.update(
        tree_map(
            lambda a: (
                a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a
            ),
            language_model.parameters(),
        )
    )
    mx.eval(language_model.parameters())
    return SimpleNamespace(language_model=language_model, config=config)


@pytest.fixture(scope="module")
def vlm():
    return _tiny_qwen4_exp()


def _loaded(vlm) -> LoadedModel:
    return LoadedModel(
        name="tiny-qwen4",
        hf_path="tiny/qwen4",
        model=vlm,
        tokenizer=SimpleNamespace(tokenizer=_Tok()),
        is_vlm=True,
        prompt_cache_store=PromptCacheStore(max_slots=8),
        uses_checkpoint_persistence=True,
        supports_cache_persistence=True,
    )


def _one_forward_logits(vlm, ids):
    language_model = vlm.language_model
    language_model._position_ids = None
    language_model._rope_deltas = None
    out = language_model(mx.array([ids]), cache=language_model.make_cache())
    return out.logits[:, -1]


def _finish_like_mlx_vlm(vlm, state, ids):
    """What mlx-vlm's stream_generate does on a prefix hit: check the cache
    needs no trim, prime the full prompt's positions, then run the rest."""
    from mlx_vlm.generate.dispatch import (
        _prefix_cache_trim_amount,
        _prime_cached_prefix_rope_state,
    )

    prefix = state.find_prefix_length(ids)
    assert prefix == len(ids) - 1
    assert _prefix_cache_trim_amount(state.cache, prefix) == 0
    kwargs: dict = {}
    assert _prime_cached_prefix_rope_state(vlm, mx.array([ids]), None, kwargs)
    extra = {"position_ids": kwargs["position_ids"]} if "position_ids" in kwargs else {}
    out = vlm.language_model(mx.array([ids[prefix:]]), cache=state.cache, **extra)
    return out.logits[:, -1]


def _setup(lm, messages, monkeypatch):
    ids = _prompt_ids(messages)
    monkeypatch.setattr(inference, "_vlm_prompt_token_ids", lambda _lm, _p: list(ids))
    gen_kwargs: dict = {}

    async def run():
        cs = await inference._setup_vlm_via_checkpoint_path(
            lm, "the prompt", gen_kwargs, messages=messages
        )
        if cs.deferred_prefill is not None:
            cs.deferred_prefill(None)
        # Checkpoint inserts are marshalled back to the loop.
        await asyncio.sleep(0)
        return cs

    return asyncio.run(run()), gen_kwargs, ids


_TURN1 = [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "How is the house?"},
]
_TURN2 = _TURN1 + [
    {"role": "assistant", "content": "All fine."},
    {"role": "user", "content": "And the heat pump?"},
]


def test_qsa_cache_is_checkpoint_persistable_but_not_trimmable():
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    layout = [ArraysCache(size=4), QSAKVCache()]
    assert _cache_supports_checkpoint_persistence(layout)
    assert not _cache_supports_trim(layout)
    assert not _cache_supports_persistence(layout)


def test_cold_start_drives_the_language_model_and_hands_mlx_vlm_the_cache(
    vlm, monkeypatch
):
    lm = _loaded(vlm)
    cs, gen_kwargs, ids = _setup(lm, _TURN1, monkeypatch)

    # mlx-vlm tokenizes the prompt itself, so the full string stays.
    assert cs.prompt == "the prompt"
    assert cs.cache_read_tokens == 0
    assert cs.cache_creation_tokens == len(ids)
    # mlx-vlm's own tokenization, so the reported prompt size is exact
    # (mlx-vlm's count plus the drive's double-counted it).
    assert cs.full_prompt_tokens == ids
    state = gen_kwargs["prompt_cache_state"]
    assert state.token_ids == ids[:-1]
    got = _finish_like_mlx_vlm(vlm, state, ids)
    assert mx.allclose(got, _one_forward_logits(vlm, ids), atol=1e-5).item()


def test_next_turn_resumes_from_the_end_of_the_previous_final_message(vlm, monkeypatch):
    lm = _loaded(vlm)
    _, _, ids1 = _setup(lm, _TURN1, monkeypatch)
    cs, gen_kwargs, ids2 = _setup(lm, _TURN2, monkeypatch)

    # Turn 1 checkpointed the end of its user message (before the
    # generation prompt), which turn 2 keeps verbatim.
    assert cs.cache_read_tokens == len(ids1) - len(_GEN)
    assert cs.cache_creation_tokens == len(ids2) - cs.cache_read_tokens
    got = _finish_like_mlx_vlm(vlm, gen_kwargs["prompt_cache_state"], ids2)
    assert mx.allclose(got, _one_forward_logits(vlm, ids2), atol=1e-5).item()


def test_resuming_leaves_the_stored_checkpoint_untouched(vlm, monkeypatch):
    lm = _loaded(vlm)
    _setup(lm, _TURN1, monkeypatch)
    _setup(lm, _TURN2, monkeypatch)
    # The same turn again resumes from the same, unmodified checkpoint.
    cs, gen_kwargs, ids2 = _setup(lm, _TURN2, monkeypatch)

    assert cs.cache_read_tokens == len(ids2) - len(_GEN)
    got = _finish_like_mlx_vlm(vlm, gen_kwargs["prompt_cache_state"], ids2)
    assert mx.allclose(got, _one_forward_logits(vlm, ids2), atol=1e-5).item()


def _setup_without_drive(lm, monkeypatch):
    gen_kwargs: dict = {}
    cs = asyncio.run(
        inference._setup_vlm_via_checkpoint_path(
            lm, "the prompt", gen_kwargs, messages=_TURN1
        )
    )
    return cs, gen_kwargs


def test_unknown_mlx_vlm_tokenization_leaves_the_prefill_to_mlx_vlm(vlm, monkeypatch):
    """Checkpoints keyed on ids mlx-vlm never reproduces would cost a second,
    cold prefill while reporting a hit: fail closed instead."""
    lm = _loaded(vlm)
    monkeypatch.setattr(inference, "_vlm_prompt_token_ids", lambda _lm, _p: None)
    cs, gen_kwargs = _setup_without_drive(lm, monkeypatch)

    assert cs.deferred_prefill is None
    assert "prompt_cache_state" not in gen_kwargs
    assert cs.cache_read_tokens == 0
    assert cs.prompt == "the prompt"


def test_missing_mlx_vlm_rope_priming_leaves_the_prefill_to_mlx_vlm(vlm, monkeypatch):
    import importlib

    # ``mlx_vlm.generate.dispatch`` is shadowed by a function of that name in
    # the package namespace, so take the module object itself.
    dispatch = importlib.import_module("mlx_vlm.generate.dispatch")
    lm = _loaded(vlm)
    monkeypatch.setattr(
        inference, "_vlm_prompt_token_ids", lambda _lm, _p: _prompt_ids(_TURN1)
    )
    monkeypatch.delattr(dispatch, "_prime_cached_prefix_rope_state")
    cs, gen_kwargs = _setup_without_drive(lm, monkeypatch)

    assert cs.deferred_prefill is None
    assert "prompt_cache_state" not in gen_kwargs


def test_checkpoint_vlms_cache_with_the_vlm_store_disabled(vlm):
    """The path uses the text store, so turning off the VLM store
    (vlm_prompt_cache_slots=0) must not turn it off."""
    from applerum.engine.prompt_cache.vlm_state import VlmPromptCacheStore

    lm = _loaded(vlm)
    lm.vlm_prompt_cache_store = VlmPromptCacheStore(capacity=0)
    assert not lm.vlm_prompt_cache_store.enabled()
    assert inference._vlm_prompt_cache_ok(lm) is True
    lm.uses_checkpoint_persistence = False
    assert inference._vlm_prompt_cache_ok(lm) is False


def test_prompt_without_message_boundaries_is_left_to_mlx_vlm(vlm, monkeypatch):
    lm = _loaded(vlm)
    ids = [2, 72, 105]  # no end-of-message token: no snapshot point
    monkeypatch.setattr(inference, "_vlm_prompt_token_ids", lambda _lm, _p: ids)
    gen_kwargs: dict = {}
    cs = asyncio.run(
        inference._setup_vlm_via_checkpoint_path(
            lm, "the prompt", gen_kwargs, messages=[{"role": "user", "content": "Hi"}]
        )
    )

    assert cs.deferred_prefill is None
    assert "prompt_cache_state" not in gen_kwargs
    assert cs.prompt == "the prompt"
    assert cs.full_prompt_tokens == ids


def _run_vlm_stream(monkeypatch, deferred, *, cancel_in_prefill=False):
    import threading

    import applerum.utils.streaming as streaming_mod

    events: list[tuple[str, int]] = []

    def fake_stream_generate(model, processor, **kwargs):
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

    monkeypatch.setattr("mlx_vlm.stream_generate", fake_stream_generate)

    def wrapped(cancel_event):
        events.append(("prefill", threading.get_ident()))
        deferred(cancel_event)
        if cancel_in_prefill:
            cancel_event.set()

    async def go():
        stream = streaming_mod.async_mlx_stream(
            object(),
            object(),
            "the prompt",
            max_tokens=4,
            is_vlm=True,
            deferred_prefill=wrapped,
        )
        async for _ in stream:
            pass
        await stream.drain_and_join()

    asyncio.run(go())
    return events


def test_vlm_stream_runs_the_drive_on_the_decode_thread_first(monkeypatch):
    import threading

    events = _run_vlm_stream(monkeypatch, lambda cancel_event: None)

    assert [e[0] for e in events] == ["prefill", "generate"]
    assert events[0][1] == events[1][1], "prefill and decode on different threads"
    assert events[0][1] != threading.get_ident()


def test_vlm_stream_does_not_decode_after_a_cancelled_drive(monkeypatch):
    events = _run_vlm_stream(
        monkeypatch, lambda cancel_event: None, cancel_in_prefill=True
    )
    assert [e[0] for e in events] == ["prefill"]


@pytest.mark.parametrize(
    "uses_ckpt, messages, images, audio, expected",
    [
        (True, _TURN1, None, None, True),
        (True, _TURN1, ["img.png"], None, False),  # media: mlx-vlm's own path
        (True, _TURN1, None, ["a.wav"], False),
        (True, None, None, None, False),  # completion surface: no messages
        (False, _TURN1, None, None, False),  # other VLMs keep the VLM store
    ],
)
def test_only_text_chat_on_checkpoint_vlms_takes_the_path(
    vlm, uses_ckpt, messages, images, audio, expected
):
    lm = _loaded(vlm)
    lm.uses_checkpoint_persistence = uses_ckpt
    assert inference._vlm_takes_checkpoint_path(lm, messages, images, audio) is expected


def test_mlx_vlm_tokenization_failure_fails_closed(vlm, monkeypatch):
    """Drift in mlx-vlm's private helper (signature, return shape) must
    disable the path, not fail the request after cache_info went out."""
    import importlib

    dispatch = importlib.import_module("mlx_vlm.generate.dispatch")

    def broken(*args, **kwargs):
        raise TypeError("signature changed")

    monkeypatch.setattr(dispatch, "_prepare_generation_inputs", broken)
    assert inference._vlm_prompt_token_ids(_loaded(vlm), "the prompt") is None


def test_non_streaming_checkpoint_path_runs_the_kv_preflight(vlm, monkeypatch):
    """Like the streaming path, the non-streaming checkpoint path must go
    through the KV memory preflight, which can refuse the request."""
    from unittest.mock import AsyncMock, MagicMock

    from applerum.engine.inference import _CacheSetupResult

    lm = _loaded(vlm)
    lm.inference_queue_timeout = 30.0
    cs = _CacheSetupResult(
        prompt="the prompt",
        cache_creation_tokens=37,
        cache_setup_done=True,
        deferred_prefill=lambda cancel_event=None: None,
    )
    monkeypatch.setattr(
        inference, "_setup_vlm_via_checkpoint_path", AsyncMock(return_value=cs)
    )
    preflight = AsyncMock(side_effect=MemoryError("KV cache too large"))
    monkeypatch.setattr(inference, "_kv_cache_preflight_check", preflight)
    inner = AsyncMock()
    monkeypatch.setattr(inference, "_full_completion_inner", inner)

    with pytest.raises(MemoryError):
        asyncio.run(
            inference._full_completion(
                lm,
                "the prompt",
                50,
                {},
                MagicMock(),
                use_prompt_cache=True,
                messages=_TURN1,
            )
        )
    assert preflight.await_args.kwargs["has_deferred_prefill"] is True
    inner.assert_not_called()


def test_vlm_drive_prefills_on_mlx_vlms_generation_stream(vlm, monkeypatch):
    """mlx-vlm decodes on its own thread-local generation stream, not
    mlx-lm's. Prefilling on another stream than decode is the #284/#415
    hazard that corrupted GDN/MoE hybrids, and qwen4_exp is one."""
    import importlib

    mlx_vlm_common = importlib.import_module("mlx_vlm.generate.common")
    mlx_lm_generate = importlib.import_module("mlx_lm.generate")

    vlm_stream = mx.new_stream(mx.default_device())
    lm_stream = mx.new_stream(mx.default_device())
    monkeypatch.setattr(mlx_vlm_common, "generation_stream", vlm_stream)
    monkeypatch.setattr(mlx_lm_generate, "generation_stream", lm_stream)
    recorded: list = []
    real_stream = mx.stream

    def spy_stream(s):
        recorded.append(s)
        return real_stream(s)

    monkeypatch.setattr(inference.mx, "stream", spy_stream)
    _setup(_loaded(vlm), _TURN1, monkeypatch)

    assert recorded, "the drive ran no prefill"
    assert all(s is vlm_stream for s in recorded)


def test_rope_priming_failure_at_drive_time_falls_back_to_cold_prefill(
    vlm, monkeypatch
):
    import importlib

    dispatch = importlib.import_module("mlx_vlm.generate.dispatch")

    def broken(*args, **kwargs):
        raise TypeError("signature changed")

    monkeypatch.setattr(dispatch, "_prime_cached_prefix_rope_state", broken)
    lm = _loaded(vlm)
    _, gen_kwargs, _ = _setup(lm, _TURN1, monkeypatch)

    # mlx-vlm reuses a state only when its cache is set: this cold-prefills.
    assert gen_kwargs["prompt_cache_state"].cache is None


def test_missing_mlx_vlm_helpers_warn_once(vlm, monkeypatch, caplog):
    monkeypatch.setattr(inference, "_vlm_checkpoint_unavailable_warned", False)
    monkeypatch.setattr(inference, "_vlm_prompt_token_ids", lambda _lm, _p: None)
    lm = _loaded(vlm)
    with caplog.at_level("WARNING"):
        _setup_without_drive(lm, monkeypatch)
        _setup_without_drive(lm, monkeypatch)
    assert caplog.text.count("VLM checkpoint path unavailable") == 1


def test_mlx_vlm_caches_are_not_spilled_to_disk():
    """The text store spills with mlx-lm's save/load_prompt_cache, which
    rebuilds classes by name from mlx_lm.models.cache: QSAKVCache isn't
    there, so a spilled qwen4_exp checkpoint could never be read back."""
    from mlx_lm.models.cache import KVCache
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    from applerum.engine.cache_capabilities import _is_serializable_cache

    assert _is_serializable_cache([KVCache()])
    assert not _is_serializable_cache([ArraysCache(size=4), QSAKVCache()])
    # mlx-vlm's own KVCache/RotatingKVCache/ArraysCache load back as their
    # mlx-lm namesakes; the VLM store's disk spill (#491) relies on that.
    from mlx_vlm.models.cache import KVCache as VlmKVCache
    from mlx_vlm.models.cache import RotatingKVCache as VlmRotatingKVCache

    assert _is_serializable_cache(
        [VlmKVCache(), VlmRotatingKVCache(max_size=8), ArraysCache(size=2)]
    )
