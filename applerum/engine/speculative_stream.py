"""Streaming adapter for speculative decoding.

Bridges SpeculativeDecoder into the CancellableStream / StreamToken
contract used by the inference pipeline.
"""

from __future__ import annotations

import logging
import numbers
import threading
import time
from collections.abc import Collection, Generator
from typing import Any, Protocol

import mlx.core as mx

from applerum.utils import metrics as _metrics
from applerum.utils.streaming import StreamToken

logger = logging.getLogger(__name__)


def _emit_speculative_metrics(decoder: object) -> None:
    """Record proposed/accepted speculative counts for a finished stream."""
    stats_fn = getattr(decoder, "stats_summary", None)
    if stats_fn is None:
        return
    try:
        s = stats_fn()
        _metrics.record_speculative(
            decoder,
            proposed=int(s.get("proposed", 0)),
            accepted=int(s.get("accepted_draft", 0)),
        )
    except Exception:
        logger.debug("metrics: record_speculative failed", exc_info=True)


class TokenizerProtocol(Protocol):
    """Protocol for tokenizer with decode method."""

    def decode(self, token_ids: list[int], skip_special_tokens: bool = ...) -> str: ...


class SpeculativeDecoderProtocol(Protocol):
    """Structural protocol for any speculative decoder.

    ``prefill`` has the canonical ``SpecDecoderBase`` signature (#467):
    keyword-only ``segmented`` (cross-request KV reuse, #421 — accepted
    and ignored by strategies without a snapshot store) and keyword-only
    ``cancel_event``. ``speculative_stream_generate`` passes both
    unconditionally — no per-decoder signature special-casing.
    """

    def prefill(
        self,
        prompt: mx.array,
        *,
        segmented: Any = ...,
        cancel_event: threading.Event | None = ...,
    ) -> int: ...
    def step(self) -> tuple[list[int], int]: ...
    def reset(self) -> None: ...


def tokenizer_eos_ids(tokenizer: Any) -> frozenset[int]:
    """Every stop id the tokenizer declares.

    The non-speculative path stops on any id in mlx-lm's
    ``TokenizerWrapper.eos_token_ids``; a bare ``eos_token_id`` misses the
    extra end-of-turn ids of Gemma 3 / Llama 3.x, so speculative decoding ran
    past the turn to ``max_tokens`` (#757). mlx-vlm loads leave the raw HF
    tokenizer (what speculative VLM targets pass) without ``eos_token_ids``
    but attach the config's list as ``stopping_criteria`` (Gemma 3:
    ``[1, 106]``), so that is folded in too. Ids may be numpy ints; non-integral
    entries are dropped so a MagicMock tokenizer yields an empty set rather
    than junk.
    """
    ids: set[int] = set()
    criteria = getattr(tokenizer, "stopping_criteria", None)
    single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(single, numbers.Integral):
        ids.add(int(single))
    for multi in (
        single,  # some tokenizers/configs carry a list here
        getattr(tokenizer, "eos_token_ids", None),
        criteria,  # mlx-vlm attaches a StoppingCriteria; tolerate a bare list
        getattr(criteria, "eos_token_ids", None),
        getattr(criteria, "additional_eos_token_ids", None),
    ):
        if isinstance(multi, (set, frozenset, list, tuple)):
            ids.update(int(t) for t in multi if isinstance(t, numbers.Integral))
    return frozenset(ids)


def speculative_stream_generate(
    decoder: SpeculativeDecoderProtocol,
    prompt_tokens: list[int],
    max_tokens: int,
    cancel_event: threading.Event,
    eos_token_id: int | None = None,
    tokenizer: TokenizerProtocol | None = None,
    segmented: Any = None,
    eos_token_ids: Collection[int] | None = None,
) -> Generator[StreamToken, None, None]:
    """Sync generator that yields StreamToken objects for speculative decoding.

    Args:
        decoder: SpeculativeDecoder (or subclass) with prefill/step API.
        prompt_tokens: Token IDs for the prompt.
        max_tokens: Maximum number of tokens to generate.
        cancel_event: Set to stop generation.
        eos_token_id: Stop generation when this token is produced.
        eos_token_ids: Stop on any of these ids too (multi-EOS models such as
            Gemma 3 ``<end_of_turn>`` or Llama 3.x eot/eom; see
            ``tokenizer_eos_ids``). Unioned with ``eos_token_id``.
        tokenizer: Tokenizer for incremental text decoding. If None, text is empty.
        segmented: Optional ``SegmentedPrompt`` for cross-request KV reuse
            (#421). Always passed through to ``decoder.prefill`` — every
            decoder accepts the canonical signature (#467); strategies
            without a snapshot store ignore it.
    """
    from applerum.engine.speculative import PrefillCancelled

    stop_ids = frozenset(eos_token_ids or ())
    if eos_token_id is not None:
        stop_ids = stop_ids | {eos_token_id}

    prompt_arr = mx.array([prompt_tokens])
    prompt_len = len(prompt_tokens)

    t0 = time.perf_counter()
    try:
        first_token = decoder.prefill(
            prompt_arr, segmented=segmented, cancel_event=cancel_event
        )
    except PrefillCancelled:
        # Client disconnected mid-prefill. Exit cleanly with no tokens so the
        # caller's drain_and_join() completes and the inference lock is released
        # promptly — no deferred GPU cleanup, no 503 for the next request.
        # reset() frees any partial KV caches eagerly rather than leaving them
        # on the long-lived per-model decoder until the next prefill().
        decoder.reset()
        return
    decode_start = time.perf_counter()
    prefill_elapsed = decode_start - t0
    prompt_tps_val = prompt_len / max(prefill_elapsed, 1e-9)

    generated: list[int] = [first_token]
    gen_count = 1

    # Incremental text decoding: decode full sequence and diff against previous length.
    # ``skip_special_tokens=True`` matches mlx-lm's ``stream_generate`` default and
    # prevents EOS / chat-template markers (e.g. Qwen ``<|im_end|>``) from leaking
    # into the streamed text — without it the final chunk that carries the EOS
    # token contains the literal string for that token, which clients render as
    # plain text (issue surfaced via opencode + speculative-enabled Qwen3.5-27B).
    prev_text_len = 0
    if tokenizer is not None:
        full_text = tokenizer.decode(generated, skip_special_tokens=True)
        new_text = full_text
        prev_text_len = len(full_text)
    else:
        new_text = ""

    yield StreamToken(
        text=new_text,
        token=first_token,
        prompt_tokens=prompt_len,
        generation_tokens=gen_count,
        prompt_tps=prompt_tps_val,
        # Timed from the end of prefill, like mlx-lm's first response: near
        # zero decode time, so a response that ends here reports none.
        # gen_count / prefill_elapsed (as before) counted the prefill twice,
        # and 0 left the server no decode rate, which can split the wall
        # time 50/50.
        generation_tps=gen_count / max(time.perf_counter() - decode_start, 1e-9),
    )

    if first_token in stop_ids or cancel_event.is_set():
        return

    def _log_stats():
        stats_fn = getattr(decoder, "stats_summary", None)
        if stats_fn is None:
            return
        s = stats_fn()
        logger.info(
            "speculative stats: steps=%d proposed=%d accepted_draft=%d "
            "acceptance_rate=%.3f avg_tokens_per_step=%.3f ema=%.3f lambda=%d",
            s.get("steps", 0),
            s.get("proposed", 0),
            s.get("accepted_draft", 0),
            s.get("acceptance_rate", 0.0),
            s.get("avg_tokens_per_step", 0.0),
            s.get("ema_acceptance_rate", 0.0),
            s.get("lambda", 0),
        )
        _emit_speculative_metrics(decoder)

    while gen_count < max_tokens:
        if cancel_event.is_set():
            break

        accepted, _ = decoder.step()

        for token in accepted:
            if cancel_event.is_set() or gen_count >= max_tokens:
                break

            gen_count += 1
            generated.append(token)
            # Decode-only, like mlx-lm's stream_generate (its timer restarts
            # after the first token). Measuring from t0 folded the whole
            # prefill into the rate, and the server, which rebuilds durations
            # from both rates, then reported half the prefill as decode time.
            gen_elapsed = time.perf_counter() - decode_start

            if tokenizer is not None:
                full_text = tokenizer.decode(generated, skip_special_tokens=True)
                new_text = full_text[prev_text_len:]
                prev_text_len = len(full_text)
            else:
                new_text = ""

            finish = None
            if token in stop_ids:
                finish = "stop"
            elif gen_count >= max_tokens:
                finish = "length"

            yield StreamToken(
                text=new_text,
                token=token,
                prompt_tokens=prompt_len,
                generation_tokens=gen_count,
                prompt_tps=prompt_tps_val,
                generation_tps=gen_count / max(gen_elapsed, 1e-9),
                finish_reason=finish,
            )

            if finish is not None:
                _log_stats()
                return

    _log_stats()


def async_speculative_stream(
    decoder: SpeculativeDecoderProtocol,
    tokenizer: Any,
    prompt: str | list[int],
    max_tokens: int,
    segmented: Any = None,
) -> Any:
    """Create a CancellableStream for speculative decoding.

    Matches the interface of async_mlx_stream from utils/streaming.py.

    ``segmented`` (optional) carries message boundaries for cross-request KV
    reuse (#421). When provided it MUST tokenize to the same tokens as
    ``prompt`` — callers pass the token list as ``prompt`` and build
    ``segmented`` from those same tokens to guarantee alignment.
    """
    from applerum.utils.streaming import CancellableStream

    if isinstance(prompt, str):
        prompt_tokens = tokenizer.encode(prompt)
    else:
        prompt_tokens = prompt

    eos_ids = tokenizer_eos_ids(tokenizer)

    def gen_factory(cancel_event: threading.Event):
        return speculative_stream_generate(
            decoder,
            prompt_tokens,
            max_tokens=max_tokens,
            cancel_event=cancel_event,
            eos_token_ids=eos_ids,
            tokenizer=tokenizer,
            segmented=segmented,
        )

    stream = CancellableStream(gen_factory)
    stream.start()
    return stream
