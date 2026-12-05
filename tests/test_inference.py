"""Tests for applerum.engine.inference (non-GPU parts)."""

import asyncio
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import mlx.core as mx
import pytest

import applerum.engine.inference as _inf_mod
from applerum.engine.inference import (
    _acquire_inference_lock,
    _apply_seed,
    _build_generate_kwargs,
    _merge_default_options,
    _full_completion,
    _inference_ref,
    _make_frequency_penalty_processor,
    _make_presence_penalty_processor,
    estimate_kv_cache_bytes,
    _extract_images,
    _inference_lock,
    _inference_locked,
    _inject_tools_into_system,
    _normalize_tool_calls_in_messages,
    _apply_chat_template_vlm,
    apply_chat_template_text,
    _lock_boundary_sync,
    _safe_sync,
    _schedule_deferred_inference_cleanup,
    generate_chat,
    generate_completion,
    generate_embeddings,
    ServerBusyError,
)
from applerum.engine.template_caps import TemplateCaps
from applerum.engine.model_manager import LoadedModel
from applerum.engine.inference import _derive_timing_stats
from applerum.engine.kv_budget import PREFILL_CHUNK_TOKENS
from applerum.utils.streaming import CancellableStream, StreamToken
from applerum.utils.timing import TimingStats


@pytest.fixture
def otel_memory_exporter():
    """Install tracing with an in-memory span exporter; tear down after."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from applerum.utils import tracing

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing.install_test_provider(provider)
    yield tracing, exporter
    tracing.shutdown_tracing()


class TestPrefillCoverage:
    """Unit tests for _prefill_coverage — (covered, fresh, cache_hit) for the
    prefill summary. Covered must come from the cache-reuse decision
    (cache_read_tokens), NOT mlx-lm's post-hoc token.prompt_tokens, which
    reports 1 on the checkpoint/deferred-prefill path (#503 findings)."""

    def test_cold_checkpoint_path_counts_all_fresh(self):
        # The bug: on a cold hybrid-GDN prefill mlx-lm reports prompt_tokens=1,
        # but the cache was empty (cache_read_tokens=0) and all 69445 tokens
        # were freshly prefilled. Must be (0, 69445, False) — NOT (0, 1, True).
        from applerum.engine.inference import _prefill_coverage

        covered, fresh, hit = _prefill_coverage(
            cache_read_tokens=0,
            cache_creation_tokens=69445,
            full_prompt_tokens=[0] * 69445,
            stream_prompt_tokens=1,
        )
        assert (covered, fresh, hit) == (0, 69445, False)

    def test_warm_checkpoint_path_counts_reused_prefix(self):
        from applerum.engine.inference import _prefill_coverage

        covered, fresh, hit = _prefill_coverage(
            cache_read_tokens=69444,
            cache_creation_tokens=1,
            full_prompt_tokens=[0] * 69445,
            stream_prompt_tokens=1,
        )
        assert (covered, fresh, hit) == (69444, 1, True)

    def test_no_cache_falls_back_to_stream_prompt_tokens(self):
        # No prompt cache: full_prompt_tokens is None and cache counts are 0,
        # so the real prompt size is mlx-lm's stream count (accurate on that
        # flat path). covered=0, no hit.
        from applerum.engine.inference import _prefill_coverage

        assert _prefill_coverage(0, 0, None, 42) == (0, 42, False)

    def test_vlm_path_uses_cache_counts_when_full_is_none(self):
        # VLM: full_prompt_tokens is None (text count misses image patches) but
        # cache_read/creation come from mlx_vlm and are accurate.
        from applerum.engine.inference import _prefill_coverage

        assert _prefill_coverage(10, 90, None, 5) == (10, 90, True)


class _FixedTimer:
    """Stand-in for applerum.utils.timing.Timer with a fixed 32.2 s wall clock,
    so the rate-to-duration split can be asserted exactly."""

    duration_ns = 32_200_000_000

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestDeriveTimingStats:
    """Unit tests for _derive_timing_stats — the helper that converts
    mlx-lm's rates + a wall-clock fallback into Ollama-convention durations."""

    def test_happy_path_uses_measured_rates(self):
        stats = TimingStats(prompt_eval_count=5, eval_count=10)
        # 5 / 100 = 50 ms; 10 / 50 = 200 ms — wall clock is irrelevant here.
        p, g = _derive_timing_stats(stats, 100.0, 50.0, eval_timer_ns=999_999_999)
        assert stats.prompt_eval_duration == 50_000_000
        assert stats.eval_duration == 200_000_000
        assert (p, g) == (100.0, 50.0)

    def test_no_decode_zeroes_eval_duration(self):
        """eval_count == 0 → eval_duration = 0 (Ollama convention).
        prompt_eval_duration falls back to the wall-clock timer."""
        stats = TimingStats(prompt_eval_count=12, eval_count=0)
        _derive_timing_stats(stats, 0.0, 0.0, eval_timer_ns=1_000_000_000)
        assert stats.prompt_eval_duration == 1_000_000_000
        assert stats.eval_duration == 0

    def test_inference_ref_adopt_does_not_touch_ref_count(self):
        """adopt=True must NOT increment on entry (the pin already did) and
        must NOT release on exit — the caller's outer try/finally owns the
        single pin release. Splitting acquire/release like this avoids
        races where _inference_ref's finally and the caller's cleanup
        could both try to release. Net 0 change across the with block."""
        lm = LoadedModel(
            name="a", hf_path="a/a", model=MagicMock(), tokenizer=MagicMock()
        )
        lm.acquire_ref()  # simulate ensure_loaded(pin=True)
        assert lm.active_refs == 1
        with _inference_ref(lm, adopt=True):
            assert lm.active_refs == 1  # adopted, not double-counted
        assert lm.active_refs == 1  # still pinned; caller releases
        lm.release_ref()
        assert lm.active_refs == 0

    def test_inference_ref_legacy_increments(self):
        """adopt=False (legacy) increments on entry, releases on exit."""
        lm = LoadedModel(
            name="a", hf_path="a/a", model=MagicMock(), tokenizer=MagicMock()
        )
        assert lm.active_refs == 0
        with _inference_ref(lm):
            assert lm.active_refs == 1
        assert lm.active_refs == 0

    def test_decode_subtracts_prefill_from_wall_clock(self):
        """When gen_tps is missing but prompt_tps is known, decode-only time
        is the wall-clock minus the (rate-derived) prefill."""
        stats = TimingStats(prompt_eval_count=100, eval_count=10)
        # prefill = 100 / 1000 = 100 ms; wall-clock = 500 ms → decode = 400 ms.
        _derive_timing_stats(stats, 1000.0, 0.0, eval_timer_ns=500_000_000)
        assert stats.prompt_eval_duration == 100_000_000
        assert stats.eval_duration == 400_000_000

    def test_rate_noise_clamped_not_double_counted(self):
        """If the rate-derived prefill exceeds wall-clock (single-rate noise)
        with eval_count > 0, the helper splits 50/50 instead of zeroing
        eval_duration — clients computing decode tok/s would otherwise
        divide by zero."""
        stats = TimingStats(prompt_eval_count=100, eval_count=10)
        # prefill = 100 / 1000 = 100 ms but wall-clock = 90 ms (noise).
        _derive_timing_stats(stats, 1000.0, 0.0, eval_timer_ns=90_000_000)
        assert stats.prompt_eval_duration == 45_000_000
        assert stats.eval_duration == 45_000_000
        assert stats.prompt_eval_duration + stats.eval_duration == 90_000_000

    def test_both_rates_exceed_wall_clock_split_proportionally(self):
        """Both rates valid but their combined duration > wall-clock: split
        eval_timer_ns proportionally so neither phase ends up at 0 (which
        would cause divide-by-zero on Ollama clients computing tok/s)."""
        stats = TimingStats(prompt_eval_count=100, eval_count=50)
        # raw prefill = 100/200 = 500ms; raw decode = 50/100 = 500ms;
        # combined 1000ms but wall-clock = 400ms → 50/50 split → 200ms each.
        _derive_timing_stats(stats, 200.0, 100.0, eval_timer_ns=400_000_000)
        assert stats.prompt_eval_duration == 200_000_000
        assert stats.eval_duration == 200_000_000
        assert stats.prompt_eval_duration + stats.eval_duration == 400_000_000, (
            "proportional split must exactly fill wall-clock"
        )

    def test_decode_rate_noise_clamped_not_double_counted(self):
        """Symmetric to the prompt-rate noise test: when only gen_tps is
        reported and rate-derived decode exceeds wall-clock, fall back to
        50/50 instead of zeroing prompt_eval_duration with prompt_eval_count > 0."""
        stats = TimingStats(prompt_eval_count=10, eval_count=100)
        # decode = 100 / 1000 = 100 ms but wall-clock = 90 ms (noise).
        _derive_timing_stats(stats, 0.0, 1000.0, eval_timer_ns=90_000_000)
        assert stats.prompt_eval_duration == 45_000_000
        assert stats.eval_duration == 45_000_000
        assert stats.prompt_eval_duration + stats.eval_duration == 90_000_000

    def test_back_compute_prefill_when_only_gen_tps_known(self):
        """When only gen_tps is reported, prompt_eval_duration is recovered
        from wall-clock minus the (now known) decode duration."""
        stats = TimingStats(prompt_eval_count=200, eval_count=10)
        # decode = 10 / 50 = 200 ms; wall-clock = 500 ms → prefill = 300 ms.
        p, g = _derive_timing_stats(stats, 0.0, 50.0, eval_timer_ns=500_000_000)
        assert stats.eval_duration == 200_000_000
        assert stats.prompt_eval_duration == 300_000_000
        # Log-only tps fallback fills in the missing prompt_tps.
        assert p == pytest.approx(200 / 0.300)
        assert g == 50.0

    def test_log_fallback_derives_tps_from_durations(self):
        """When neither rate is reported but durations come from fallbacks,
        the returned tps values are back-computed for the log line."""
        stats = TimingStats(prompt_eval_count=5, eval_count=0)
        p, g = _derive_timing_stats(stats, 0.0, 0.0, eval_timer_ns=100_000_000)
        # eval_count==0 → gen_tps stays 0 (no decode to back-compute from).
        assert g == 0.0
        # prompt_eval_duration is 100 ms, prompt_eval_count is 5 → 50 tok/s.
        assert p == pytest.approx(50.0)

    def test_cache_hit_uses_prefilled_count_not_full_prompt(self):
        """Streaming cache-hit regression: stats.prompt_eval_count is the FULL
        prompt (reported to the caller), but mlx-lm's prompt_tps was measured
        over only the re-prefilled suffix. Dividing the full count by the
        suffix rate inflates raw prefill duration, which the proportional
        clamp then lets crowd decode down to a ~1ms sliver — producing an
        impossible decode tok/s. Passing the actually-prefilled count keeps
        the prefill duration honest so decode keeps mlx-lm's measured rate."""
        stats = TimingStats(prompt_eval_count=40_000, eval_count=100)
        # mlx-lm prefilled a 50-token suffix at 5000 tok/s (10ms) and decoded
        # 100 tokens at 50 tok/s (2.0s). Wall-clock ~2.01s.
        p, g = _derive_timing_stats(
            stats,
            5000.0,
            50.0,
            eval_timer_ns=2_010_000_000,
            prefilled_count=50,
        )
        # Prefill duration reflects the suffix (10ms), not the full prompt.
        assert stats.prompt_eval_duration == 10_000_000
        # Decode keeps essentially all of wall-clock → mlx-lm's real 50 tok/s,
        # NOT the bogus ~250 tok/s the inflated-prefill clamp would produce.
        assert stats.eval_duration == 2_000_000_000
        assert g == pytest.approx(50.0)
        # Prompt rate is the genuine suffix prefill rate (count matches rate).
        assert p == pytest.approx(5000.0)

    def test_prefill_run_before_the_stream_counts_as_prefill(self):
        """Checkpoint path: the segmented drive prefills all but the last
        prompt token before mlx-lm starts, so mlx-lm's prompt_tps covers one
        token. Without the drive's own time, a 30 s prefill was reported as
        0.1 s (and ~30 s of wall time belonged to neither phase)."""
        stats = TimingStats(prompt_eval_count=4000, eval_count=50)
        # Drive: 3999 tokens in 30 s. mlx-lm: last token at 10 tok/s (0.1 s),
        # then 50 tokens at 25 tok/s (2 s). Wall clock 32.2 s.
        p, g = _derive_timing_stats(
            stats,
            10.0,
            25.0,
            eval_timer_ns=32_200_000_000,
            prefilled_count=1,
            pre_prefill_ns=30_000_000_000,
            pre_prefill_tokens=3999,
        )
        assert stats.prompt_eval_duration == 30_100_000_000
        assert stats.eval_duration == 2_000_000_000
        assert p == pytest.approx(4000 / 30.1)
        assert g == pytest.approx(25.0)

    def test_fallback_count_already_includes_the_drive(self):
        """Without an explicit prefilled_count the helper falls back to the
        reported prompt size, which already covers the drive's tokens. Adding
        pre_prefill_tokens on top would log twice the real prefill rate."""
        stats = TimingStats(prompt_eval_count=4000, eval_count=50)
        p, _ = _derive_timing_stats(
            stats,
            0,
            25.0,
            eval_timer_ns=32_200_000_000,
            pre_prefill_ns=30_000_000_000,
            pre_prefill_tokens=3999,
        )
        assert stats.prompt_eval_duration == 30_000_000_000
        assert p == pytest.approx(4000 / 30.0)

    def test_non_numeric_rate_treated_as_missing(self):
        """Defensive boundary: a non-Python-numeric scalar (e.g. MagicMock
        from a sloppy test, numpy/mlx scalar from mlx-lm) must not be trusted
        as a rate — the helper coerces to 0 and uses fallbacks instead."""
        stats = TimingStats(prompt_eval_count=10, eval_count=5)
        bogus = MagicMock()
        # bogus would otherwise be truthy and silently absorbed via __int__.
        _derive_timing_stats(stats, bogus, bogus, eval_timer_ns=200_000_000)
        # Both rates coerced to 0; both counts > 0 takes the 50/50 branch.
        assert isinstance(stats.prompt_eval_duration, int)
        assert isinstance(stats.eval_duration, int)
        assert stats.prompt_eval_duration == 100_000_000
        assert stats.eval_duration == 100_000_000

    def test_no_rates_eval_count_only(self):
        """Underdetermined fallback: when both rates are missing and only
        eval_count > 0, the full timer is assigned to decode."""
        stats = TimingStats(prompt_eval_count=0, eval_count=5)
        _derive_timing_stats(stats, 0.0, 0.0, eval_timer_ns=200_000_000)
        assert stats.prompt_eval_duration == 0
        assert stats.eval_duration == 200_000_000

    def test_no_rates_no_counts_stays_zero(self):
        """No tokens of either kind: both durations stay 0 regardless of
        wall-clock. The whole helper is a no-op for this case."""
        stats = TimingStats(prompt_eval_count=0, eval_count=0)
        _derive_timing_stats(stats, 0.0, 0.0, eval_timer_ns=200_000_000)
        assert stats.prompt_eval_duration == 0
        assert stats.eval_duration == 0


class TestMergeDefaultOptions:
    """Per-model defaults from ``models.json`` must layer under request options.

    Request-key wins per-key; keys absent from the request fall back to the
    model default.  Pre-fix, supplying *any* key in the request dropped *all*
    defaults — so a request that sent ``top_k`` without ``temperature``
    silently lost the model's default temperature and ran greedy (no sampler
    built).  Surfaced via opencode + ``mlx-community/Qwen3-Coder-Next-4bit``
    where opencode sent ``{top_k, top_p, min_p}`` and ``models.json``'s
    ``"temperature": 0.7`` vanished from the merge.
    """

    def test_none_request_yields_defaults(self):
        assert _merge_default_options({"temperature": 0.7}, None) == {
            "temperature": 0.7
        }

    def test_empty_request_yields_defaults(self):
        """``{}`` from ``build_inference_options`` (request supplied no params)
        must still apply model defaults."""
        assert _merge_default_options({"temperature": 0.7}, {}) == {"temperature": 0.7}

    def test_partial_request_layers_under_defaults(self):
        """Regression for the opencode case: top_k in request, temperature in
        defaults — both must end up in the merged dict."""
        merged = _merge_default_options(
            {"temperature": 0.7, "top_p": 0.8},
            {"top_k": 20, "min_p": 0.0},
        )
        assert merged == {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
        }

    def test_request_overrides_default_per_key(self):
        merged = _merge_default_options(
            {"temperature": 0.7, "top_p": 0.8},
            {"temperature": 0.2},
        )
        assert merged == {"temperature": 0.2, "top_p": 0.8}

    def test_empty_defaults_passes_request_through(self):
        assert _merge_default_options({}, {"temperature": 0.5}) == {"temperature": 0.5}

    def test_both_empty_yields_empty(self):
        assert _merge_default_options({}, None) == {}
        assert _merge_default_options({}, {}) == {}

    def test_none_defaults_accepted_symmetrically(self):
        """Defensive: helper accepts ``None`` for defaults the same way it does
        for request, so callers that haven't normalised the field don't crash."""
        assert _merge_default_options(None, {"temperature": 0.5}) == {
            "temperature": 0.5
        }
        assert _merge_default_options(None, None) == {}

    def test_does_not_mutate_inputs(self):
        defaults = {"temperature": 0.7}
        request = {"top_k": 20}
        _merge_default_options(defaults, request)
        assert defaults == {"temperature": 0.7}
        assert request == {"top_k": 20}


class TestBuildGenerateKwargs:
    def test_empty_options(self):
        assert _build_generate_kwargs(None) == {}
        assert _build_generate_kwargs({}) == {}

    def test_temperature_returns_sampler(self):
        """Text model: temperature should produce a sampler callable, not a temp key."""
        result = _build_generate_kwargs({"temperature": 0.7})
        assert "temp" not in result
        assert "temperature" not in result
        assert callable(result["sampler"])

    def test_sampling_params_folded_into_sampler(self):
        """Text model: top_p, top_k, min_p all folded into sampler callable."""
        result = _build_generate_kwargs(
            {"temperature": 0.5, "top_p": 0.9, "top_k": 40, "min_p": 0.05}
        )
        assert callable(result["sampler"])
        for key in ("temp", "top_p", "top_k", "min_p", "temperature"):
            assert key not in result

    def test_repetition_penalty_returns_logits_processors(self):
        """Text model: repetition_penalty produces logits_processors list."""
        result = _build_generate_kwargs({"repeat_penalty": 1.1, "repeat_last_n": 64})
        assert "repetition_penalty" not in result
        assert "repetition_context_size" not in result
        assert isinstance(result["logits_processors"], list)

    def test_temperature_vlm_unchanged(self):
        """VLM: sampling params passed directly, plus our thread-safe sampler
        (mlx-vlm's own compiled sampler is broken off the main thread, #708)."""
        result = _build_generate_kwargs({"temperature": 0.7}, is_vlm=True)
        assert callable(result.pop("sampler"))
        assert result == {"temperature": 0.7}

    def test_vlm_all_params_direct(self):
        """VLM: all sampling params passed as direct kwargs."""
        result = _build_generate_kwargs({"temperature": 0.5, "top_p": 0.9}, is_vlm=True)
        assert result["temperature"] == 0.5
        assert result["top_p"] == 0.9
        assert callable(result["sampler"])

    def test_vlm_no_temperature_no_sampler(self):
        """VLM without temperature: mlx-vlm keeps its greedy default."""
        result = _build_generate_kwargs({"top_p": 0.9}, is_vlm=True)
        assert "sampler" not in result

    def test_all_mappings(self):
        opts = {
            "temperature": 0.5,
            "top_p": 0.9,
            "top_k": 40,
            "seed": 42,
            "num_predict": 100,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
            "min_p": 0.05,
        }
        result = _build_generate_kwargs(opts)
        # Sampling params folded into sampler
        assert callable(result["sampler"])
        for key in ("temp", "top_p", "top_k", "min_p"):
            assert key not in result
        # Penalty params folded into logits_processors
        assert isinstance(result["logits_processors"], list)
        for key in ("repetition_penalty", "repetition_context_size"):
            assert key not in result
        # max_tokens still direct
        assert result["max_tokens"] == 100
        # seed in kwargs for _apply_seed to consume before generation
        assert result["seed"] == 42

    def test_stop_forwarded_in_kwargs(self):
        """stop sequences are returned in kwargs for downstream use."""
        result = _build_generate_kwargs({"stop": [".", "\n"]})
        assert "stop" in result
        assert result["stop"] == [".", "\n"]

    def test_stop_single_string_normalized(self):
        """A single stop string is normalized to a list."""
        result = _build_generate_kwargs({"stop": "."})
        assert result["stop"] == ["."]

    def test_stop_vlm_forwarded(self):
        result = _build_generate_kwargs({"stop": [".", "\n"]}, is_vlm=True)
        assert "stop" in result
        assert result["stop"] == [".", "\n"]

    def test_stop_empty_list_excluded(self):
        """Empty stop list should not be included in kwargs."""
        result = _build_generate_kwargs({"stop": []})
        assert "stop" not in result

    def test_frequency_presence_penalty_creates_processors(self):
        """frequency_penalty/presence_penalty create logits processors."""
        result = _build_generate_kwargs(
            {"frequency_penalty": 0.5, "presence_penalty": 0.3}
        )
        assert "frequency_penalty" not in result
        assert "presence_penalty" not in result
        assert "logits_processors" in result
        assert len(result["logits_processors"]) == 2
        assert callable(result["logits_processors"][0])
        assert callable(result["logits_processors"][1])

    def test_zero_penalty_skipped(self):
        """Zero values for frequency/presence penalty are skipped."""
        result = _build_generate_kwargs(
            {"frequency_penalty": 0.0, "presence_penalty": 0.0}
        )
        assert "logits_processors" not in result

    def test_frequency_penalty_combined_with_repeat(self):
        """Frequency penalty appends to repeat_penalty processors."""
        result = _build_generate_kwargs(
            {"repeat_penalty": 1.1, "frequency_penalty": 0.5}
        )
        assert "logits_processors" in result
        assert len(result["logits_processors"]) == 2
        assert callable(result["logits_processors"][0])
        assert callable(result["logits_processors"][1])

    def test_unknown_options_ignored(self):
        result = _build_generate_kwargs({"unknown_key": 99})
        assert result == {}

    def test_no_sampler_without_sampling_params(self):
        """No sampler created when only non-sampling params present."""
        result = _build_generate_kwargs({"num_predict": 100})
        assert "sampler" not in result
        assert result["max_tokens"] == 100

    def test_make_sampler_none_raises(self, monkeypatch):
        """When make_sampler is None (mlx-lm not installed), should raise RuntimeError."""
        from applerum.engine import generation_options as _genopt_mod

        monkeypatch.setattr(_genopt_mod, "make_sampler", None)
        with pytest.raises(RuntimeError, match="mlx-lm is not installed"):
            _build_generate_kwargs({"temperature": 0.7})

    def test_make_logits_processors_none_raises(self, monkeypatch):
        """When make_logits_processors is None (mlx-lm not installed), should raise RuntimeError."""
        from applerum.engine import generation_options as _genopt_mod

        monkeypatch.setattr(_genopt_mod, "make_logits_processors", None)
        with pytest.raises(RuntimeError, match="mlx-lm is not installed"):
            _build_generate_kwargs({"repeat_penalty": 1.1})

    def test_seed_in_text_kwargs_for_apply_seed(self):
        """Text model: seed must be in kwargs so _apply_seed can read it."""
        result = _build_generate_kwargs({"seed": 42})
        assert result["seed"] == 42

    def test_vlm_seed_in_kwargs(self):
        """VLM: seed should be in kwargs (mlx-vlm accepts it directly)."""
        result = _build_generate_kwargs({"seed": 42}, is_vlm=True)
        assert result["seed"] == 42

    def test_repeat_last_n_without_penalty_warns(self, caplog):
        """repeat_last_n alone is a no-op — should warn and not build processors."""
        with caplog.at_level(logging.WARNING, logger="applerum.engine.inference"):
            result = _build_generate_kwargs({"repeat_last_n": 64})
        assert "logits_processors" not in result
        assert any("repeat_last_n" in r.message for r in caplog.records)

    def test_sampling_without_temperature_no_sampler(self):
        """top_k/top_p/min_p without temperature should not build a sampler.

        make_sampler defaults temp=0.0 (greedy), which makes other sampling
        params irrelevant — a silent regression from old behavior.
        """
        result = _build_generate_kwargs({"top_k": 40})
        assert "sampler" not in result


def _drive_penalty(processor, prompt, generated, vocab=4, as_array=True, rows=1):
    """Drive *processor* the way every generation path does (#757): one call
    per sampled token, the history growing by the newest generated token.
    The first call's history is the prompt — its last token (exclusive mlx-lm
    path) or all of it (batched / mlx-vlm) — and must never be penalized."""
    out = None
    for n in range(len(generated) + 1):
        history = list(prompt) + list(generated[:n])
        tokens = mx.array(history) if as_array else history
        out = processor(tokens, mx.full((rows, vocab), 10.0))
    return out


class TestPenaltyProcessors:
    """OpenAI frequency/presence penalties over the *generated* tokens."""

    def test_first_call_never_penalizes_prompt(self):
        """The first call's history is prompt only; on the batched/VLM paths
        that's the full prompt, so seeding from it would ban common prompt
        tokens on a long prompt."""
        for make in (
            _make_frequency_penalty_processor,
            _make_presence_penalty_processor,
        ):
            out = make(1.0)(mx.array([0, 0, 0, 1]), mx.full((1, 4), 10.0))
            assert mx.allclose(out, mx.full((1, 4), 10.0)).item()

    def test_prompt_tokens_not_counted_later(self):
        processor = _make_frequency_penalty_processor(1.0)
        out = _drive_penalty(processor, prompt=[0, 0, 0], generated=[1])
        assert mx.allclose(out, mx.array([[10.0, 9.0, 10.0, 10.0]])).item()

    def test_frequency_penalty_counts_generated(self):
        processor = _make_frequency_penalty_processor(0.5)
        out = _drive_penalty(processor, prompt=[3], generated=[0, 1, 0])
        assert mx.allclose(out, mx.array([[9.0, 9.5, 10.0, 10.0]])).item()

    def test_presence_penalty_once_per_seen_token(self):
        processor = _make_presence_penalty_processor(0.5)
        out = _drive_penalty(processor, prompt=[3], generated=[0, 1, 0])
        assert mx.allclose(out, mx.array([[9.5, 9.5, 10.0, 10.0]])).item()

    def test_presence_penalty_persists_across_steps(self):
        """Logits are fresh every call, so every seen token is re-penalized
        on every step, not just the newly seen one."""
        processor = _make_presence_penalty_processor(0.5)
        out = _drive_penalty(processor, prompt=[3], generated=[0, 1, 2])
        assert mx.allclose(out, mx.array([[9.5, 9.5, 9.5, 10.0]])).item()

    def test_list_history(self):
        processor = _make_frequency_penalty_processor(1.0)
        out = _drive_penalty(processor, prompt=[3], generated=[0, 0], as_array=False)
        assert mx.allclose(out, mx.array([[8.0, 10.0, 10.0, 10.0]])).item()

    def test_one_dimensional_logits(self):
        processor = _make_frequency_penalty_processor(1.0)
        processor(mx.array([3]), mx.full((4,), 10.0))
        out = processor(mx.array([3, 1]), mx.full((4,), 10.0))
        assert mx.allclose(out, mx.array([10.0, 9.0, 10.0, 10.0])).item()

    def test_empty_first_history_still_counts_next_token(self):
        """A caller whose first call carries an empty history must not make
        the next call (re)initialize instead of counting its token."""
        processor = _make_frequency_penalty_processor(1.0)
        processor(mx.array([], dtype=mx.int32), mx.full((1, 4), 10.0))
        processor(mx.array([0]), mx.full((1, 4), 10.0))
        out = processor(mx.array([0, 1]), mx.full((1, 4), 10.0))
        assert mx.allclose(out, mx.array([[9.0, 9.0, 10.0, 10.0]])).item()

    def test_zero_penalty_returns_unchanged(self):
        for make in (
            _make_frequency_penalty_processor,
            _make_presence_penalty_processor,
        ):
            out = _drive_penalty(make(0.0), prompt=[3], generated=[0, 1])
            assert mx.allclose(out, mx.full((1, 4), 10.0)).item()

    def test_empty_history_returns_unchanged(self):
        processor = _make_frequency_penalty_processor(1.0)
        out = processor([], mx.full((1, 4), 10.0))
        assert mx.allclose(out, mx.full((1, 4), 10.0)).item()

    def test_out_of_range_token_ignored(self):
        processor = _make_frequency_penalty_processor(1.0)
        out = _drive_penalty(processor, prompt=[3], generated=[9, 0])
        assert mx.allclose(out, mx.array([[9.0, 10.0, 10.0, 10.0]])).item()

    def test_preserves_logits_dtype(self):
        processor = _make_frequency_penalty_processor(1.0)
        processor(mx.array([3]), mx.full((1, 4), 10.0, dtype=mx.bfloat16))
        out = processor(mx.array([3, 0]), mx.full((1, 4), 10.0, dtype=mx.bfloat16))
        assert out.dtype == mx.bfloat16


class TestStopSequenceHandling:
    """Tests for stop sequence handling in _full_completion."""

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_stop_sequences_truncate_text(
        self, mock_inner, mock_ref, mock_locked
    ):
        """_full_completion should truncate text at the first stop sequence."""
        gen_kwargs = {"stop": ["D"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {
            "text": "A B C D E F G",
            "done": True,
            "stats": stats,
        }

        result = await _full_completion(lm, "prompt", 50, gen_kwargs, stats)
        assert result["text"] == "A B C "
        assert result["finish_reason"] == "stop"

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_multiple_stop_sequences_earliest_wins(
        self, mock_inner, mock_ref, mock_locked
    ):
        """Earliest match across all stop sequences should be used (not list-order)."""
        gen_kwargs = {"stop": ["ef", "cd"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {"text": "ab cd ef", "done": True, "stats": stats}

        result = await _full_completion(lm, "prompt", 50, gen_kwargs, stats)
        assert result["text"] == "ab "
        assert result["finish_reason"] == "stop"

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_prefix_stop_ordering(self, mock_inner, mock_ref, mock_locked):
        """When one stop is a prefix of another, the earlier position wins."""
        gen_kwargs = {"stop": ["X", "aX"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {"text": "aXb", "done": True, "stats": stats}

        result = await _full_completion(lm, "prompt", 50, gen_kwargs, stats)
        assert result["text"] == ""
        assert result["finish_reason"] == "stop"

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_stop_sequence_hit_overrides_length_done_reason(
        self, mock_inner, mock_ref, mock_locked
    ):
        """A post-hoc stop-sequence hit means the user-visible generation ended
        at the stop, so it must win over a mlx-lm done_reason='length' (max_tokens
        reached after the stop sequence was already emitted). Otherwise routers
        keyed on done_reason would report 'length' for a stop-truncated response."""
        gen_kwargs = {"stop": ["D"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {
            "text": "A B C D E F G",
            "done": True,
            "stats": stats,
            "done_reason": "length",
        }

        result = await _full_completion(lm, "prompt", 50, gen_kwargs, stats)
        assert result["text"] == "A B C "
        assert result["finish_reason"] == "stop"
        # #711: the stop hit replaces "length" with "stop" (matching the
        # streaming done chunk) rather than dropping done_reason, so the
        # Anthropic router maps it to stop_reason "stop_sequence", and the
        # matched string is surfaced for its stop_sequence field.
        assert result["done_reason"] == "stop"
        assert result["stop_sequence"] == "D"

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_length_done_reason_preserved_without_stop_hit(
        self, mock_inner, mock_ref, mock_locked
    ):
        """When a stop sequence is configured but not matched, a length
        done_reason must survive (genuine max_tokens truncation)."""
        gen_kwargs = {"stop": ["Z"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {
            "text": "A B C",
            "done": True,
            "stats": stats,
            "done_reason": "length",
        }

        result = await _full_completion(lm, "prompt", 50, gen_kwargs, stats)
        assert result["text"] == "A B C"
        assert result["done_reason"] == "length"
        assert "finish_reason" not in result

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_no_stop_match(self, mock_inner, mock_ref, mock_locked):
        """When no stop sequence matches, text remains unchanged."""
        gen_kwargs = {"stop": ["D"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {"text": "A B C", "done": True, "stats": stats}

        result = await _full_completion(lm, "prompt", 50, gen_kwargs, stats)
        assert result["text"] == "A B C"
        assert "finish_reason" not in result

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_stop_sequence_updates_eval_count(
        self, mock_inner, mock_ref, mock_locked
    ):
        """eval_count must be updated to the truncated token count, not max_tokens."""
        from applerum.utils.timing import TimingStats

        gen_kwargs = {"stop": ["STOP"]}
        stats = TimingStats()
        stats.eval_count = 200  # mlx-lm generated full max_tokens
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None
        lm.text_tokenizer.encode.return_value = [10, 20, 30]  # 3 tokens

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {
            "text": "foo STOP bar",
            "done": True,
            "stats": stats,
        }

        result = await _full_completion(lm, "prompt", 200, gen_kwargs, stats)
        assert result["text"] == "foo "
        assert result["finish_reason"] == "stop"
        assert stats.eval_count == 3
        lm.text_tokenizer.encode.assert_called_once_with(
            "foo ", add_special_tokens=False
        )

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_no_stop_match_eval_count_unchanged(
        self, mock_inner, mock_ref, mock_locked
    ):
        """eval_count is unchanged when no stop sequence fires."""
        from applerum.utils.timing import TimingStats

        gen_kwargs = {"stop": ["STOP"]}
        stats = TimingStats()
        stats.eval_count = 50
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {
            "text": "hello world",
            "done": True,
            "stats": stats,
        }

        await _full_completion(lm, "prompt", 200, gen_kwargs, stats)
        assert stats.eval_count == 50

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_thinking_aware_stop_inside_think_not_truncated(
        self, mock_inner, mock_ref, mock_locked
    ):
        """Issue #588: with thinking_expected, a stop string inside <think> must
        not truncate — generation is reported as not stopped."""
        gen_kwargs = {"stop": ["three"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        raw = "<think>one two three four</think>\nThe visible answer"
        mock_inner.return_value = {"text": raw, "done": True, "stats": stats}

        result = await _full_completion(
            lm, "prompt", 50, gen_kwargs, stats, thinking_expected=True
        )
        assert result["text"] == raw
        assert "finish_reason" not in result

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_thinking_aware_stop_in_visible_still_fires(
        self, mock_inner, mock_ref, mock_locked
    ):
        """Issue #588: a stop string in the visible region (after </think>) must
        still truncate when thinking_expected is set."""
        gen_kwargs = {"stop": ["three"]}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {
            "text": "<think>reasoning</think>\nThe answer is three!",
            "done": True,
            "stats": stats,
        }

        result = await _full_completion(
            lm, "prompt", 50, gen_kwargs, stats, thinking_expected=True
        )
        assert result["text"] == "<think>reasoning</think>\nThe answer is "
        assert result["finish_reason"] == "stop"

    @patch("applerum.engine.inference._inference_locked")
    @patch("applerum.engine.inference._inference_ref")
    @patch("applerum.engine.inference._full_completion_inner")
    async def test_stop_not_in_kwargs_no_effect(
        self, mock_inner, mock_ref, mock_locked
    ):
        """When stop is not in gen_kwargs, text passes through unchanged."""
        gen_kwargs = {}
        stats = MagicMock()
        lm = MagicMock()
        lm.inference_queue_timeout = 30.0
        lm.sync_mode = None

        mock_locked.return_value.__aenter__.return_value = None
        mock_ref.return_value.__enter__.return_value = None
        mock_inner.return_value = {"text": "A B C D", "done": True, "stats": stats}

        result = await _full_completion(lm, "prompt", 50, gen_kwargs, stats)
        assert result["text"] == "A B C D"
        assert "finish_reason" not in result


class TestApplySeed:
    def test_apply_seed_consume_pops(self):
        """_apply_seed(consume=True) should pop seed — text models must not forward it."""
        kwargs = {"seed": 42, "max_tokens": 100}
        with patch("applerum.engine.generation_options.mx") as mock_mx:
            _apply_seed(kwargs, consume=True)
        assert "seed" not in kwargs
        mock_mx.random.seed.assert_called_once_with(42)

    def test_apply_seed_no_consume_keeps(self):
        """_apply_seed(consume=False) should keep seed — VLMs forward it to mlx-vlm."""
        kwargs = {"seed": 42, "max_tokens": 100}
        with patch("applerum.engine.generation_options.mx") as mock_mx:
            _apply_seed(kwargs, consume=False)
        assert "seed" in kwargs
        mock_mx.random.seed.assert_called_once_with(42)

    def test_apply_seed_no_seed_uses_entropy(self):
        """No seed → seed from OS entropy, fresh per request (#708)."""
        seeds = []
        for _ in range(2):
            kwargs = {"max_tokens": 100}
            with patch("applerum.engine.generation_options.mx") as mock_mx:
                _apply_seed(kwargs)
            mock_mx.random.seed.assert_called_once()
            seeds.append(mock_mx.random.seed.call_args.args[0])
            assert kwargs == {"max_tokens": 100}
        assert seeds[0] != seeds[1]


class TestExtractImages:
    def test_no_images(self):
        messages = [{"role": "user", "content": "hi"}]
        assert _extract_images(messages) is None

    def test_multiple_messages(self):
        messages = [
            {
                "role": "user",
                "content": "first",
                "images": ["data:image/png;base64,QQ=="],
            },
            {"role": "user", "content": "second", "images": ["https://x/y.png"]},
        ]
        result = _extract_images(messages)
        assert result == ["data:image/png;base64,QQ==", "https://x/y.png"]

    def test_local_path_passes_through(self):
        """OpenAI/Anthropic image refs share this field and may be file paths —
        the raw-base64 wrap belongs to the Ollama schemas, not here (#714)."""
        messages = [{"role": "user", "content": "x", "images": ["/tmp/a.png"]}]
        assert _extract_images(messages) == ["/tmp/a.png"]

    def test_empty_images_list(self):
        messages = [{"role": "user", "content": "hi", "images": []}]
        assert _extract_images(messages) is None


class TestInjectToolsIntoSystem:
    def test_with_existing_system(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
        ]
        tools = [
            {
                "function": {
                    "name": "search",
                    "description": "Search the web",
                    "parameters": {},
                }
            }
        ]
        result = _inject_tools_into_system(messages, tools)
        assert result[0]["role"] == "system"
        assert "search" in result[0]["content"]
        assert "You are helpful." in result[0]["content"]
        # Original should not be modified
        assert "search" not in messages[0]["content"]

    def test_without_system(self):
        messages = [{"role": "user", "content": "hi"}]
        tools = [
            {
                "function": {
                    "name": "func",
                    "description": "A function",
                    "parameters": {},
                }
            }
        ]
        result = _inject_tools_into_system(messages, tools)
        assert result[0]["role"] == "system"
        assert "func" in result[0]["content"]
        assert result[1] == messages[0]

    def test_tool_without_function_key(self):
        messages = [{"role": "user", "content": "hi"}]
        tools = [{"name": "direct_tool", "description": "Direct", "parameters": {}}]
        result = _inject_tools_into_system(messages, tools)
        assert "direct_tool" in result[0]["content"]

    def test_system_message_with_none_content_does_not_crash(self):
        """A system message with content=None (permitted by OpenAIChatMessage)
        must not 500 on the string concat (#636)."""
        messages = [
            {"role": "system", "content": None},
            {"role": "user", "content": "hi"},
        ]
        tools = [{"name": "s", "description": "d", "parameters": {}}]
        result = _inject_tools_into_system(messages, tools)
        assert result[0]["role"] == "system"
        assert "s" in result[0]["content"]


class TestAddNativeToolHint:
    def test_appends_hint_when_function_pattern_present(self):
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {
                "role": "system",
                "content": "Use this format: <function=Name>...</function>",
            },
            {"role": "user", "content": "hi"},
        ]
        result = _add_native_tool_hint(messages)
        assert "native tool call format" in result[0]["content"]
        # Original not modified
        assert "native" not in messages[0]["content"]

    def test_appends_hint_when_tool_calls_pattern_present(self):
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {"role": "system", "content": "Mistral format: [TOOL_CALLS] [...]"},
        ]
        result = _add_native_tool_hint(messages)
        assert "native tool call format" in result[0]["content"]

    def test_appends_hint_when_python_tag_pattern_present(self):
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {"role": "system", "content": "Use <|python_tag|>{...}"},
        ]
        result = _add_native_tool_hint(messages)
        assert "native tool call format" in result[0]["content"]

    def test_no_hint_for_qwen_native_tool_call(self):
        """`<tool_call>` is Qwen's native format — must not trigger the hint.

        For Qwen models, client instructions describing `<tool_call>` match
        the model's actual native format.  Adding the hint would tell the
        model to "disregard" instructions that are correct for it.
        """
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {"role": "system", "content": "Use <tool_call>{...}</tool_call>"},
        ]
        result = _add_native_tool_hint(messages)
        assert "native tool call format" not in result[0]["content"]

    def test_no_hint_when_pattern_is_in_template(self):
        """Skip patterns that the model's own chat template uses natively.

        Mistral's template literally contains `[TOOL_CALLS]`, so client
        instructions referencing that pattern match the native format and
        should not trigger the override.
        """
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {"role": "system", "content": "Use [TOOL_CALLS] [...]"},
        ]
        # Mistral-style template — contains [TOOL_CALLS] natively
        template_text = "{% if tools %}[TOOL_CALLS] {{ tools }}{% endif %}"
        result = _add_native_tool_hint(messages, template_text)
        assert "native tool call format" not in result[0]["content"]

    def test_hint_fires_when_pattern_not_in_template(self):
        """Pattern in system message but NOT in template → hint fires."""
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {"role": "system", "content": "Use <function=Name>...</function>"},
        ]
        # Gemma 4-style template — uses <|tool_call> tokens, not <function=
        template_text = "{% if tools %}<|tool_call>{{ tools }}<tool_call|>{% endif %}"
        result = _add_native_tool_hint(messages, template_text)
        assert "native tool call format" in result[0]["content"]

    def test_no_hint_when_no_conflict_pattern(self):
        """Plain system prompts without conflicting format instructions are untouched."""
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "hi"},
        ]
        result = _add_native_tool_hint(messages)
        assert result[0]["content"] == "You are a helpful coding assistant."

    def test_no_system_message_is_noop(self):
        from applerum.engine.inference import _add_native_tool_hint

        messages = [{"role": "user", "content": "<function=foo>bar</function>"}]
        result = _add_native_tool_hint(messages)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert "native tool call format" not in result[0]["content"]

    def test_not_duplicated(self):
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {"role": "system", "content": "Use <function=Name>...</function>"},
        ]
        result = _add_native_tool_hint(messages)
        result2 = _add_native_tool_hint(result)
        assert result2[0]["content"].count("native tool call format") == 1

    def test_non_string_content_is_noop(self):
        from applerum.engine.inference import _add_native_tool_hint

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "<function=foo>"}],
            },
        ]
        result = _add_native_tool_hint(messages)
        assert result[0]["content"] == [{"type": "text", "text": "<function=foo>"}]


class TestConvertToolMessagesToResponses:
    def test_no_tool_messages_unchanged(self):
        """Messages without role=tool pass through unchanged."""
        from applerum.engine.inference import _convert_tool_messages_to_responses

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        result = _convert_tool_messages_to_responses(messages)
        assert result == messages

    def test_tool_message_merged_into_preceding_assistant(self):
        """role=tool messages become tool_responses on the preceding assistant message."""
        from applerum.engine.inference import _convert_tool_messages_to_responses

        messages = [
            {"role": "user", "content": "search for cats"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "search", "arguments": {"q": "cats"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "found 3 cats"},
            {"role": "user", "content": "thanks"},
        ]
        result = _convert_tool_messages_to_responses(messages)
        # role=tool message should be gone
        assert not any(m.get("role") == "tool" for m in result)
        # tool_responses should be on the assistant message (index 1)
        assert result[1]["role"] == "assistant"
        assert result[1]["tool_responses"] == [
            {"name": "search", "response": "found 3 cats"}
        ]
        # Intermediate assistant gets newline content to close the model turn
        assert result[1]["content"] == "\n"
        # user message still present
        assert result[2] == {"role": "user", "content": "thanks"}

    def test_multiple_tool_results_merged_into_assistant(self):
        """Multiple consecutive tool messages merged into preceding assistant."""
        from applerum.engine.inference import _convert_tool_messages_to_responses

        messages = [
            {"role": "user", "content": "do things"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "read", "arguments": {"f": "a.py"}},
                    },
                    {
                        "id": "tc2",
                        "type": "function",
                        "function": {"name": "write", "arguments": {"f": "b.py"}},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "contents of a"},
            {"role": "tool", "tool_call_id": "tc2", "content": "ok"},
        ]
        result = _convert_tool_messages_to_responses(messages)
        # Both tool responses merged into the assistant message
        assert result[1]["role"] == "assistant"
        assert len(result[1]["tool_responses"]) == 2
        assert result[1]["tool_responses"][0]["name"] == "read"
        assert result[1]["tool_responses"][1]["name"] == "write"
        # Only 2 messages remain (user + assistant)
        assert len(result) == 2

    def test_tool_name_resolved_from_preceding_assistant(self):
        """Tool name is resolved from the assistant's tool_calls by matching tool_call_id."""
        from applerum.engine.inference import _convert_tool_messages_to_responses

        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": {"cmd": "ls"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": "file1\nfile2"},
        ]
        result = _convert_tool_messages_to_responses(messages)
        tool_resp_msg = [m for m in result if "tool_responses" in m]
        assert tool_resp_msg[0]["tool_responses"][0]["name"] == "Bash"

    def test_last_assistant_keeps_empty_content(self):
        """Last assistant with tool_responses keeps empty content for model continuation."""
        from applerum.engine.inference import _convert_tool_messages_to_responses

        messages = [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "done"},
        ]
        result = _convert_tool_messages_to_responses(messages)
        # Last message — content stays empty so model turn stays open
        assert result[1]["content"] == ""

    def test_intermediate_assistant_gets_newline_content(self):
        """Intermediate assistant with tool_responses gets newline to close model turn."""
        from applerum.engine.inference import _convert_tool_messages_to_responses

        messages = [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "file1"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc2",
                        "type": "function",
                        "function": {"name": "Read", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc2", "content": "contents"},
        ]
        result = _convert_tool_messages_to_responses(messages)
        # First assistant (intermediate) gets newline to close turn
        assert result[1]["content"] == "\n"
        assert result[1]["tool_responses"][0]["name"] == "Bash"
        # Second assistant (last) keeps empty content
        assert result[2]["content"] == ""
        assert result[2]["tool_responses"][0]["name"] == "Read"

    def test_original_messages_not_modified(self):
        """Conversion does not mutate the input list."""
        from applerum.engine.inference import _convert_tool_messages_to_responses

        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "foo", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "bar"},
        ]
        original_len = len(messages)
        _convert_tool_messages_to_responses(messages)
        assert len(messages) == original_len
        assert messages[1]["role"] == "tool"


class TestApplyChatTemplateText:
    def test_basic(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        messages = [{"role": "user", "content": "hi"}]
        result = apply_chat_template_text(tokenizer, messages)
        assert result == "formatted prompt"
        tokenizer.apply_chat_template.assert_called_once_with(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def test_with_tools_supported(self):
        """Default (enable_thinking=None) + tools → enable_thinking=False (backward compat)."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="prompt with tools")
        messages = [{"role": "user", "content": "hi"}]
        tools = [{"type": "function", "function": {"name": "f"}}]
        caps = TemplateCaps(supports_tools=True, supports_enable_thinking=True)
        apply_chat_template_text(tokenizer, messages, tools, caps)
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["tools"] == tools
        assert call_kwargs["enable_thinking"] is False

    def test_with_tools_not_supported(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        messages = [{"role": "user", "content": "hi"}]
        tools = [
            {
                "type": "function",
                "function": {"name": "f", "description": "desc", "parameters": {}},
            }
        ]
        caps = TemplateCaps(supports_tools=False)
        apply_chat_template_text(tokenizer, messages, tools, caps)
        # Should inject tools into system message instead
        call_args = tokenizer.apply_chat_template.call_args[0][0]
        assert call_args[0]["role"] == "system"
        assert "f" in call_args[0]["content"]

    def test_fallback_on_template_error(self):
        tokenizer = MagicMock()
        call_count = [0]

        def side_effect(messages, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1 and "tools" in kwargs:
                raise TypeError("tools not supported")
            return "fallback prompt"

        tokenizer.apply_chat_template = side_effect
        messages = [{"role": "user", "content": "hi"}]
        tools = [
            {
                "type": "function",
                "function": {"name": "f", "description": "d", "parameters": {}},
            }
        ]
        caps = TemplateCaps(supports_tools=True)
        result = apply_chat_template_text(tokenizer, messages, tools, caps)
        assert result == "fallback prompt"
        assert call_count[0] == 2

    def test_fallback_preserves_enable_thinking(self):
        """When tools kwarg fails and falls back to injection, enable_thinking is preserved."""
        tokenizer = MagicMock()
        call_count = [0]
        retry_kwargs = {}

        def side_effect(messages, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1 and "tools" in kwargs:
                raise TypeError("tools not supported")
            retry_kwargs.update(kwargs)
            return "fallback prompt"

        tokenizer.apply_chat_template = side_effect
        messages = [{"role": "user", "content": "hi"}]
        tools = [
            {
                "type": "function",
                "function": {"name": "f", "description": "d", "parameters": {}},
            }
        ]
        caps = TemplateCaps(supports_tools=True, supports_enable_thinking=True)
        result = apply_chat_template_text(
            tokenizer, messages, tools, caps, enable_thinking=False
        )
        assert result == "fallback prompt"
        assert retry_kwargs.get("enable_thinking") is False
        assert "tools" not in retry_kwargs

    def test_enable_thinking_true(self):
        """Explicit enable_thinking=True → passed through to template."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        messages = [{"role": "user", "content": "hi"}]
        caps = TemplateCaps(supports_tools=False, supports_enable_thinking=True)
        apply_chat_template_text(tokenizer, messages, caps=caps, enable_thinking=True)
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is True

    def test_enable_thinking_false(self):
        """Explicit enable_thinking=False → passed through to template."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        messages = [{"role": "user", "content": "hi"}]
        caps = TemplateCaps(supports_tools=False, supports_enable_thinking=True)
        apply_chat_template_text(tokenizer, messages, caps=caps, enable_thinking=False)
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is False

    def test_enable_thinking_none_no_tools_defaults_true(self):
        """enable_thinking=None + no tools → defaults to True."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        messages = [{"role": "user", "content": "hi"}]
        caps = TemplateCaps(supports_tools=False, supports_enable_thinking=True)
        apply_chat_template_text(tokenizer, messages, caps=caps)
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is True

    def test_enable_thinking_true_with_tools(self):
        """Explicit enable_thinking=True + tools → both tools and enable_thinking=True passed."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        messages = [{"role": "user", "content": "hi"}]
        tools = [{"type": "function", "function": {"name": "f"}}]
        caps = TemplateCaps(supports_tools=True, supports_enable_thinking=True)
        apply_chat_template_text(tokenizer, messages, tools, caps, enable_thinking=True)
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["tools"] == tools
        assert call_kwargs["enable_thinking"] is True

    def test_enable_thinking_not_supported(self):
        """caps.supports_enable_thinking=False → enable_thinking kwarg not passed."""
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="prompt")
        messages = [{"role": "user", "content": "hi"}]
        caps = TemplateCaps(supports_tools=False, supports_enable_thinking=False)
        apply_chat_template_text(tokenizer, messages, caps=caps, enable_thinking=True)
        call_kwargs = tokenizer.apply_chat_template.call_args[1]
        assert "enable_thinking" not in call_kwargs

    def test_no_caps_defaults(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(return_value="result")
        apply_chat_template_text(tokenizer, [], None, caps=None)
        tokenizer.apply_chat_template.assert_called_once()

    def test_template_fails_completely(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(side_effect=RuntimeError("broken"))
        with pytest.raises(RuntimeError, match="Chat template failed"):
            apply_chat_template_text(tokenizer, [], None)

    def test_tools_kwarg_fails_then_injection_fails(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template = MagicMock(
            side_effect=TypeError("all calls fail")
        )
        tools = [
            {
                "type": "function",
                "function": {"name": "f", "description": "d", "parameters": {}},
            }
        ]
        caps = TemplateCaps(supports_tools=True)
        with pytest.raises(
            RuntimeError, match="Chat template failed even without tools"
        ):
            apply_chat_template_text(tokenizer, [], tools, caps)


class TestApplyChatTemplateVlm:
    def test_vlm_tools_with_images_injects_not_ignores(self, caplog):
        """tools+images now inject image markers (no warn-and-ignore) (#428)."""
        from applerum.engine.inference import _apply_chat_template_vlm

        mock_processor = MagicMock()
        mock_tok = MagicMock()
        mock_tok.image_token = "<|image|>"
        mock_tok.apply_chat_template.side_effect = lambda messages, **kwargs: (
            "<|image|>describe"
        )
        mock_processor.tokenizer = mock_tok
        mock_model = MagicMock()

        tools = [{"type": "function", "function": {"name": "test"}}]

        with caplog.at_level(logging.WARNING, logger="applerum.engine.inference"):
            _apply_chat_template_vlm(
                mock_processor,
                mock_model,
                [{"role": "user", "content": "describe"}],
                images=["img.jpg"],
                tools=tools,
            )

        sent = mock_tok.apply_chat_template.call_args[0][0]
        user = [m for m in sent if m["role"] == "user"][-1]
        assert {"type": "image"} in user["content"]
        assert "will be ignored" not in caplog.text

    def test_vlm_template(self):
        from applerum.engine.inference import _apply_chat_template_vlm

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_processor = MagicMock()
        mock_model = MagicMock()
        mock_model.config = {"model_type": "qwen2_vl"}

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            result = _apply_chat_template_vlm(
                mock_processor,
                mock_model,
                [{"role": "user", "content": "describe"}],
                images=["img.jpg"],
            )

        assert result == "vlm prompt"
        mock_mlx_vlm.apply_chat_template.assert_called_once()

    def test_vlm_template_no_config(self):
        from applerum.engine.inference import _apply_chat_template_vlm

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "result"
        mock_processor = MagicMock()
        mock_model = MagicMock(spec=[])  # no config attr

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            result = _apply_chat_template_vlm(
                mock_processor,
                mock_model,
                [{"role": "user", "content": "hi"}],
            )
        assert result == "result"

    def test_vlm_template_forwards_enable_thinking(self):
        """No-tools VLM path forwards enable_thinking to mlx_vlm (-> tokenizer)."""
        from applerum.engine.inference import _apply_chat_template_vlm

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_model = MagicMock()
        mock_model.config = {"model_type": "qwen2_vl"}

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            _apply_chat_template_vlm(
                MagicMock(),
                mock_model,
                [{"role": "user", "content": "describe"}],
                enable_thinking=False,
            )

        assert (
            mock_mlx_vlm.apply_chat_template.call_args.kwargs["enable_thinking"]
            is False
        )

    def test_vlm_template_omits_enable_thinking_when_none(self):
        """enable_thinking=None must not be forwarded (preserve template default)."""
        from applerum.engine.inference import _apply_chat_template_vlm

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        mock_model = MagicMock()
        mock_model.config = {"model_type": "qwen2_vl"}

        with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
            _apply_chat_template_vlm(
                MagicMock(),
                mock_model,
                [{"role": "user", "content": "describe"}],
            )

        assert (
            "enable_thinking" not in mock_mlx_vlm.apply_chat_template.call_args.kwargs
        )


class TestNormalizeToolCallsInMessages:
    """Normalise OpenAI-format tool_calls to flat format for chat templates."""

    def test_openai_format_converted(self):
        """OpenAI format produces union dict with both flat and nested keys."""
        messages = [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "London"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": "sunny"},
        ]
        result = _normalize_tool_calls_in_messages(messages)
        tc = result[1]["tool_calls"][0]
        # Flat keys (Qwen)
        assert tc["name"] == "get_weather"
        assert tc["arguments"] == {"city": "London"}
        # Nested keys (Gemma)
        assert tc["function"]["name"] == "get_weather"
        assert tc["function"]["arguments"] == {"city": "London"}
        # Preserved metadata
        assert tc["id"] == "call_abc"
        assert tc["type"] == "function"
        # Non-assistant messages unchanged
        assert result[0] == messages[0]
        assert result[2] == messages[2]

    def test_already_flat_format_gets_function_key(self):
        """Qwen-style {name, arguments: dict} gets function key added."""
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"name": "search", "arguments": {"q": "test"}},
                ],
            },
        ]
        result = _normalize_tool_calls_in_messages(messages)
        tc = result[0]["tool_calls"][0]
        assert tc["name"] == "search"
        assert tc["arguments"] == {"q": "test"}
        assert tc["function"]["name"] == "search"

    def test_no_tool_calls_unchanged(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        result = _normalize_tool_calls_in_messages(messages)
        assert result == messages

    def test_invalid_json_arguments(self):
        """Malformed JSON arguments fall back to empty dict."""
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_x",
                        "type": "function",
                        "function": {"name": "foo", "arguments": "not json"},
                    }
                ],
            },
        ]
        result = _normalize_tool_calls_in_messages(messages)
        assert result[0]["tool_calls"][0]["arguments"] == {}

    def test_assistant_tool_calls_missing_content_coerced_to_empty(self):
        """Assistant messages with tool_calls but no content key (e.g. from
        OpenAI router's model_dump(exclude_none=True) when client sends
        canonical content=null) must get content="" so chat templates that
        access message.content (Qwen3, Llama3, etc.) don't fail."""
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
        ]
        result = _normalize_tool_calls_in_messages(messages)
        assert result[0]["content"] == ""

    def test_assistant_tool_calls_none_content_coerced_to_empty(self):
        """Same coercion when content is explicitly None."""
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
        ]
        result = _normalize_tool_calls_in_messages(messages)
        assert result[0]["content"] == ""

    def test_assistant_tool_calls_existing_content_preserved(self):
        """Non-empty content on assistant tool-call messages is preserved."""
        messages = [
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
        ]
        result = _normalize_tool_calls_in_messages(messages)
        assert result[0]["content"] == "Let me check."


class TestGemma4TemplateOrdering:
    """Document Gemma 4 template ordering: system prompt before tool declarations.

    Gemma 4's chat template places the system prompt content *before* native
    ``<|tool>`` declarations.  When the system prompt is long and contains its
    own natural-language tool-usage instructions (e.g. Claude Code's system
    prompt), the model may follow those instructions instead of producing
    native ``<|tool_call>`` output.

    Qwen 3.5's template avoids this by placing explicit tool-calling format
    instructions (with examples) *before* the system prompt.
    """

    # Vendored chat templates (tests/fixtures/chat_templates/) so the
    # ordering assertions run in CI. Previously these pointed at
    # developer-machine model paths, so the whole class silently skipped.
    _TEMPLATE_DIR = Path(__file__).parent / "fixtures" / "chat_templates"
    GEMMA4_TEMPLATE = str(_TEMPLATE_DIR / "gemma-4-26b-a4b-it.jinja")
    QWEN35_TEMPLATE = str(_TEMPLATE_DIR / "Qwen3.5-27B.jinja")

    @staticmethod
    def _render(template_path, messages, tools=None, enable_thinking=None):
        """Render a Jinja2 chat template from file."""
        import os

        from jinja2 import BaseLoader, Environment

        if not os.path.exists(template_path):
            pytest.skip(f"Template not found: {template_path}")

        with open(template_path) as f:
            source = f.read()

        env = Environment(loader=BaseLoader())
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(
            ValueError(msg)
        )
        tmpl = env.from_string(source)

        kwargs = {
            "messages": messages,
            "add_generation_prompt": True,
            "bos_token": "<bos>",
        }
        if tools:
            kwargs["tools"] = tools
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return tmpl.render(**kwargs)

    def test_gemma4_system_before_tools(self):
        """Gemma 4 places system content before <|tool> declarations."""
        messages = [
            {"role": "system", "content": "SYSTEM_MARKER"},
            {"role": "user", "content": "hello"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "Bash",
                    "description": "Run a command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The command",
                            }
                        },
                        "required": ["command"],
                    },
                },
            }
        ]
        prompt = self._render(self.GEMMA4_TEMPLATE, messages, tools=tools)
        sys_pos = prompt.find("SYSTEM_MARKER")
        tool_pos = prompt.find("<|tool>")
        assert sys_pos != -1, "System content not found in prompt"
        assert tool_pos != -1, "Tool declaration not found in prompt"
        assert sys_pos < tool_pos, (
            f"Expected system content (pos {sys_pos}) before tool declarations "
            f"(pos {tool_pos}), but tools came first"
        )

    def test_qwen35_tools_before_system(self):
        """Qwen 3.5 places tool instructions before system content."""
        messages = [
            {"role": "system", "content": "SYSTEM_MARKER"},
            {"role": "user", "content": "hello"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "Bash",
                    "description": "Run a command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The command",
                            }
                        },
                        "required": ["command"],
                    },
                },
            }
        ]
        prompt = self._render(self.QWEN35_TEMPLATE, messages, tools=tools)
        sys_pos = prompt.find("SYSTEM_MARKER")
        tool_pos = prompt.find("# Tools")
        assert sys_pos != -1, "System content not found in prompt"
        assert tool_pos != -1, "Tool instructions not found in prompt"
        assert tool_pos < sys_pos, (
            f"Expected tool instructions (pos {tool_pos}) before system content "
            f"(pos {sys_pos}), but system came first"
        )

    def test_gemma4_thinking_disabled_by_default(self):
        """When enable_thinking is not passed, Gemma 4 forces empty thinking."""
        messages = [
            {"role": "user", "content": "hello"},
        ]
        prompt = self._render(self.GEMMA4_TEMPLATE, messages)
        assert "<|channel>thought\n<channel|>" in prompt, (
            "Expected empty thinking block when enable_thinking is not set"
        )

    def test_gemma4_thinking_enabled(self):
        """When enable_thinking=True, Gemma 4 allows the model to think."""
        messages = [
            {"role": "user", "content": "hello"},
        ]
        prompt = self._render(self.GEMMA4_TEMPLATE, messages, enable_thinking=True)
        assert "<|think|>" in prompt, (
            "Expected <|think|> token when enable_thinking=True"
        )
        assert "<|channel>thought\n<channel|>" not in prompt, (
            "Should NOT force empty thinking when enable_thinking=True"
        )


class TestGenerateCompletion:
    @pytest.mark.asyncio
    async def test_non_streaming(self, mock_manager):
        mock_mx = MagicMock()

        mock_mx.core = mock_mx

        mock_mlx_lm = MagicMock()
        mock_mlx_lm.generate.return_value = "Generated output"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                ) as mock_thread:
                    mock_thread.return_value = "Generated output"
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                    )

        assert result["text"] == "Generated output"
        assert result["done"] is True

    @pytest.mark.asyncio
    async def test_apply_chat_template(self, mock_manager):
        """When apply_chat_template=True, prompt is wrapped as a user message
        and passed through the chat template before generation."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()

        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.return_value = (
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        )

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="Generated output",
                ):
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                    )

        assert result["text"] == "Generated output"
        # Verify the chat template was applied with correct messages and caps
        lm.text_tokenizer.apply_chat_template.assert_called_once()
        call_args = lm.text_tokenizer.apply_chat_template.call_args
        messages = call_args[0][0]
        assert messages == [{"role": "user", "content": "Hello"}]
        # Should pass enable_thinking=False for /api/generate (no thinking extraction)
        assert call_args[1]["enable_thinking"] is False

    @pytest.mark.asyncio
    async def test_apply_chat_template_enable_thinking_true(self, mock_manager):
        """enable_thinking=True is forwarded to the chat template (not forced off)."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.return_value = "templated"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="out",
                ):
                    await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        enable_thinking=True,
                    )

        call_args = lm.text_tokenizer.apply_chat_template.call_args
        assert call_args[1]["enable_thinking"] is True

    @pytest.mark.asyncio
    async def test_default_generate_thinking_expected_matches_template(
        self, mock_manager
    ):
        """For the default /api/generate case (enable_thinking=None) the text
        template is told not to think (None->False), so thinking_expected must
        also be False — otherwise the splitter arms the 1024-char orphan buffer
        for thinking the model was never asked to produce."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        # Thinking-capable model (mock fixture sets supports_enable_thinking=True).
        lm.text_tokenizer.apply_chat_template.return_value = "templated"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="out",
                ):
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        # enable_thinking omitted -> None (default off for generate)
                    )

        # Template was told not to think...
        assert (
            lm.text_tokenizer.apply_chat_template.call_args[1]["enable_thinking"]
            is False
        )
        # ...so thinking_expected must agree.
        assert result["thinking_expected"] is False

    @pytest.mark.asyncio
    async def test_raw_mode_thinking_expected_false(self, mock_manager):
        """Raw mode injects no thinking instruction, so thinking_expected must
        be False even with enable_thinking=True — otherwise the generate
        router arms the orphan-</think> heuristic on un-templated output."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="out",
                ):
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=False,
                        enable_thinking=True,
                    )

        assert result["thinking_expected"] is False

    @pytest.mark.asyncio
    async def test_non_streaming_surfaces_thinking_expected(self, mock_manager):
        """Non-streaming result carries thinking_expected so routers can split."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.return_value = "templated"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="out",
                ):
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        enable_thinking=True,
                    )

        assert result["thinking_expected"] is True

    @pytest.mark.asyncio
    async def test_apply_chat_template_with_system(self, mock_manager):
        """System prompt becomes a proper system role message, not part of user content."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.return_value = "templated"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="output",
                ):
                    await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        system="You are helpful",
                    )

        call_args = lm.text_tokenizer.apply_chat_template.call_args
        messages = call_args[0][0]
        assert messages == [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

    @pytest.mark.asyncio
    async def test_apply_chat_template_fallback_on_error(self, mock_manager):
        """If the chat template fails (e.g. base model), fall back to raw prompt."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.side_effect = RuntimeError(
            "No chat template"
        )

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="output",
                ):
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                    )

        # Should succeed with the raw prompt, not raise
        assert result["text"] == "output"

    @pytest.mark.asyncio
    async def test_apply_chat_template_fallback_preserves_system(self, mock_manager):
        """When template fails, system prompt is prepended as plain text."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_lm = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.side_effect = RuntimeError(
            "No chat template"
        )

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_lm": mock_mlx_lm}):
                # Patch _full_completion to capture the prompt it receives
                with patch(
                    "applerum.engine.inference._full_completion",
                    new_callable=AsyncMock,
                ) as mock_full:
                    mock_full.return_value = {"text": "output", "done": True}
                    await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        system="You are helpful",
                    )

        # _full_completion receives (lm, prompt, max_tokens, gen_kwargs, stats, images)
        prompt_arg = mock_full.call_args[0][1]
        assert prompt_arg == "You are helpful\n\nHello"

    @pytest.mark.asyncio
    async def test_apply_chat_template_vlm_uses_vlm_template(self, mock_manager):
        """VLM models apply chat template via _apply_chat_template_vlm."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm formatted prompt"

        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference._full_completion",
                    new_callable=AsyncMock,
                ) as mock_full:
                    mock_full.return_value = {"text": "Hi", "done": True}
                    await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                    )

        # Text template should NOT be applied for VLM models
        lm.text_tokenizer.apply_chat_template.assert_not_called()
        # VLM template should be applied — prompt should be formatted
        mock_mlx_vlm.apply_chat_template.assert_called_once()
        prompt_arg = mock_full.call_args[0][1]
        assert prompt_arg == "vlm formatted prompt"

    @pytest.mark.asyncio
    async def test_vlm_generate_default_forwards_thinking_off(self, mock_manager):
        """/api/generate is off-by-default uniformly: a VLM call with `think`
        omitted forwards enable_thinking=False (the coerced default) to the VLM
        template — not None — so the explicit instruction matches the
        thinking_expected signal the router consumes."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"

        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference._full_completion",
                    new_callable=AsyncMock,
                    return_value={"text": "Hi", "done": True},
                ):
                    result = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        # enable_thinking omitted -> None -> coerced to False
                    )

        assert (
            mock_mlx_vlm.apply_chat_template.call_args.kwargs["enable_thinking"]
            is False
        )
        # ...and the surfaced signal agrees.
        assert result["thinking_expected"] is False

    @pytest.mark.asyncio
    async def test_apply_chat_template_vlm_with_system(self, mock_manager):
        """VLM models include system message in chat template."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm with system"

        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference._full_completion",
                    new_callable=AsyncMock,
                ) as mock_full:
                    mock_full.return_value = {"text": "Hi", "done": True}
                    await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=False,
                        apply_chat_template=True,
                        system="You are helpful",
                    )

        # Check messages passed to apply_chat_template include system
        call_args = mock_mlx_vlm.apply_chat_template.call_args
        messages = call_args[0][2]  # 3rd positional arg
        assert messages[0] == {"role": "system", "content": "You are helpful"}
        assert messages[1] == {"role": "user", "content": "Hello"}
        prompt_arg = mock_full.call_args[0][1]
        assert prompt_arg == "vlm with system"

    @pytest.mark.asyncio
    async def test_streaming(self, mock_manager):
        mock_mx = MagicMock()

        tokens = [
            StreamToken(
                text="Hello",
                token=1,
                prompt_tokens=5,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
            StreamToken(
                text=" world",
                token=2,
                prompt_tokens=5,
                generation_tokens=2,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
        ]

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None  # No thread — normal completion path

        # Make it a proper async iterator
        token_iter = iter(tokens)

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ):
                gen = await generate_completion(
                    mock_manager,
                    "qwen3",
                    "Hello",
                    stream=True,
                )
                chunks = []
                async for chunk in gen:
                    chunks.append(chunk)

        # last chunk is the done signal
        assert chunks[-1]["done"] is True
        assert any(c.get("text") == "Hello" for c in chunks if not c.get("done"))
        # End-to-end invariants — the precise rate→duration math lives in
        # TestDeriveTimingStats. Here we verify the streaming path actually
        # populates both fields and respects the clamp (wall-clock in unit
        # tests is microseconds, well below any rate-derived value).
        done_stats = chunks[-1]["stats"]
        assert done_stats.prompt_eval_count == 5
        assert done_stats.eval_count == 2
        assert done_stats.prompt_eval_duration > 0
        assert done_stats.eval_duration >= 0
        assert (
            done_stats.prompt_eval_duration + done_stats.eval_duration
            <= done_stats.total_duration
        )

    @pytest.mark.asyncio
    async def test_streaming_checkpoint_drive_time_counts_as_prefill(
        self, mock_manager
    ):
        """Streaming checkpoint path: the drive prefilled 3999 tokens in 30 s
        before mlx-lm saw the last token, so mlx-lm's stream reports
        prompt_tokens=1. The drive's time must still land in
        prompt_eval_duration; it used to vanish from both phases."""
        from applerum.engine.inference import (
            _CacheSetupResult,
            _PreflightResult,
            _PrefillTiming,
        )

        full = list(range(4000))
        cs = _CacheSetupResult(
            prompt=[full[-1]],
            full_prompt_tokens=full,
            cache_creation_tokens=len(full),
            cache_setup_done=True,
            deferred_prefill=lambda cancel_event: None,
            deferred_prefill_timing=_PrefillTiming(
                duration_ns=30_000_000_000, tokens=3999
            ),
        )
        tokens = [
            StreamToken(
                text=f"t{i}",
                token=i,
                prompt_tokens=1,
                generation_tokens=i,
                prompt_tps=10.0,
                generation_tps=25.0,
            )
            for i in range(1, 51)
        ]
        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None
        token_iter = iter(tokens)

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        async def fake_preflight(lm, prompt, *args, **kwargs):
            return _PreflightResult(prompt=prompt)

        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch("applerum.engine.inference.Timer", _FixedTimer),
            patch(
                "applerum.engine.inference._setup_prompt_cache",
                new_callable=AsyncMock,
                return_value=cs,
            ),
            patch(
                "applerum.engine.inference._kv_cache_preflight_check",
                side_effect=fake_preflight,
            ),
            patch(
                "applerum.engine.inference._store_prompt_cache_after_generation",
                new_callable=AsyncMock,
            ),
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
        ):
            done_stats = TimingStats()
            async for _chunk in _inf_mod._stream_completion(
                mock_manager._loaded["qwen3:latest"],
                "Hello",
                100,
                {},
                done_stats,
                use_prompt_cache=True,
                prompt_tokens=full,
            ):
                pass

        assert done_stats.prompt_eval_count == 4000
        assert done_stats.eval_count == 50
        assert done_stats.prompt_eval_duration == 30_100_000_000
        assert done_stats.eval_duration == 2_000_000_000

    @pytest.mark.asyncio
    async def test_streaming_ttft_span_is_measured(
        self, mock_manager, otel_memory_exporter
    ):
        """decode span's ttft_ns reflects real time-to-first-token, not the
        rate-reconstructed heuristic. A 30ms pre-first-token sleep must show up
        as ttft_ns >= 20ms even though prompt_tps is huge (heuristic ~5us)."""
        _tracing, exporter = otel_memory_exporter
        mock_mx = MagicMock()

        tok = StreamToken(
            text="Hi",
            token=1,
            prompt_tokens=5,
            generation_tokens=1,
            prompt_tps=1_000_000.0,  # heuristic prefill ~= 5us
            generation_tps=1_000_000.0,
        )
        state = {"first": True}

        async def anext_impl():
            if state["first"]:
                state["first"] = False
                await asyncio.sleep(0.03)  # 30ms of "prefill"
                return tok
            raise StopAsyncIteration

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None
        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ):
                gen = await generate_completion(
                    mock_manager, "qwen3", "Hello", stream=True
                )
                async for _ in gen:
                    pass

        decode_spans = [s for s in exporter.get_finished_spans() if s.name == "decode"]
        assert decode_spans, "decode span was not recorded"
        ttft_ns = dict(decode_spans[0].attributes)["ttft_ns"]
        assert ttft_ns >= 20_000_000, f"ttft_ns {ttft_ns} looks heuristic, not measured"

    @pytest.mark.asyncio
    async def test_streaming_cache_hit_attr_uses_reuse_offset_not_stream_count(
        self, mock_manager, otel_memory_exporter
    ):
        """Wiring guard (#503): on the checkpoint/deferred-prefill path mlx-lm
        reports token.prompt_tokens == 1, so the decode-span cache_hit must come
        from the cache-reuse offset (cache_read_tokens=0 here → cold miss), not
        that count. Before the fix this logged fresh 1/N and cache_hit=True on a
        cold cache."""
        # Drive _stream_completion directly with use_prompt_cache=True — the
        # entry points gate that flag differently, and this is the exact
        # function whose wiring changed.
        from applerum.engine.inference import _CacheSetupResult, _stream_completion
        from applerum.utils.timing import TimingStats

        _tracing, exporter = otel_memory_exporter
        mock_mx = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]

        # Deferred-prefill path: mlx-lm reports only the 1-token seeding forward.
        tok = StreamToken(
            text="Hi",
            token=1,
            prompt_tokens=1,
            generation_tokens=1,
            prompt_tps=1000.0,
            generation_tps=1000.0,
        )
        token_iter = iter([tok])

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None
        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        # Cold cache: 100-token prompt, 0 reused (cache_read_tokens=0).
        cs = _CacheSetupResult(
            prompt=[0] * 100,
            cache_read_tokens=0,
            cache_creation_tokens=100,
            full_prompt_tokens=[0] * 100,
            cache_setup_done=True,
        )

        setup_mock = AsyncMock(return_value=cs)
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference._setup_prompt_cache", setup_mock),
            patch(
                "applerum.engine.inference._store_prompt_cache_after_generation",
                AsyncMock(),
            ),
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
        ):
            gen = _stream_completion(
                lm, "Hi", 8, {}, TimingStats(), use_prompt_cache=True
            )
            async for _ in gen:
                pass

        # Guard against a vacuous pass: the crafted cold-cache cs must actually
        # have driven the code path (else cache_hit would be False trivially).
        setup_mock.assert_awaited()
        decode_spans = [s for s in exporter.get_finished_spans() if s.name == "decode"]
        assert decode_spans, "decode span was not recorded"
        attrs = dict(decode_spans[0].attributes)
        # Cold miss: 0 tokens reused despite mlx-lm reporting prompt_tokens=1.
        assert attrs["cache_hit"] is False

    @pytest.mark.asyncio
    async def test_streaming_prepends_thinking_expected_meta(self, mock_manager):
        """Streaming completion yields a thinking_expected meta chunk first."""
        mock_mx = MagicMock()
        mock_mx.core = mock_mx

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None
        empty_iter = iter([])

        async def anext_impl():
            try:
                return next(empty_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        lm = mock_manager._loaded["qwen3:latest"]
        lm.text_tokenizer.apply_chat_template.return_value = "templated"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ):
                gen = await generate_completion(
                    mock_manager,
                    "qwen3",
                    "Hello",
                    stream=True,
                    apply_chat_template=True,
                    enable_thinking=True,
                )
                chunks = [chunk async for chunk in gen]

        assert chunks[0] == {"thinking_expected": True}


class TestGenerateChat:
    @pytest.mark.asyncio
    async def test_non_streaming(self, mock_manager):
        mock_mx = MagicMock()

        mock_manager._loaded["qwen3:latest"].tokenizer.apply_chat_template = MagicMock(
            return_value="formatted prompt"
        )

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", False),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "Chat response"
                result = await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )

        assert result["text"] == "Chat response"
        assert result["done"] is True

    @pytest.mark.asyncio
    async def test_with_tools(self, mock_manager):
        mock_mx = MagicMock()

        mock_manager._loaded["qwen3:latest"].tokenizer.apply_chat_template = MagicMock(
            return_value="formatted prompt with tools"
        )

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", False),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "tool response"
                result = await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "search"}],
                    tools=[{"type": "function", "function": {"name": "search"}}],
                    stream=False,
                )

        assert result["text"] == "tool response"

    @pytest.mark.asyncio
    async def test_generate_chat_rejects_audio_on_non_audio_model(self, mock_manager):
        """generate_chat raises ValueError when audio is present but the model
        cannot accept audio input (not an audio-capable VLM)."""
        # mock_manager provides a text-only (is_vlm=False) model, so
        # _audio_capable() returns False and the capability check must fire.
        with patch("applerum.engine.inference.settings.prompt_cache", False):
            with pytest.raises(ValueError, match="cannot accept audio"):
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [
                        {
                            "role": "user",
                            "content": "transcribe this",
                            "audio": ["sample.wav"],
                        }
                    ],
                    stream=False,
                )

    @pytest.mark.asyncio
    async def test_generate_chat_rejects_tools_with_audio(
        self, mock_manager, monkeypatch
    ):
        """tools + audio is rejected for every VLM template branch — the guard
        lives in generate_chat, not only in _apply_chat_template_vlm (which the
        system-injection branch bypasses since it omits tools=)."""
        # Pretend the loaded model is audio-capable so the capability check
        # passes and the tools+audio guard is what fires.
        monkeypatch.setattr("applerum.engine.inference._audio_capable", lambda lm: True)
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        with patch("applerum.engine.inference.settings.prompt_cache", False):
            with pytest.raises(ValueError, match="tools . audio|audio . tools"):
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [
                        {
                            "role": "user",
                            "content": "what is said?",
                            "audio": ["sample.wav"],
                        }
                    ],
                    tools=tools,
                    stream=False,
                )


class TestGenerateChatEnableThinking:
    @pytest.mark.asyncio
    async def test_enable_thinking_passed_to_template(self, mock_manager):
        """generate_chat(enable_thinking=True) passes it to template application."""
        mock_mx = MagicMock()

        mock_manager._loaded["qwen3:latest"].tokenizer.apply_chat_template = MagicMock(
            return_value="formatted prompt"
        )

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", False),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "response"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                    enable_thinking=True,
                )

        call_kwargs = mock_manager._loaded[
            "qwen3:latest"
        ].tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is True

    @pytest.mark.asyncio
    async def test_enable_thinking_false_passed_to_template(self, mock_manager):
        """generate_chat(enable_thinking=False) passes it to template application."""
        mock_mx = MagicMock()

        mock_manager._loaded["qwen3:latest"].tokenizer.apply_chat_template = MagicMock(
            return_value="formatted prompt"
        )

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", False),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "response"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                    enable_thinking=False,
                )

        call_kwargs = mock_manager._loaded[
            "qwen3:latest"
        ].tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("default_value", [True, False])
    async def test_per_model_default_applied_when_request_omits_flag(
        self, mock_manager, default_value
    ):
        """LoadedModel.enable_thinking is consulted when the request omits the flag (issue #400)."""
        mock_mx = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.enable_thinking = default_value
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", False),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "response"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )

        call_kwargs = lm.tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is default_value

    @pytest.mark.asyncio
    async def test_request_flag_overrides_per_model_default(self, mock_manager):
        """Explicit request enable_thinking wins over the per-model default."""
        mock_mx = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.enable_thinking = False  # per-model default: off
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", False),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "response"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                    enable_thinking=True,  # request wins
                )

        call_kwargs = lm.tokenizer.apply_chat_template.call_args[1]
        assert call_kwargs["enable_thinking"] is True


class TestPerModelDefaultSystem:
    """Modelfile ``SYSTEM`` (#760) reaches the prompt as a default system
    message; a system turn / ``system`` from the request wins."""

    async def _chat(self, mock_manager, messages):
        lm = mock_manager._loaded["qwen3:latest"]
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch("applerum.engine.inference.settings.prompt_cache", False),
            patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread,
        ):
            mock_thread.return_value = "response"
            await generate_chat(mock_manager, "qwen3", messages, stream=False)
        return lm.tokenizer.apply_chat_template.call_args[0][0]

    @pytest.mark.asyncio
    async def test_chat_prepends_default_system(self, mock_manager):
        mock_manager._loaded["qwen3:latest"].default_system = "Be terse."
        msgs = await self._chat(mock_manager, [{"role": "user", "content": "hi"}])
        assert msgs[0] == {"role": "system", "content": "Be terse."}
        assert msgs[1]["role"] == "user"

    @pytest.mark.asyncio
    async def test_chat_request_system_wins(self, mock_manager):
        mock_manager._loaded["qwen3:latest"].default_system = "Be terse."
        msgs = await self._chat(
            mock_manager,
            [
                {"role": "system", "content": "Mine."},
                {"role": "user", "content": "hi"},
            ],
        )
        assert [m["content"] for m in msgs if m["role"] == "system"] == ["Mine."]

    @pytest.mark.asyncio
    async def test_completion_uses_default_system(self, mock_manager):
        lm = mock_manager._loaded["qwen3:latest"]
        lm.default_system = "Be terse."
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")
        with (
            patch("applerum.engine.inference.mx", MagicMock()),
            patch("applerum.engine.inference.settings.prompt_cache", False),
            patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread,
        ):
            mock_thread.return_value = "response"
            await generate_completion(
                mock_manager, "qwen3", "hi", stream=False, apply_chat_template=True
            )
        msgs = lm.tokenizer.apply_chat_template.call_args[0][0]
        assert msgs[0] == {"role": "system", "content": "Be terse."}


class TestGenerateChatPerModelPromptCache:
    """Per-model ``prompt_cache`` override (set in models.json) takes
    precedence over the global ``APPLERUM_PROMPT_CACHE`` setting.

    Surfaced for architectures where the checkpoint cache path mis-prefills
    (e.g. Qwen3-Coder-Next-4bit, where chunked prefill drifts the
    GatedDeltaNet recurrent state across MoE expert-routing thresholds).
    Per-model opt-out keeps caching enabled for healthy models on the same
    server while disabling it for the broken ones.

    The resolution is asserted via ``lm.prompt_cache_store.peek``: it is
    called only when ``use_prompt_cache`` resolves true. This keeps the
    test surface narrow and avoids depending on log message formatting.
    """

    @pytest.mark.asyncio
    async def test_per_model_false_overrides_global_true(self, mock_manager):
        """lm.prompt_cache=False suppresses caching even when settings.prompt_cache=True."""
        mock_mx = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.prompt_cache = False  # per-model opt-out
        lm.prompt_cache_store.peek = MagicMock(return_value=None)
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", True),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "response"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )

        lm.prompt_cache_store.peek.assert_not_called()

    @pytest.mark.asyncio
    async def test_per_model_true_overrides_global_false(self, mock_manager):
        """lm.prompt_cache=True engages caching even when settings.prompt_cache=False."""
        mock_mx = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.prompt_cache = True  # per-model opt-in
        # Replace the store wholesale so downstream cache machinery is inert.
        peek_mock = MagicMock(return_value=None)
        lm.prompt_cache_store = MagicMock()
        lm.prompt_cache_store.peek = peek_mock
        lm.prompt_cache_store.async_get = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_set = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_evict_all_to_disk = AsyncMock(return_value=None)
        lm.prompt_cache_store.find_by_prefix = MagicMock(return_value=None)
        lm.prompt_cache_store.fetch_nearest = MagicMock(return_value=None)
        lm.prompt_cache_store.remove = MagicMock(return_value=None)
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", False),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "response"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )

        peek_mock.assert_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("global_value", [True, False])
    async def test_per_model_none_defers_to_global(self, mock_manager, global_value):
        """lm.prompt_cache=None (default) honours settings.prompt_cache."""
        mock_mx = MagicMock()
        lm = mock_manager._loaded["qwen3:latest"]
        lm.prompt_cache = None  # explicit default
        peek_mock = MagicMock(return_value=None)
        lm.prompt_cache_store = MagicMock()
        lm.prompt_cache_store.peek = peek_mock
        lm.prompt_cache_store.async_get = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_set = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_evict_all_to_disk = AsyncMock(return_value=None)
        lm.prompt_cache_store.find_by_prefix = MagicMock(return_value=None)
        lm.prompt_cache_store.fetch_nearest = MagicMock(return_value=None)
        lm.prompt_cache_store.remove = MagicMock(return_value=None)
        lm.tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings.prompt_cache", global_value),
        ):
            with patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread:
                mock_thread.return_value = "response"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "hi"}],
                    stream=False,
                )

        if global_value:
            peek_mock.assert_called()
        else:
            peek_mock.assert_not_called()


class TestFullCompletionInner:
    @pytest.mark.asyncio
    async def test_result_with_text_attr(self, mock_manager):
        """Test when result has .text attribute (GenerationResult dataclass)."""
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]

        mock_result = MagicMock()
        mock_result.text = "result text"
        # Provide real numeric rates so the production code can derive
        # prompt_eval_duration / eval_duration without needing a type guard.
        mock_result.prompt_tokens = 5
        mock_result.generation_tokens = 10
        mock_result.prompt_tps = 100.0
        mock_result.generation_tps = 50.0

        stats = TimingStats()
        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mock_thread:
            mock_thread.return_value = mock_result
            result = await _full_completion_inner(
                lm,
                "prompt",
                100,
                {},
                stats,
                will_speculate=False,
            )

        assert result["text"] == "result text"
        # End-to-end invariants — exact rate→duration math is covered by
        # TestDeriveTimingStats. Wall-clock in this test is microseconds,
        # well below any rate-derived value, so both fields clamp.
        assert stats.prompt_eval_count == 5
        assert stats.eval_count == 10
        assert stats.prompt_eval_duration > 0
        assert stats.eval_duration >= 0
        assert stats.prompt_eval_duration + stats.eval_duration <= stats.total_duration

    @pytest.mark.asyncio
    async def test_checkpoint_drive_time_counts_as_prefill(self, mock_manager):
        """Non-streaming checkpoint path: the drive's measured time must reach
        prompt_eval_duration. mlx-lm's own rates cover only the last prompt
        token (1 at 10 tok/s) and the decode (50 at 25 tok/s)."""
        from applerum.engine.inference import _full_completion_inner, _PrefillTiming

        lm = mock_manager._loaded["qwen3:latest"]
        mock_result = MagicMock()
        mock_result.text = "ok"
        mock_result.prompt_tokens = 1
        mock_result.generation_tokens = 50
        mock_result.prompt_tps = 10.0
        mock_result.generation_tps = 25.0
        stats = TimingStats()
        with (
            patch("applerum.engine.inference.Timer", _FixedTimer),
            patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread,
        ):
            mock_thread.return_value = mock_result
            await _full_completion_inner(
                lm,
                [7],
                100,
                {},
                stats,
                will_speculate=False,
                deferred_prefill=lambda cancel_event: None,
                deferred_prefill_timing=_PrefillTiming(
                    duration_ns=30_000_000_000, tokens=3999
                ),
            )
        assert stats.prompt_eval_duration == 30_100_000_000
        assert stats.eval_duration == 2_000_000_000

    @pytest.mark.asyncio
    async def test_checkpoint_path_reports_the_full_prompt_count(self, mock_manager):
        """The non-streaming log line and metrics read stats.prompt_eval_count
        before _full_completion reports the full prompt. On the checkpoint path
        mlx-lm's prompt_tokens is 1, so a 30 s prefill logged as "1 prompt
        tokens (132.9 tok/s)". Like the streaming path, report the full prompt
        (warm start here: 200 tokens came from the cache) while the rate covers
        what was actually prefilled."""
        from applerum.engine.inference import _full_completion_inner, _PrefillTiming

        lm = mock_manager._loaded["qwen3:latest"]
        mock_result = MagicMock()
        mock_result.text = "ok"
        mock_result.prompt_tokens = 1
        mock_result.generation_tokens = 50
        mock_result.prompt_tps = 10.0
        mock_result.generation_tps = 25.0
        stats = TimingStats()
        observed: list[int] = []
        with (
            patch("applerum.engine.inference.Timer", _FixedTimer),
            patch(
                "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
            ) as mock_thread,
            patch(
                "applerum.engine.inference._metrics.observe_inference",
                side_effect=lambda _n, _s, st: observed.append(st.prompt_eval_count),
            ),
        ):
            mock_thread.return_value = mock_result
            await _full_completion_inner(
                lm,
                [7],
                100,
                {},
                stats,
                will_speculate=False,
                deferred_prefill=lambda cancel_event: None,
                deferred_prefill_timing=_PrefillTiming(
                    duration_ns=30_000_000_000, tokens=3799
                ),
                full_prompt_count=4000,
            )
        assert stats.prompt_eval_count == 4000
        assert observed == [4000]
        assert stats.prompt_eval_duration == 30_100_000_000

    @pytest.mark.asyncio
    async def test_stop_sequence_breaks_generation_early(self, mock_manager):
        """Non-streaming generation must stop pulling tokens as soon as a stop
        sequence matches, instead of decoding all the way to max_tokens and
        truncating post-hoc (issue #613)."""
        from types import SimpleNamespace
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]

        pulled: list[int] = []

        def fake_stream_generate(model, tokenizer, prompt, max_tokens, **kw):
            # "STOP" completes at index 2; indices >= 3 must never be produced
            # if generation halts at the match.
            texts = ["hel", "lo ", "STOP", " past-stop-A", " past-stop-B"]
            for i, t in enumerate(texts):
                pulled.append(i)
                yield SimpleNamespace(
                    text=t,
                    token=100 + i,
                    prompt_tokens=3,
                    generation_tokens=i + 1,
                    prompt_tps=100.0,
                    generation_tps=50.0,
                    finish_reason=None,
                )

        generated: list[int] = []
        stats = TimingStats()
        with (
            patch("mlx_lm.stream_generate", fake_stream_generate),
            patch("applerum.engine.inference.mx", MagicMock()),
        ):
            result = await _full_completion_inner(
                lm,
                "prompt",
                200,
                {},
                stats,
                generated_tokens_out=generated,
                stop_sequences=["STOP"],
                will_speculate=False,
            )

        # Generation halted at the STOP token — later tokens were never decoded.
        assert pulled == [0, 1, 2]
        # The stop-bearing token IDs are captured for the prompt cache; nothing
        # past the stop leaks in.
        assert generated == [100, 101, 102]
        # Full text (including the stop marker) is returned so the caller's
        # post-hoc truncate_at_stop can trim it and set finish_reason.
        assert result["text"] == "hello STOP"

    @pytest.mark.asyncio
    async def test_no_stop_sequence_consumes_full_stream(self, mock_manager):
        """Without a stop sequence, generation runs to natural completion —
        the early-break path must not alter the default behavior (issue #613)."""
        from types import SimpleNamespace
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]
        pulled: list[int] = []

        def fake_stream_generate(model, tokenizer, prompt, max_tokens, **kw):
            for i, t in enumerate(["a", "b", "c"]):
                pulled.append(i)
                yield SimpleNamespace(
                    text=t,
                    token=i,
                    prompt_tokens=3,
                    generation_tokens=i + 1,
                    prompt_tps=100.0,
                    generation_tps=50.0,
                    finish_reason=None,
                )

        stats = TimingStats()
        with (
            patch("mlx_lm.stream_generate", fake_stream_generate),
            patch("applerum.engine.inference.mx", MagicMock()),
        ):
            result = await _full_completion_inner(
                lm,
                "prompt",
                200,
                {},
                stats,
                stop_sequences=None,
                will_speculate=False,
            )

        assert pulled == [0, 1, 2]
        assert result["text"] == "abc"

    @pytest.mark.asyncio
    async def test_length_finish_reason_propagated(self, mock_manager):
        """finish_reason='length' on the last GenerationResponse must be forwarded
        as done_reason='length' so all non-streaming routers can report max_tokens."""
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]
        mock_result = MagicMock()
        mock_result.text = "truncated"
        mock_result.prompt_tokens = 5
        mock_result.generation_tokens = 200
        mock_result.prompt_tps = 100.0
        mock_result.generation_tps = 50.0
        mock_result.finish_reason = "length"
        stats = TimingStats()
        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mt:
            mt.return_value = (mock_result, "truncated")
            result = await _full_completion_inner(
                lm, "prompt", 200, {}, stats, will_speculate=False
            )
        assert result["done_reason"] == "length"

    @pytest.mark.asyncio
    async def test_stop_finish_reason_not_propagated(self, mock_manager):
        """finish_reason='stop' should NOT add done_reason — routers already default to stop."""
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]
        mock_result = MagicMock()
        mock_result.text = "complete"
        mock_result.prompt_tokens = 5
        mock_result.generation_tokens = 10
        mock_result.prompt_tps = 100.0
        mock_result.generation_tps = 50.0
        mock_result.finish_reason = "stop"
        stats = TimingStats()
        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mt:
            mt.return_value = (mock_result, "complete")
            result = await _full_completion_inner(
                lm, "prompt", 200, {}, stats, will_speculate=False
            )
        assert "done_reason" not in result

    @pytest.mark.asyncio
    async def test_none_finish_reason_not_propagated(self, mock_manager):
        """finish_reason=None (result object lacks the attribute) must not set done_reason."""
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]
        mock_result = MagicMock(spec=[])  # no attributes at all
        mock_result.text = "some text"
        stats = TimingStats()
        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mt:
            mt.return_value = (mock_result, "some text")
            result = await _full_completion_inner(
                lm, "prompt", 200, {}, stats, will_speculate=False
            )
        assert "done_reason" not in result

    @pytest.mark.asyncio
    async def test_result_as_string(self, mock_manager):
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]

        stats = TimingStats()
        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mock_thread:
            mock_thread.return_value = "plain string"
            result = await _full_completion_inner(
                lm,
                "prompt",
                100,
                {},
                stats,
                will_speculate=False,
            )

        assert result["text"] == "plain string"
        # Fallback path: result has no token counts and no rates. Both
        # durations stay 0 — eval_count == 0 explicitly forces eval_duration
        # to 0 to match Ollama's convention (avoids double-counting wall time).
        assert stats.prompt_eval_count == 0
        assert stats.prompt_eval_duration == 0
        assert stats.eval_count == 0
        assert stats.eval_duration == 0

    @pytest.mark.asyncio
    async def test_prefill_only_no_decode(self, mock_manager):
        """Result with prompt tokens but no decode (eval_count=0) should not
        double-count: prompt_eval_duration gets the wall-clock fallback,
        eval_duration is 0 (Ollama convention)."""
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]

        # Result reports a prompt but no generation, and no rates — exercises
        # the elif fallback for prompt_eval_duration and the eval_count == 0
        # branch for eval_duration.
        mock_result = MagicMock()
        mock_result.text = ""
        mock_result.prompt_tokens = 12
        mock_result.generation_tokens = 0
        mock_result.prompt_tps = 0
        mock_result.generation_tps = 0

        stats = TimingStats()
        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mock_thread:
            mock_thread.return_value = mock_result
            await _full_completion_inner(
                lm,
                "prompt",
                100,
                {},
                stats,
                will_speculate=False,
            )

        assert stats.prompt_eval_count == 12
        assert stats.eval_count == 0
        # Prefill consumed the whole timer, decode was skipped. The two
        # fields together must not exceed total wall time.
        assert stats.prompt_eval_duration > 0
        assert stats.eval_duration == 0

    @pytest.mark.asyncio
    async def test_result_other_type(self, mock_manager):
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]

        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mock_thread:
            mock_thread.return_value = 42  # unusual type
            result = await _full_completion_inner(
                lm,
                "prompt",
                100,
                {},
                TimingStats(),
                will_speculate=False,
            )

        assert result["text"] == "42"

    @pytest.mark.asyncio
    async def test_vlm_completion(self, mock_manager):
        from applerum.engine.inference import _full_completion_inner

        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True

        mock_mlx_vlm = MagicMock()
        with patch(
            "applerum.engine.inference.asyncio.to_thread", new_callable=AsyncMock
        ) as mock_thread:
            mock_thread.return_value = "vlm output"
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                result = await _full_completion_inner(
                    lm,
                    "prompt",
                    100,
                    {},
                    TimingStats(),
                    images=["img.jpg"],
                    will_speculate=False,
                )

        assert result["text"] == "vlm output"


class TestGenerateChatVlm:
    @pytest.mark.asyncio
    async def test_vlm_always_uses_vlm_template(self, mock_manager):
        """VLM models always use VLM template path, even with enable_thinking."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        lm.template_caps = TemplateCaps(
            supports_tools=True, supports_enable_thinking=True
        )

        mock_mx = MagicMock()
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference.apply_chat_template_text",
                ) as mock_text_tpl:
                    with patch(
                        "applerum.engine.inference.asyncio.to_thread",
                        new_callable=AsyncMock,
                    ) as mock_thread:
                        mock_thread.return_value = "response"
                        await generate_chat(
                            mock_manager,
                            "qwen3",
                            [{"role": "user", "content": "describe"}],
                            stream=False,
                            enable_thinking=False,
                        )

        # VLM should use VLM template, not text template
        mock_text_tpl.assert_not_called()
        mock_mlx_vlm.apply_chat_template.assert_called_once()

    @pytest.mark.asyncio
    async def test_vlm_no_tools_forwards_enable_thinking(self, mock_manager):
        """No-tools VLM chat path must honor enable_thinking (think=false) on a
        thinking-capable VLM — not silently drop it."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        lm.template_caps = TemplateCaps(
            supports_tools=True, supports_enable_thinking=True
        )

        mock_mx = MagicMock()
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="response",
                ):
                    await generate_chat(
                        mock_manager,
                        "qwen3",
                        [{"role": "user", "content": "describe"}],
                        stream=False,
                        enable_thinking=False,
                    )

        # No tools -> the bare no-tools branch must still forward enable_thinking.
        assert (
            mock_mlx_vlm.apply_chat_template.call_args.kwargs["enable_thinking"]
            is False
        )

    @pytest.mark.asyncio
    async def test_vlm_tool_injection_forwards_enable_thinking(self, mock_manager):
        """Tool-injection VLM fallback (template lacks native tool support) must
        also forward enable_thinking."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        # supports_tools=False forces the system-injection fallback branch.
        lm.template_caps = TemplateCaps(
            supports_tools=False, supports_enable_thinking=True
        )

        mock_mx = MagicMock()
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value="response",
                ):
                    await generate_chat(
                        mock_manager,
                        "qwen3",
                        [{"role": "user", "content": "describe"}],
                        tools=tools,
                        stream=False,
                        enable_thinking=False,
                    )

        assert (
            mock_mlx_vlm.apply_chat_template.call_args.kwargs["enable_thinking"]
            is False
        )

    @pytest.mark.asyncio
    async def test_vlm_enable_thinking_warns_when_unsupported(
        self, mock_manager, caplog
    ):
        """VLM path logs warning when enable_thinking is set but template doesn't support it."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        lm.template_caps = TemplateCaps(
            supports_tools=False, supports_enable_thinking=False
        )

        mock_mx = MagicMock()

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                ) as mock_thread:
                    mock_thread.return_value = "vlm response"
                    with caplog.at_level(
                        logging.DEBUG, logger="applerum.engine.inference"
                    ):
                        await generate_chat(
                            mock_manager,
                            "qwen3",
                            [{"role": "user", "content": "describe"}],
                            stream=False,
                            enable_thinking=True,
                        )

        assert any("ignored for VLM" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_vlm_without_tools(self, mock_manager):
        """Test chat with VLM model (no tools)."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True

        mock_mx = MagicMock()

        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt"

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                ) as mock_thread:
                    mock_thread.return_value = "vlm response"
                    result = await generate_chat(
                        mock_manager,
                        "qwen3",
                        [
                            {
                                "role": "user",
                                "content": "describe",
                                "images": ["img.jpg"],
                            }
                        ],
                        stream=False,
                    )

        assert result["text"] == "vlm response"

    @pytest.mark.asyncio
    async def test_vlm_with_tools_native_support(self, mock_manager):
        """VLM+tools uses tokenizer directly for native tool template (bypasses mlx_vlm)."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        lm.template_caps = TemplateCaps(
            supports_tools=True, supports_enable_thinking=True
        )

        mock_mx = MagicMock()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {},
                },
            }
        ]

        # Mock the tokenizer's apply_chat_template (called directly, not via mlx_vlm)
        lm.tokenizer.tokenizer = MagicMock()
        lm.tokenizer.tokenizer.apply_chat_template = MagicMock(
            return_value="direct tokenizer prompt with tools"
        )

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.asyncio.to_thread",
                new_callable=AsyncMock,
            ) as mock_thread:
                mock_thread.return_value = "tool response"
                result = await generate_chat(
                    mock_manager,
                    "qwen3",
                    [{"role": "user", "content": "search"}],
                    tools=tools,
                    stream=False,
                )

        # Should call tokenizer.apply_chat_template directly with tools
        tpl_call = lm.tokenizer.tokenizer.apply_chat_template
        tpl_call.assert_called_once()
        call_kwargs = tpl_call.call_args.kwargs
        assert call_kwargs["tools"] == tools
        assert call_kwargs["tokenize"] is False
        assert call_kwargs["add_generation_prompt"] is True
        assert result["text"] == "tool response"

    @pytest.mark.asyncio
    async def test_vlm_with_tools_no_native_support_injects(self, mock_manager):
        """VLM+tools injects into system message when caps.supports_tools is False."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        lm.template_caps = TemplateCaps(
            supports_tools=False, supports_enable_thinking=False
        )

        mock_mx = MagicMock()
        mock_mlx_vlm = MagicMock()
        mock_mlx_vlm.apply_chat_template.return_value = "vlm prompt with injected tools"

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {},
                },
            }
        ]

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch.dict("sys.modules", {"mlx_vlm": mock_mlx_vlm}):
                with patch(
                    "applerum.engine.inference.asyncio.to_thread",
                    new_callable=AsyncMock,
                ) as mock_thread:
                    mock_thread.return_value = "tool response"
                    result = await generate_chat(
                        mock_manager,
                        "qwen3",
                        [{"role": "user", "content": "search"}],
                        tools=tools,
                        stream=False,
                    )

        # Should have called mlx_vlm.apply_chat_template with injected tools in system msg
        vlm_call_args = mock_mlx_vlm.apply_chat_template.call_args
        messages_passed = vlm_call_args[0][2]  # 3rd positional arg = messages
        assert messages_passed[0]["role"] == "system"
        assert "search" in messages_passed[0]["content"]
        assert result["text"] == "tool response"

    @pytest.mark.asyncio
    async def test_vlm_tool_messages_converted_to_tool_responses(self, mock_manager):
        """VLM with uses_tool_responses converts role=tool to tool_responses format."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        lm.template_caps = TemplateCaps(
            supports_tools=True,
            supports_enable_thinking=True,
            uses_tool_responses=True,
        )

        mock_mx = MagicMock()
        tools = [
            {
                "type": "function",
                "function": {"name": "Bash", "description": "Run", "parameters": {}},
            }
        ]

        lm.tokenizer.tokenizer = MagicMock()
        lm.tokenizer.tokenizer.apply_chat_template = MagicMock(return_value="prompt")

        messages = [
            {"role": "user", "content": "list files"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": {"cmd": "ls"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tc1", "content": "file1\nfile2"},
            {"role": "user", "content": "thanks"},
        ]

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.asyncio.to_thread",
                new_callable=AsyncMock,
            ) as mock_thread:
                mock_thread.return_value = "done"
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    messages,
                    tools=tools,
                    stream=False,
                )

        # Verify the messages passed to apply_chat_template have no role=tool
        tpl_call = lm.tokenizer.tokenizer.apply_chat_template
        tpl_call.assert_called_once()
        passed_messages = tpl_call.call_args[0][0]
        assert not any(m.get("role") == "tool" for m in passed_messages)
        # tool_responses should be merged into the assistant message
        tool_resp_msgs = [m for m in passed_messages if "tool_responses" in m]
        assert len(tool_resp_msgs) == 1
        assert tool_resp_msgs[0]["role"] == "assistant"
        assert tool_resp_msgs[0]["tool_responses"][0]["name"] == "Bash"
        assert tool_resp_msgs[0]["tool_responses"][0]["response"] == "file1\nfile2"


class TestGenerateEmbeddings:
    def _setup_tokenizer(self, mock_manager):
        """Set tokenizer.encode to return real ints so mx.array works."""
        tok = mock_manager._loaded["qwen3:latest"].tokenizer
        # Remove .tokenizer sub-attr to avoid double-unwrap
        if hasattr(tok, "tokenizer"):
            del tok.tokenizer
        tok.encode = MagicMock(return_value=[1, 2, 3])
        return tok

    @pytest.mark.asyncio
    async def test_with_embed_layer_3d(self, mock_manager):
        import mlx.core as mx

        self._setup_tokenizer(mock_manager)

        model = mock_manager._loaded["qwen3:latest"].model
        model.model = MagicMock()
        model.model.embed_tokens = MagicMock(return_value=mx.zeros((1, 3, 4)))

        result, _ = await generate_embeddings(mock_manager, "qwen3", ["hello"])
        assert len(result) == 1
        assert len(result[0]) == 4

    @pytest.mark.asyncio
    async def test_without_embed_layer_2d(self, mock_manager):
        import mlx.core as mx

        self._setup_tokenizer(mock_manager)

        model = mock_manager._loaded["qwen3:latest"].model
        model.model = MagicMock(spec=[])  # no embed_tokens attribute
        model.return_value = mx.zeros((3, 4))

        result, _ = await generate_embeddings(mock_manager, "qwen3", ["hello"])
        assert len(result) == 1
        assert len(result[0]) == 4

    @pytest.mark.asyncio
    async def test_1d_embedding(self, mock_manager):
        import mlx.core as mx

        self._setup_tokenizer(mock_manager)

        model = mock_manager._loaded["qwen3:latest"].model
        model.model = MagicMock()
        model.model.embed_tokens = MagicMock(return_value=mx.zeros((4,)))

        result, _ = await generate_embeddings(mock_manager, "qwen3", ["hello"])
        assert len(result) == 1
        assert len(result[0]) == 4

    @pytest.mark.asyncio
    async def test_multiple_texts(self, mock_manager):
        import mlx.core as mx

        self._setup_tokenizer(mock_manager)

        model = mock_manager._loaded["qwen3:latest"].model
        model.model = MagicMock()
        model.model.embed_tokens = MagicMock(return_value=mx.zeros((1, 3, 4)))

        result, _ = await generate_embeddings(mock_manager, "qwen3", ["hello", "world"])
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_returns_correct_token_count(self, mock_manager):
        import mlx.core as mx

        # _setup_tokenizer stubs encode() to return a fixed 3-token list.
        self._setup_tokenizer(mock_manager)

        model = mock_manager._loaded["qwen3:latest"].model
        model.model = MagicMock()
        model.model.embed_tokens = MagicMock(return_value=mx.zeros((1, 3, 4)))

        _result, total_tokens = await generate_embeddings(
            mock_manager, "qwen3", ["hello", "world"]
        )
        # Two texts, each encoding to 3 tokens -> 6 total (accumulated sum).
        assert total_tokens == 6

    @pytest.mark.asyncio
    async def test_sync_mode_none_still_syncs_metal(self, mock_manager):
        """With lm.sync_mode='none', the lock-boundary sync is skipped, but
        the inline load-bearing mx.synchronize() at the tail of
        generate_embeddings must still run — it's the only Metal barrier
        before the inference lock is released. Guards against a future
        refactor that wraps that call in a `sync_mode != "none"` check.
        """
        import mlx.core as mx

        self._setup_tokenizer(mock_manager)

        lm = mock_manager._loaded["qwen3:latest"]
        lm.sync_mode = "none"
        model = lm.model
        model.model = MagicMock()
        model.model.embed_tokens = MagicMock(return_value=mx.zeros((1, 3, 4)))

        with patch.object(_inf_mod.mx, "synchronize") as mock_sync:
            result, _ = await generate_embeddings(mock_manager, "qwen3", ["hello"])
        assert len(result) == 1
        # Under sync_mode="none" the lock-boundary _lock_boundary_sync() calls
        # are no-ops (they return before calling mx.synchronize), so any
        # synchronize() we observe here must come from the inline
        # load-bearing fallback at the tail of generate_embeddings. Use
        # >= 1 rather than == N — the meaningful invariant is "at least one
        # Metal barrier fired", not an exact count that future defensive
        # syncs added elsewhere in the call chain would silently break.
        assert mock_sync.call_count >= 1


class TestStreamCancellationHoldsLock:
    @pytest.mark.asyncio
    async def test_lock_held_during_drain(self, mock_manager):
        """Lock should stay held until drain_and_join completes."""
        mock_mx = MagicMock()

        tokens = [
            StreamToken(
                text="a",
                token=1,
                prompt_tokens=5,
                generation_tokens=1,
                prompt_tps=100.0,
                generation_tps=50.0,
            ),
        ]

        lock_held_during_drain = None

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream._thread = None  # No thread — normal completion path
        token_iter = iter(tokens)

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        async def spy_drain():
            nonlocal lock_held_during_drain
            lock_held_during_drain = _inference_lock.locked()

        mock_stream.drain_and_join = spy_drain

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ):
                gen = await generate_completion(
                    mock_manager,
                    "qwen3",
                    "Hello",
                    stream=True,
                )
                chunks = []
                async for chunk in gen:
                    chunks.append(chunk)

        assert lock_held_during_drain is True


class TestGenerateEmbeddingsAcquiresLock:
    @pytest.mark.asyncio
    async def test_embeddings_blocks_when_lock_held(self, mock_manager):
        """generate_embeddings should wait for the inference lock."""
        import mlx.core as mx

        tok = mock_manager._loaded["qwen3:latest"].tokenizer
        if hasattr(tok, "tokenizer"):
            del tok.tokenizer
        tok.encode = MagicMock(return_value=[1, 2, 3])

        model = mock_manager._loaded["qwen3:latest"].model
        model.model = MagicMock()
        model.model.embed_tokens = MagicMock(return_value=mx.zeros((1, 3, 4)))

        order = []

        async with _inference_lock:
            # Start embeddings in background — it should block
            task = asyncio.create_task(
                generate_embeddings(mock_manager, "qwen3", ["hello"])
            )
            await asyncio.sleep(0.05)
            assert not task.done(), "embeddings should be blocked by lock"
            order.append("lock_released")

        # Now it should complete
        result, _ = await task
        order.append("embeddings_done")
        assert order == ["lock_released", "embeddings_done"]
        assert len(result) == 1


class TestSafeSync:
    def test_safe_sync_syncs_default_stream_only(self):
        """_safe_sync() should sync only the calling thread's default stream.

        Under mlx >= 0.31.2 streams are thread-local, so worker GPU work is
        fenced by the worker's own end-of-run sync plus the thread join —
        not by anything the loop thread does here.
        """
        with patch("applerum.engine.inference._sync_default_stream") as sds:
            _safe_sync()
        sds.assert_called_once()

    def test_suppresses_exception(self):
        """_safe_sync() should suppress exceptions from mx.synchronize()."""
        with patch("applerum.engine.inference.mx") as mock_mx:
            mock_mx.synchronize.side_effect = RuntimeError("Metal error")
            _safe_sync()  # should not raise


class TestLockBoundarySync:
    def test_full_syncs_default_stream(self):
        """'full' mode syncs the calling thread's default stream."""
        with patch("applerum.engine.inference._sync_default_stream") as sds:
            _lock_boundary_sync("full")
        sds.assert_called_once()

    def test_minimal_syncs_default_stream(self):
        """'minimal' mode syncs the calling thread's default stream — same
        behavior as 'full' since mlx >= 0.31.2 made generation streams
        thread-local (worker-side sync + thread join fence worker GPU work)."""
        with patch("applerum.engine.inference._sync_default_stream") as sds:
            _lock_boundary_sync("minimal")
        sds.assert_called_once()

    def test_none_skips_sync(self):
        """'none' mode: skip sync entirely at lock boundaries."""
        with patch("applerum.engine.inference._sync_default_stream") as sds:
            _lock_boundary_sync("none")
        sds.assert_not_called()

    def test_null_mode_falls_back_to_global_setting(self):
        """mode=None (Python None sentinel, not the "none" SyncMode string)
        should resolve to settings.sync_mode. The two are opposite: None
        inherits the global, "none" skips all sync."""
        with (
            patch("applerum.engine.inference._sync_default_stream") as sds,
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.sync_mode = "none"
            _lock_boundary_sync(None)
            sds.assert_not_called()

            mock_settings.sync_mode = "minimal"
            _lock_boundary_sync(None)
            sds.assert_called_once()

    def test_suppresses_exceptions(self):
        """Exceptions from mx.synchronize must not propagate."""
        with patch("applerum.engine.inference.mx") as mock_mx:
            mock_mx.synchronize.side_effect = RuntimeError("Metal error")
            _lock_boundary_sync("full")  # exercises default-stream sync
            _lock_boundary_sync("minimal")  # exercises default-stream sync
            # 1 default sync per call, for both "full" and "minimal".
            assert mock_mx.synchronize.call_count == 2

    def test_unknown_mode_raises(self):
        """Unknown modes must raise ValueError instead of silently falling
        through to a default — prevents silent drift if a new mode is added
        to SyncMode without updating this helper."""
        with patch("applerum.engine.inference.mx"):
            with pytest.raises(ValueError, match="Unknown sync_mode"):
                _lock_boundary_sync("sometimes")  # type: ignore[arg-type]


class TestInferenceLocked:
    @pytest.mark.asyncio
    async def test_acquires_and_releases_lock(self):
        """_inference_locked() should acquire lock on entry and release on exit."""
        with patch("applerum.engine.inference.mx"):
            assert not _inference_lock.locked()
            async with _inference_locked():
                assert _inference_lock.locked()
            assert not _inference_lock.locked()

    @pytest.mark.asyncio
    async def test_releases_lock_on_exception(self):
        """_inference_locked() should release lock even if body raises."""
        with patch("applerum.engine.inference.mx"):
            with pytest.raises(ValueError):
                async with _inference_locked():
                    raise ValueError("test error")
            assert not _inference_lock.locked()

    @pytest.mark.asyncio
    async def test_syncs_on_entry_and_exit(self):
        """_inference_locked() should call mx.synchronize on entry and exit."""
        with patch("applerum.engine.inference.mx") as mock_mx:
            async with _inference_locked():
                pass
            # Called at least twice: entry sync + exit sync
            assert mock_mx.synchronize.call_count >= 2

    @pytest.mark.asyncio
    async def test_sync_mode_none_skips_lock_boundary_sync(self):
        """sync_mode='none' should skip both entry and exit lock-boundary syncs."""
        with patch("applerum.engine.inference.mx") as mock_mx:
            async with _inference_locked(sync_mode="none"):
                pass
            assert mock_mx.synchronize.call_count == 0

    @pytest.mark.asyncio
    async def test_sync_mode_minimal_syncs_default_only(self):
        """sync_mode='minimal' should sync default stream only on entry+exit."""
        with patch("applerum.engine.inference.mx") as mock_mx:
            async with _inference_locked(sync_mode="minimal"):
                pass
            # 1 default sync on entry + 1 default sync on exit
            assert mock_mx.synchronize.call_count == 2
            for call in mock_mx.synchronize.call_args_list:
                assert call.args == ()

    @pytest.mark.asyncio
    async def test_lock_released_if_entry_sync_raises(self):
        """If entry _lock_boundary_sync raises, the inference lock must be released."""
        assert not _inference_lock.locked()
        with patch(
            "applerum.engine.inference._lock_boundary_sync",
            side_effect=ValueError("boom"),
        ):
            with pytest.raises(ValueError, match="boom"):
                async with _inference_locked():
                    pass
        assert not _inference_lock.locked()

    @pytest.mark.asyncio
    async def test_exit_sync_raise_is_suppressed_and_safe_sync_runs(self):
        """If exit _lock_boundary_sync raises (unknown mode), the error must
        be caught, _safe_sync() must run as a fail-safe fallback, and the
        lock must be released. No exception should propagate from an
        otherwise-successful body."""
        assert not _inference_lock.locked()
        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 2:  # only raise on exit sync
                raise ValueError("exit boom")

        with (
            patch(
                "applerum.engine.inference._lock_boundary_sync", side_effect=side_effect
            ),
            patch("applerum.engine.inference._safe_sync") as mock_safe_sync,
        ):
            # No exception should escape — the exit-sync raise is caught.
            async with _inference_locked():
                pass
        assert not _inference_lock.locked()
        mock_safe_sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_exit_sync_raise_does_not_mask_body_exception(self):
        """If both the body and exit _lock_boundary_sync raise, the body's
        exception must propagate (not the sync ValueError). Python's
        default finally-semantics would replace the body exception with
        the sync one — this test guards against that regression."""
        assert not _inference_lock.locked()
        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise ValueError("exit boom")

        class BodyError(RuntimeError):
            pass

        with (
            patch(
                "applerum.engine.inference._lock_boundary_sync", side_effect=side_effect
            ),
            patch("applerum.engine.inference._safe_sync"),
        ):
            with pytest.raises(BodyError, match="body failed"):
                async with _inference_locked():
                    raise BodyError("body failed")
        assert not _inference_lock.locked()


class TestInferenceLockedWaitsDeferredCleanup:
    @pytest.mark.asyncio
    async def test_waits_for_deferred_cleanup_pre_lock(self):
        """_inference_locked() should wait for deferred cleanup instead of raising."""
        completed = False

        async def cleanup():
            nonlocal completed
            await asyncio.sleep(0.05)
            completed = True

        _inf_mod._deferred_cleanup_tasks[asyncio.get_running_loop()] = (
            asyncio.create_task(cleanup())
        )
        with patch("applerum.engine.inference.mx"):
            async with _inference_locked():
                pass
        assert completed
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)

    @pytest.mark.asyncio
    async def test_waits_for_deferred_cleanup_post_lock(self):
        """_inference_locked() should wait for deferred cleanup created during lock acquisition (TOCTOU)."""
        cleanup_done = asyncio.Event()

        async def cleanup():
            await asyncio.sleep(0.05)
            cleanup_done.set()

        # Wrap _acquire_inference_lock to inject a deferred task after lock
        # is acquired but before the post-lock _await_deferred_cleanup runs.
        original_acquire = _inf_mod._acquire_inference_lock

        async def acquire_then_inject(timeout_override=None):
            await original_acquire(timeout_override)
            _inf_mod._deferred_cleanup_tasks[asyncio.get_running_loop()] = (
                asyncio.create_task(cleanup())
            )

        with patch("applerum.engine.inference.mx"):
            _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
            with patch(
                "applerum.engine.inference._acquire_inference_lock",
                side_effect=acquire_then_inject,
            ):
                async with _inference_locked():
                    pass
            assert cleanup_done.is_set()
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)


class TestAcquireInferenceLockTimeoutOverride:
    @pytest.mark.asyncio
    async def test_timeout_override_used_instead_of_global(self):
        """timeout_override should take precedence over settings.inference_queue_timeout."""
        fresh_lock = asyncio.Lock()
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
        with patch("applerum.engine.inference._inference_lock", fresh_lock):
            # Hold the lock so acquire will block
            await fresh_lock.acquire()
            # Use a very short timeout override
            with pytest.raises(ServerBusyError, match="timeout after 0.05s"):
                await _acquire_inference_lock(timeout_override=0.05)
            fresh_lock.release()

    @pytest.mark.asyncio
    async def test_timeout_override_none_falls_through_to_global(self):
        """When timeout_override is None, global setting is used."""
        fresh_lock = asyncio.Lock()
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
        with (
            patch("applerum.engine.inference._inference_lock", fresh_lock),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.inference_queue_timeout = 0.05
            await fresh_lock.acquire()
            with pytest.raises(ServerBusyError, match="timeout after 0.05s"):
                await _acquire_inference_lock(timeout_override=None)
            fresh_lock.release()

    @pytest.mark.asyncio
    async def test_inference_locked_passes_timeout_override(self):
        """_inference_locked() should pass timeout_override to _acquire_inference_lock."""
        fresh_lock = asyncio.Lock()
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
        with (
            patch("applerum.engine.inference._inference_lock", fresh_lock),
            patch("applerum.engine.inference.mx"),
        ):
            await fresh_lock.acquire()
            with pytest.raises(ServerBusyError):
                async with _inference_locked(timeout_override=0.05):
                    pass
            fresh_lock.release()


class TestQueueDepth:
    @pytest.mark.asyncio
    async def test_queue_depth_incremented_during_lock_wait(self):
        """Queue depth should be logged when requests wait for the lock."""
        # Use a fresh lock to avoid event loop binding issues
        fresh_lock = asyncio.Lock()
        _inf_mod._queue_depth = 0
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference._inference_lock", fresh_lock),
        ):
            # Hold the lock
            await fresh_lock.acquire()

            async def second_request():
                async with _inference_locked():
                    pass

            task = asyncio.create_task(second_request())
            await asyncio.sleep(0.05)
            # Release lock so second request can proceed
            fresh_lock.release()
            await task

        assert _inf_mod._queue_depth == 0  # should be back to 0


class TestInferenceQueueTimeout:
    @pytest.mark.asyncio
    async def test_lock_acquisition_times_out(self):
        """_inference_locked() should raise ServerBusyError when queue timeout expires."""
        from applerum.engine.inference import ServerBusyError

        fresh_lock = asyncio.Lock()
        _inf_mod._queue_depth = 0
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference._inference_lock", fresh_lock),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.inference_queue_timeout = 0.05
            # Hold the lock
            await fresh_lock.acquire()
            with pytest.raises(ServerBusyError, match="queue timeout"):
                async with _inference_locked():
                    pass
            fresh_lock.release()


class TestStreamCompletionQueueTimeout:
    @pytest.mark.asyncio
    async def test_streaming_lock_acquisition_times_out(self, mock_manager):
        """_stream_completion() should raise ServerBusyError when queue timeout expires."""
        from applerum.engine.inference import ServerBusyError, _stream_completion

        fresh_lock = asyncio.Lock()
        _inf_mod._queue_depth = 0
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference._inference_lock", fresh_lock),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.inference_queue_timeout = 0.05
            await fresh_lock.acquire()
            lm = mock_manager._loaded["qwen3:latest"]
            with pytest.raises(ServerBusyError, match="queue timeout"):
                gen = _stream_completion(lm, "prompt", 100, {}, TimingStats())
                async for _ in gen:
                    pass
            fresh_lock.release()


class TestStreamCompletionFallbackJoinLogging:
    @pytest.mark.asyncio
    async def test_fallback_join_defers_cleanup_when_thread_alive(
        self, mock_manager, caplog
    ):
        """When shield is interrupted and fallback join times out, should defer cleanup."""
        mock_mx = MagicMock()

        # Create a mock stream that simulates a stuck thread
        mock_stream = MagicMock(spec=CancellableStream)
        mock_thread = MagicMock()
        # Thread is alive during cleanup, then exits when deferred task polls
        alive_calls = [True, True, True, False]
        mock_thread.is_alive.side_effect = lambda: (
            alive_calls.pop(0) if alive_calls else False
        )
        mock_thread.join = MagicMock()  # join returns but thread still "alive"
        mock_stream._thread = mock_thread

        token_iter = iter(
            [
                StreamToken(
                    text="a",
                    token=1,
                    prompt_tokens=5,
                    generation_tokens=1,
                    prompt_tps=100.0,
                    generation_tps=50.0,
                ),
            ]
        )

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        # Make drain_and_join raise CancelledError to trigger fallback path
        async def drain_raises():
            raise asyncio.CancelledError()

        mock_stream.drain_and_join = drain_raises

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=mock_stream,
            ):
                with caplog.at_level(
                    logging.WARNING, logger="applerum.engine.inference"
                ):
                    gen = await generate_completion(
                        mock_manager,
                        "qwen3",
                        "Hello",
                        stream=True,
                    )
                    chunks = []
                    async for chunk in gen:
                        chunks.append(chunk)

        assert any(
            "deferring Metal sync" in record.message for record in caplog.records
        )
        # Wait for deferred cleanup task to complete and release the lock
        task = _inf_mod._deferred_cleanup_tasks.get(asyncio.get_running_loop())
        assert task is not None, "expected a running cleanup task"
        await task
        assert not _inference_lock.locked(), (
            "_inference_lock must be released by deferred cleanup task"
        )


class TestDeferredInferenceCleanup:
    @pytest.mark.asyncio
    async def test_safe_sync_called_after_thread_exits(self):
        """_safe_sync should be called once the thread exits."""
        mock_stream = MagicMock()
        mock_thread = MagicMock()
        # Thread alive on first check (while loop), dead on re-check and finally guard
        mock_thread.is_alive.side_effect = [True, False, False]
        mock_thread.join = MagicMock()
        mock_stream._thread = mock_thread

        # Manually acquire the lock to simulate _stream_completion holding it
        await _inference_lock.acquire()

        with patch("applerum.engine.inference._safe_sync") as mock_safe_sync:
            await _schedule_deferred_inference_cleanup(mock_stream)
            task = _inf_mod._deferred_cleanup_tasks.get(asyncio.get_running_loop())
            assert task is not None, "expected a running cleanup task"
            await task

        # _safe_sync should have been called (after thread exited)
        mock_safe_sync.assert_called_once()
        assert not _inference_lock.locked()

    @pytest.mark.asyncio
    async def test_lock_released_after_thread_exits(self):
        """The deferred task must release the lock once the thread exits."""
        mock_stream = MagicMock()
        mock_thread = MagicMock()
        # Thread alive on first check, dead on re-check and finally guard
        mock_thread.is_alive.side_effect = [True, False, False]
        mock_thread.join = MagicMock()
        mock_stream._thread = mock_thread

        await _inference_lock.acquire()
        assert _inference_lock.locked()

        with patch("applerum.engine.inference._safe_sync"):
            await _schedule_deferred_inference_cleanup(mock_stream)
            # Task is running — lock should still be held initially
            assert _inference_lock.locked()
            # Wait for deferred task to complete
            task = _inf_mod._deferred_cleanup_tasks.get(asyncio.get_running_loop())
            assert task is not None, "expected a running cleanup task"
            await task

        assert not _inference_lock.locked()


class TestAwaitDeferredCleanup:
    @pytest.mark.asyncio
    async def test_returns_immediately_when_no_task(self):
        """Should return immediately when no deferred cleanup task exists."""
        from applerum.engine.inference import _await_deferred_cleanup

        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)
        await _await_deferred_cleanup()  # should not raise

    @pytest.mark.asyncio
    async def test_returns_immediately_when_task_done(self):
        """Should return immediately when deferred cleanup task is already done."""
        from applerum.engine.inference import _await_deferred_cleanup

        done_task = asyncio.create_task(asyncio.sleep(0))
        await done_task  # let it finish
        _inf_mod._deferred_cleanup_tasks[asyncio.get_running_loop()] = done_task
        await _await_deferred_cleanup()  # should not raise
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)

    @pytest.mark.asyncio
    async def test_waits_for_running_task(self):
        """Should wait for a running deferred cleanup task to complete."""
        from applerum.engine.inference import _await_deferred_cleanup

        completed = False

        async def slow_cleanup():
            nonlocal completed
            await asyncio.sleep(0.05)
            completed = True

        _inf_mod._deferred_cleanup_tasks[asyncio.get_running_loop()] = (
            asyncio.create_task(slow_cleanup())
        )
        await _await_deferred_cleanup()
        assert completed
        _inf_mod._deferred_cleanup_tasks.pop(asyncio.get_running_loop(), None)

    @pytest.mark.asyncio
    async def test_raises_on_timeout(self):
        """Should raise ServerBusyError if cleanup doesn't complete within timeout."""
        import contextlib

        from applerum.engine.inference import (
            ServerBusyError,
            _await_deferred_cleanup,
        )

        async def stuck_cleanup():
            await asyncio.sleep(999)

        loop = asyncio.get_running_loop()
        stuck_task = asyncio.create_task(stuck_cleanup())
        _inf_mod._deferred_cleanup_tasks[loop] = stuck_task
        try:
            with patch("applerum.engine.inference._DEFERRED_WAIT_TIMEOUT", 0.05):
                with pytest.raises(ServerBusyError, match="did not complete"):
                    await _await_deferred_cleanup()
        finally:
            stuck_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stuck_task
            _inf_mod._deferred_cleanup_tasks.pop(loop, None)

    @pytest.mark.asyncio
    async def test_does_not_cancel_cleanup_task(self):
        """asyncio.shield should prevent wait_for from cancelling the cleanup task."""
        import contextlib

        from applerum.engine.inference import _await_deferred_cleanup

        task_was_cancelled = False

        async def slow_cleanup():
            nonlocal task_was_cancelled
            try:
                await asyncio.sleep(999)
            except asyncio.CancelledError:
                task_was_cancelled = True
                raise

        loop = asyncio.get_running_loop()
        slow_task = asyncio.create_task(slow_cleanup())
        _inf_mod._deferred_cleanup_tasks[loop] = slow_task
        try:
            with patch("applerum.engine.inference._DEFERRED_WAIT_TIMEOUT", 0.05):
                with pytest.raises(Exception):
                    await _await_deferred_cleanup()
            # The task should NOT have been cancelled by shield
            assert not task_was_cancelled
        finally:
            slow_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await slow_task
            _inf_mod._deferred_cleanup_tasks.pop(loop, None)


class TestEstimateKvCacheBytes:
    """Tests for estimate_kv_cache_bytes()."""

    def _make_model_args(
        self,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=4096,
        head_dim=None,
    ):
        args = MagicMock(spec=[])
        args.num_hidden_layers = num_hidden_layers
        args.num_attention_heads = num_attention_heads
        args.num_key_value_heads = num_key_value_heads
        args.hidden_size = hidden_size
        if head_dim is not None:
            args.head_dim = head_dim
        return args

    def _make_model(self, **kwargs):
        model = MagicMock(spec=[])
        model.args = self._make_model_args(**kwargs)
        return model

    def test_basic_estimate(self):
        """KV cache bytes = layers * 2 * kv_heads * head_dim * tokens * 2 * MEMORY_SAFETY_FACTOR."""
        model = self._make_model(
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
        )
        # head_dim = 4096 / 32 = 128
        # raw = 32 * 2 * 8 * 128 * 1000 * 2 = 131_072_000
        # expected = int(131_072_000 * 1.3) = 170_393_600
        result = estimate_kv_cache_bytes(model, 1000)
        assert result == int(131_072_000 * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_zero_tokens(self):
        model = self._make_model()
        assert estimate_kv_cache_bytes(model, 0) == 0

    def test_gqa_fallback_to_mha(self):
        """When num_key_value_heads is missing, fall back to num_attention_heads."""
        model = MagicMock()
        model.args = MagicMock(spec=[])
        model.args.num_hidden_layers = 32
        model.args.num_attention_heads = 32
        model.args.hidden_size = 4096
        # Delete num_key_value_heads so hasattr returns False
        del model.args.num_key_value_heads
        # head_dim = 128, kv_heads = 32 (fallback)
        # raw = 32 * 2 * 32 * 128 * 100 * 2 = 52_428_800
        result = estimate_kv_cache_bytes(model, 100)
        assert result == int(52_428_800 * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_large_prompt(self):
        """Test with a 22k token prompt (the crash scenario)."""
        model = self._make_model(
            num_hidden_layers=28,
            num_attention_heads=28,
            num_key_value_heads=4,
            hidden_size=3584,
        )
        # head_dim = 3584 / 28 = 128
        # raw = 28 * 2 * 4 * 128 * 22000 * 2 = 1_261_568_000 (~1.2 GB)
        result = estimate_kv_cache_bytes(model, 22000)
        assert result == int(1_261_568_000 * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_explicit_head_dim(self):
        """When model.args.head_dim exists, use it instead of hidden_size // num_heads."""
        model = self._make_model(
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            head_dim=256,
        )
        # raw = 32 * 2 * 8 * 256 * 100 * 2 = 26_214_400
        result = estimate_kv_cache_bytes(model, 100)
        assert result == int(26_214_400 * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_vlm_fallback_to_language_model_args(self):
        """Falls back to model.language_model.args for VLM models."""
        model = MagicMock(spec=[])
        model.language_model = MagicMock(spec=[])
        model.language_model.args = self._make_model_args(
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
        )
        result = estimate_kv_cache_bytes(model, 1000)
        assert result == int(131_072_000 * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_vlm_introspects_language_model_layers(self):
        """VLM layer introspection uses language_model.model.layers, not model.model."""
        model = MagicMock(spec=[])
        model.language_model = MagicMock(spec=[])
        model.language_model.args = self._make_model_args(
            num_hidden_layers=32,
            num_attention_heads=32,
            hidden_size=4096,
        )
        # Remove num_key_value_heads from args to force introspection
        del model.language_model.args.num_key_value_heads

        # language_model.model.layers has the real attention layers
        layers = []
        for _ in range(32):
            layer = MagicMock()
            layer.self_attn = MagicMock()
            layer.self_attn.n_kv_heads = 4
            layers.append(layer)
        model.language_model.model = MagicMock()
        model.language_model.model.layers = layers

        # Should use introspected kv_heads=4, not fallback to num_attention_heads=32
        result = estimate_kv_cache_bytes(model, 1000)
        expected_raw = 32 * 2 * 4 * 128 * 1000 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_vlm_fallback_to_config(self):
        """Falls back to model.config or model.language_model.config when args missing."""
        model = MagicMock(spec=[])
        model.language_model = MagicMock(spec=[])
        model.language_model.config = self._make_model_args(
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
        )
        result = estimate_kv_cache_bytes(model, 1000)
        assert result == int(131_072_000 * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_vlm_text_config_wrapper_prefers_language_model_args(self):
        """When model.args is a text_config wrapper (Qwen3.5 MoE pattern), prefer language_model.args.

        Qwen3_5_MoE's top-level ModelArgs only has ``model_type`` and ``text_config``;
        the real attention config lives at ``model.language_model.args``. The estimator
        must not blindly use the wrapper, which would AttributeError on num_attention_heads.
        """
        model = MagicMock(spec=[])
        # Wrapper args (mimics Qwen3_5_MoE.ModelArgs): has model_type + text_config,
        # but NOT num_attention_heads / num_hidden_layers.
        wrapper = MagicMock(spec=[])
        wrapper.model_type = "qwen3_5_moe"
        wrapper.text_config = {"num_hidden_layers": 64}
        model.args = wrapper

        model.language_model = MagicMock(spec=[])
        model.language_model.args = self._make_model_args(
            num_hidden_layers=64,
            num_attention_heads=32,
            num_key_value_heads=4,
            hidden_size=5120,
            head_dim=256,
        )
        # raw = 64 * 2 * 4 * 256 * 1000 * 2 = 262_144_000
        result = estimate_kv_cache_bytes(model, 1000)
        assert result == int(262_144_000 * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_raises_when_no_args_found(self):
        """Raises AttributeError when model has no discoverable args or config."""
        model = MagicMock(spec=[])
        with pytest.raises(AttributeError, match="no 'args'"):
            estimate_kv_cache_bytes(model, 1000)

    def test_wrapper_without_language_model_raises(self):
        """Wrapper args + no language_model → explicit error (not opaque later crash)."""
        model = MagicMock(spec=[])
        wrapper = MagicMock(spec=[])
        wrapper.text_config = {"num_hidden_layers": 64}
        model.args = wrapper
        with pytest.raises(AttributeError, match="text_config wrapper"):
            estimate_kv_cache_bytes(model, 1000)

    def test_wrapper_with_empty_language_model_raises(self):
        """Wrapper args + language_model without args/config → explicit error."""
        model = MagicMock(spec=[])
        wrapper = MagicMock(spec=[])
        wrapper.text_config = {"num_hidden_layers": 64}
        model.args = wrapper
        model.language_model = MagicMock(spec=[])
        with pytest.raises(AttributeError, match="text_config wrapper"):
            estimate_kv_cache_bytes(model, 1000)

    def test_nas_model_with_per_layer_variable_attention(self):
        """NAS models (nemotron-nas) have per-layer variable attention.

        Only layers with actual attention contribute to KV cache, and
        the KV head count comes from each layer's n_kv_heads, not from
        num_attention_heads (which would be a huge overestimate).
        """
        # Simulate nemotron-nas: 80 layers total, 49 with attention (8 kv_heads),
        # 31 with no_op (self_attn=None). No num_key_value_heads in args.
        args = MagicMock(spec=[])
        args.num_hidden_layers = 80
        args.num_attention_heads = 64
        args.hidden_size = 8192
        # num_key_value_heads is NOT on args (NAS model)
        # head_dim is NOT on args

        model = MagicMock(spec=[])
        model.args = args

        # Build layers: 49 with attention, 31 without
        layers = []
        for i in range(80):
            layer = MagicMock()
            if i % 80 < 49:  # first 49 layers have attention
                attn = MagicMock()
                attn.n_kv_heads = 8
                layer.self_attn = attn
            else:
                layer.self_attn = None
            layers.append(layer)
        model.model = MagicMock()
        model.model.layers = layers

        # head_dim = 8192 / 64 = 128
        # Correct: 49 layers * 2 * 8 kv_heads * 128 head_dim * 1000 tokens * 2 bytes
        # = 49 * 2 * 8 * 128 * 1000 * 2 = 200_704_000
        result = estimate_kv_cache_bytes(model, 1000)
        expected_raw = 49 * 2 * 8 * 128 * 1000 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_nas_model_no_layers_introspection_fallback(self):
        """When model has no introspectable layers, fall back to args-based estimate."""
        args = MagicMock(spec=[])
        args.num_hidden_layers = 80
        args.num_attention_heads = 64
        args.hidden_size = 8192
        # No num_key_value_heads — falls back to num_attention_heads

        model = MagicMock(spec=[])
        model.args = args

        # No model.model.layers available
        del model.model

        # Falls back to: 80 * 2 * 64 * 128 * 1000 * 2
        result = estimate_kv_cache_bytes(model, 1000)
        expected_raw = 80 * 2 * 64 * 128 * 1000 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_nas_model_wrong_attn_attr_name_falls_back_to_args(self):
        """If layers exist but use a different attr name than self_attn, fall back to args."""
        args = MagicMock(spec=[])
        args.num_hidden_layers = 32
        args.num_attention_heads = 32
        args.num_key_value_heads = 8
        args.hidden_size = 4096

        model = MagicMock(spec=[])
        model.args = args

        layers = []
        for _ in range(32):
            layer = MagicMock(spec=["attention"])  # has "attention", not "self_attn"
            layer.attention = MagicMock()
            layer.attention.n_kv_heads = 8
            layers.append(layer)
        model.model = MagicMock()
        model.model.layers = layers

        # Should fall back to args-based estimate, not return 0
        result = estimate_kv_cache_bytes(model, 1000)
        expected_raw = 32 * 2 * 8 * 128 * 1000 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_mla_model_uses_compressed_kv_dimensions(self):
        """MLA models (DeepSeek V3) store compressed KV: kv_lora_rank + qk_rope_head_dim per layer.

        The KV cache should NOT use num_key_value_heads * head_dim (which is the
        uncompressed attention dimension), but instead kv_lora_rank + qk_rope_head_dim.
        """
        args = MagicMock(spec=[])
        args.num_hidden_layers = 61
        args.num_attention_heads = 128
        args.num_key_value_heads = 128
        args.hidden_size = 7168
        args.kv_lora_rank = 512
        args.qk_rope_head_dim = 64
        model = MagicMock(spec=[])
        model.args = args

        result = estimate_kv_cache_bytes(model, 1000)

        # MLA cache per layer per token: (kv_lora_rank + qk_rope_head_dim) * 2 bytes
        # = (512 + 64) * 2 = 1152 bytes  (keys=compressed_kv, values=k_pe, 1 "head" each)
        # Total raw = 61 * (512 + 64) * 2 * 1000 * 2 = 140_608_000
        # Note: factor of 2 for K+V cache entries (compressed_kv stored as keys,
        # k_pe stored as values — both have 1 effective head).
        expected_raw = 61 * 2 * (512 + 64) * 1000 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

        # Verify it's dramatically less than the naive MHA estimate
        naive_head_dim = 7168 // 128  # = 56
        naive_raw = 61 * 2 * 128 * naive_head_dim * 1000 * 2
        assert result < naive_raw  # MLA should be ~25x smaller

    def test_mla_hybrid_charges_only_its_attention_layers(self):
        """GigaChat 4: 8 of 32 layers are MLA (the rest are Gated DeltaNet,
        whose state doesn't grow with the prompt), and each MLA layer also
        caches the sparse indexer's keys. Charging all 32 layers would 503
        long prompts that fit."""
        args = MagicMock(spec=[])
        args.num_hidden_layers = 32
        args.num_attention_heads = 32
        args.hidden_size = 2560
        args.kv_lora_rank = 512
        args.qk_rope_head_dim = 64
        args.full_attention_layers = [3, 7, 11, 15, 19, 23, 27, 31]
        args.index_topk = 2048
        args.index_head_dim = 128
        model = MagicMock(spec=[])
        model.args = args

        result = estimate_kv_cache_bytes(model, 1000)

        expected_raw = 8 * (2 * (512 + 64) + 128) * 1000 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

        # A dense attention layer has no indexer, so no indexer keys.
        # (Layer 5 is not an attention layer, so it has none to leave out.)
        args.dense_attention_layers = [3, 5, 7]
        result = estimate_kv_cache_bytes(model, 1000)
        expected_raw = (8 * 2 * (512 + 64) + 6 * 128) * 1000 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_gemma4_hybrid_attention_with_sliding_window(self):
        """Gemma 4-style hybrid model: sliding-window + full attention with per-layer head_dim.

        Gemma 4 31b has:
          - 60 layers total
          - 50 sliding-window layers (n_kv=16, head_dim=256, capped at 1024 tokens)
          - 10 full-attention layers (n_kv=4, head_dim=512, uncapped)

        Naive estimation (uniform layers, no window cap) overestimates by ~8x
        for long prompts and triggers spurious MemoryError 503s.
        """
        args = MagicMock(spec=[])
        args.num_hidden_layers = 60
        args.num_attention_heads = 32
        args.num_key_value_heads = 16
        args.hidden_size = 5376
        args.head_dim = 256
        args.global_head_dim = 512
        args.sliding_window = 1024

        model = MagicMock(spec=[])
        model.args = args

        layers = []
        for i in range(60):
            layer = MagicMock()
            attn = MagicMock()
            # Mimic mlx-vlm gemma4: full-attention layers have larger head_dim
            # but fewer kv_heads.  Layer types alternate (5 sliding, 1 full).
            if i % 6 == 5:
                attn.n_kv_heads = 4
                attn.head_dim = 512
                attn.is_sliding = False
            else:
                attn.n_kv_heads = 16
                attn.head_dim = 256
                attn.is_sliding = True
            layer.self_attn = attn
            layers.append(layer)
        model.model = MagicMock()
        model.model.layers = layers

        num_tokens = 33181
        # Expected per-layer (a rotating cache peaks at window + one prefill
        # chunk while prefilling, #762):
        #   sliding: 2 * 16 * 256 * min(33181, 1024 + 2048) * 2
        #   full:    2 * 4 * 512 * 33181 * 2
        sliding_per_layer = 2 * 16 * 256 * (1024 + PREFILL_CHUNK_TOKENS) * 2
        full_per_layer = 2 * 4 * 512 * num_tokens * 2
        expected_raw = 50 * sliding_per_layer + 10 * full_per_layer

        result = estimate_kv_cache_bytes(model, num_tokens)
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

        # Sanity check: result should fit in 16 GB.  The naive uniform-layer
        # formula (60 * 2 * 16 * 256 * 33181 * 2 * 1.3) ≈ 38 GB would not.
        assert result < 16 * 1024**3, f"Expected ~6.8 GB, got {result / 1024**3:.1f} GB"

    def test_per_layer_sliding_window_override(self):
        """Per-layer self_attn.sliding_window_size takes precedence over args.sliding_window.

        Defensive test: today no shipping model exposes heterogeneous
        per-layer windows, but the introspection should honour them if a
        future model does.
        """
        args = MagicMock(spec=[])
        args.num_hidden_layers = 4
        args.num_attention_heads = 8
        args.num_key_value_heads = 8
        args.hidden_size = 1024
        args.head_dim = 128
        args.sliding_window = 4096  # global default

        model = MagicMock(spec=[])
        model.args = args

        layers = []
        for _ in range(4):
            layer = MagicMock()
            attn = MagicMock()
            attn.n_kv_heads = 8
            attn.head_dim = 128
            attn.is_sliding = True
            # Per-layer window — overrides the global args.sliding_window
            attn.sliding_window_size = 512
            layer.self_attn = attn
            layers.append(layer)
        model.model = MagicMock()
        model.model.layers = layers

        # 8000 tokens, but per-layer window is 512 (not 4096), plus one
        # prefill chunk of headroom.
        result = estimate_kv_cache_bytes(model, 8000)
        expected_raw = 4 * 2 * 8 * 128 * (512 + PREFILL_CHUNK_TOKENS) * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_sliding_window_cap_short_prompt(self):
        """When num_tokens < sliding_window, sliding layers should NOT be capped down."""
        args = MagicMock(spec=[])
        args.num_hidden_layers = 4
        args.num_attention_heads = 8
        args.num_key_value_heads = 8
        args.hidden_size = 1024
        args.head_dim = 128
        args.sliding_window = 1024

        model = MagicMock(spec=[])
        model.args = args

        layers = []
        for _ in range(4):
            layer = MagicMock()
            attn = MagicMock()
            attn.n_kv_heads = 8
            attn.head_dim = 128
            attn.is_sliding = True
            layer.self_attn = attn
            layers.append(layer)
        model.model = MagicMock()
        model.model.layers = layers

        # 500 < 1024, so sliding layers use full prompt length
        result = estimate_kv_cache_bytes(model, 500)
        expected_raw = 4 * 2 * 8 * 128 * 500 * 2
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_turboquant_4bit_counts_side_buffer(self):
        """The estimate gates *live generation*, during which a TurboQuant
        cache holds its packed state AND the full-precision dequant side
        buffer (``_key_dequant``/``_value_dequant``, shed only once the cache
        is stored). Charging only the packed size admitted prompts ~5x larger
        than fit and OOM'd Metal mid-prefill (#748 review).

        Per head per K or V entry at head_dim=128: fp16 256 bytes;
        TurboQuant 4-bit 64 packed + 4 norm + 256 side buffer = 324 bytes.
        """
        model = self._make_model(
            num_hidden_layers=80,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            hidden_size=8192,
        )
        fp16_result = estimate_kv_cache_bytes(model, 37000)
        tq4_result = estimate_kv_cache_bytes(
            model, 37000, kv_cache_quant="turboquant:4"
        )
        assert tq4_result > fp16_result
        assert fp16_result / tq4_result == pytest.approx(256 / 324, rel=0.01)

    def test_turboquant_2bit_counts_side_buffer(self):
        """2-bit: 32 packed + 4 norm + 256 side buffer = 292 bytes."""
        model = self._make_model(
            num_hidden_layers=80,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            hidden_size=8192,
        )
        fp16_result = estimate_kv_cache_bytes(model, 37000)
        tq2_result = estimate_kv_cache_bytes(
            model, 37000, kv_cache_quant="turboquant:2"
        )
        assert fp16_result / tq2_result == pytest.approx(256 / 292, rel=0.01)

    def test_shard_reduces_estimate(self):
        """ShardQuant KV cache must reduce the estimate too — before #634 it
        was ignored, so shard-quant models were estimated at full fp16 and
        503'd long prompts that would actually fit.
        """
        model = self._make_model(
            num_hidden_layers=80,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            hidden_size=8192,
        )
        fp16_result = estimate_kv_cache_bytes(model, 37000)
        shard_result = estimate_kv_cache_bytes(model, 37000, kv_cache_quant="shard:4")
        assert shard_result < fp16_result
        # Same conservative packed formula as turboquant: 256 → 68 bytes.
        assert fp16_result / shard_result == pytest.approx(256 / 68, rel=0.01)

    def test_turboquant_none_unchanged(self):
        """Passing kv_cache_quant=None should give the same result as no arg."""
        model = self._make_model()
        assert estimate_kv_cache_bytes(model, 1000) == estimate_kv_cache_bytes(
            model, 1000, kv_cache_quant=None
        )

    def test_qwen3_next_hybrid_linear_and_full_attention(self):
        """Qwen3-Next: only full-attention layers have KV cache, linear layers are skipped.

        Qwen3-Next has 48 layers with full_attention_interval=4, meaning every
        4th layer (12 total) uses full attention with KVCache, while the other
        36 use Gated Delta Net (linear attention) with fixed-size ArraysCache.

        The estimator must skip linear layers (no self_attn) and correctly read
        num_key_value_heads (not n_kv_heads) from the full-attention layers.
        Without this, the estimate is 4x too high and triggers spurious 503s.
        """
        args = MagicMock(spec=[])
        args.num_hidden_layers = 48
        args.num_attention_heads = 16
        args.num_key_value_heads = 2
        args.hidden_size = 2048
        args.head_dim = 256

        model = MagicMock(spec=[])
        model.args = args

        layers = []
        for i in range(48):
            layer = MagicMock()
            if (i + 1) % 4 == 0:
                # Full-attention layer — uses num_key_value_heads (not n_kv_heads)
                attn = MagicMock(spec=[])
                attn.num_key_value_heads = 2
                attn.head_dim = 256
                attn.is_sliding = False
                layer.self_attn = attn
            else:
                # Linear attention layer — no self_attn
                layer.self_attn = None
            layers.append(layer)
        model.model = MagicMock()
        model.model.layers = layers

        num_tokens = 86245
        # Only 12 full-attention layers contribute to growing KV cache
        expected_raw = 12 * 2 * 2 * 256 * num_tokens * 2
        result = estimate_kv_cache_bytes(model, num_tokens)
        assert result == int(expected_raw * _inf_mod.MEMORY_SAFETY_FACTOR)

        # Verify: ~2.6 GB, NOT ~10.3 GB
        assert result < 4 * 1024**3, f"Expected ~2.6 GB, got {result / 1024**3:.1f} GB"

        # The naive fallback (all 48 layers) would give ~10.3 GB
        naive_raw = 48 * 2 * 2 * 256 * num_tokens * 2
        naive = int(naive_raw * _inf_mod.MEMORY_SAFETY_FACTOR)
        assert naive > 10 * 1024**3  # confirm the old estimate was wrong
        assert result < naive / 3  # introspection should be at least 3x lower

    def test_kv_eviction_caps_num_tokens(self):
        """#755 review: a kv_eviction request runs with the bounded
        RotatingKVCache, so the charged horizon caps at
        ``sink + window + PREFILL_CHUNK_TOKENS`` (the same #762 formula the
        layout-rotating entries use) instead of prompt + max_tokens."""
        model = self._make_model(
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
        )
        # head_dim = 128, kv_heads = 8. Cap = 4 + 512 + 2048 = 2564.
        capped_raw = 32 * 2 * 8 * 128 * 2564 * 2
        assert estimate_kv_cache_bytes(model, 22000, kv_eviction="4:512") == int(
            capped_raw * _inf_mod.MEMORY_SAFETY_FACTOR
        )
        # The horizon itself, below the cap, is charged as-is.
        assert estimate_kv_cache_bytes(model, 2564, kv_eviction="4:512") == int(
            capped_raw * _inf_mod.MEMORY_SAFETY_FACTOR
        )
        uncapped_raw = 32 * 2 * 8 * 128 * 2565 * 2
        assert estimate_kv_cache_bytes(model, 2565, kv_eviction="4:512") == int(
            capped_raw * _inf_mod.MEMORY_SAFETY_FACTOR
        )
        assert uncapped_raw > capped_raw  # the cap decided, not identity

    def test_kv_eviction_quant_wins_no_cap(self):
        """#755 round-4: the factory's 'KV quant wins over eviction'
        precedence is encoded in the estimator — with both configured the
        built cache is the unbounded quant one, so no cap even if a future
        caller passes both."""
        model = self._make_model()
        assert estimate_kv_cache_bytes(
            model, 22000, kv_cache_quant="turboquant:4", kv_eviction="4:512"
        ) == estimate_kv_cache_bytes(model, 22000, kv_cache_quant="turboquant:4")

    def test_kv_eviction_under_cap_is_unchanged(self):
        """A horizon already below the cap is charged as-is."""
        model = self._make_model()
        assert estimate_kv_cache_bytes(
            model, 1000, kv_eviction="4:512"
        ) == estimate_kv_cache_bytes(model, 1000)

    def test_kv_eviction_invalid_spec_stays_uncapped(self):
        """Config load validates the spec; a malformed one that still reaches
        the estimator must not crash the preflight — it stays on the
        conservative full-horizon charge."""
        model = self._make_model()
        assert estimate_kv_cache_bytes(
            model, 1000, kv_eviction="garbage"
        ) == estimate_kv_cache_bytes(model, 1000)

    def test_kv_eviction_hybrid_layout_stays_uncapped(self):
        """A mixed layout can't host the bounded cache (the factory leaves it
        untouched), so the horizon is not capped even with kv_eviction set."""
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        args = MagicMock(spec=[])
        args.num_hidden_layers = 2
        args.num_attention_heads = 8
        args.num_key_value_heads = 2
        args.hidden_size = 1024
        args.head_dim = 128
        model = MagicMock(spec=["args", "make_cache"])
        model.args = args
        model.make_cache = MagicMock(
            side_effect=lambda: [
                KVCache(),
                RotatingKVCache(max_size=512, keep=0),
            ]
        )
        assert estimate_kv_cache_bytes(
            model, 40000, kv_eviction="4:512"
        ) == estimate_kv_cache_bytes(model, 40000)

    def test_kv_eviction_mla_early_return_stays_uncapped(self):
        """The MLA branch runs before any layout introspection and keeps the
        full horizon — an overestimate for an MLA model with eviction is the
        safe direction."""
        args = MagicMock(spec=[])
        args.kv_lora_rank = 512
        args.qk_rope_head_dim = 64
        args.num_hidden_layers = 60
        model = MagicMock(spec=[])
        model.args = args
        result = estimate_kv_cache_bytes(model, 22000, kv_eviction="4:512")
        raw = 60 * 2 * (512 + 64) * 22000 * 2
        assert result == int(raw * _inf_mod.MEMORY_SAFETY_FACTOR)


class TestEstimateKvCacheBytesCacheLayout:
    """#762: the estimate follows the model's actual cache layout
    (``make_cache()``), not just ``layers``.

    Gemma 4 E2B-shaped fixture: 35 layers, the last 20 KV-shared (no cache of
    their own), every 5th layer full attention (n_kv=1, head_dim=512), the
    rest sliding (n_kv=1, head_dim=256, window 512).
    """

    N_LAYERS = 35
    N_SHARED = 20
    WINDOW = 512

    @staticmethod
    def _is_full(i: int) -> bool:
        return i % 5 == 4

    @staticmethod
    def _tq4_ratio(head_dim: int) -> float:
        # Mirrors kv_budget._quant_ratio for turboquant:4: packed + f32 norm
        # + fp16 side buffer, per K and V entry, relative to fp16.
        fp16 = head_dim * 2
        entry = head_dim // 2 + 4 + fp16
        return (2 * entry) / (2 * fp16)

    def _layer(self, i: int, *, flags: str):
        layer = MagicMock()
        attn = MagicMock()
        attn.n_kv_heads = 1
        attn.head_dim = 512 if self._is_full(i) else 256
        attn.is_sliding = not self._is_full(i)
        shared = i >= self.N_LAYERS - self.N_SHARED
        if flags == "mlx_lm":
            attn.has_kv = not shared
        elif flags == "mlx_vlm":
            attn.is_kv_shared_layer = shared
        layer.self_attn = attn
        return layer

    def _layout(self, *, kv_cls=None, rot_cls=None):
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        kv_cls = kv_cls or KVCache
        rot_cls = rot_cls or RotatingKVCache
        return [
            kv_cls() if self._is_full(i) else rot_cls(max_size=self.WINDOW, keep=0)
            for i in range(self.N_LAYERS - self.N_SHARED)
        ]

    def _model(self, *, flags: str = "mlx_lm", layout=None, make_cache=True):
        args = MagicMock(spec=[])
        args.num_hidden_layers = self.N_LAYERS
        args.num_attention_heads = 8
        args.num_key_value_heads = 1
        args.hidden_size = 1536
        args.head_dim = 256
        args.sliding_window = self.WINDOW
        attrs = ["args", "model"] + (["make_cache"] if make_cache else [])
        model = MagicMock(spec=attrs)
        model.args = args
        model.model = MagicMock()
        model.model.layers = [self._layer(i, flags=flags) for i in range(self.N_LAYERS)]
        if make_cache:
            built = layout if layout is not None else self._layout()
            model.make_cache = MagicMock(side_effect=lambda: list(built))
        return model

    def _expected(
        self,
        num_tokens: int,
        *,
        quant: bool,
        owned=None,
        layers=None,
    ) -> int:
        """Every prefill path chunks, Gemma 4's pure-rotating layout included,
        and a ``RotatingKVCache`` keeps ``max_size - 1 + S`` tokens while
        prefilling a chunk of S, so its sliding layers peak at window + one
        prefill chunk."""
        owned = self.N_LAYERS - self.N_SHARED if owned is None else owned
        sliding_tokens = min(num_tokens, self.WINDOW + PREFILL_CHUNK_TOKENS)
        raw = 0.0
        for i in range(owned) if layers is None else layers:
            if self._is_full(i):
                raw += (
                    2 * 512 * num_tokens * 2 * (self._tq4_ratio(512) if quant else 1.0)
                )
            else:
                raw += 2 * 256 * sliding_tokens * 2
        return int(raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_kv_shared_layers_not_charged_mlx_lm_flags(self):
        """mlx-lm Gemma 4: ``self_attn.has_kv`` is False on KV-shared layers."""
        model = self._model(flags="mlx_lm")
        assert estimate_kv_cache_bytes(model, 40000) == self._expected(
            40000, quant=False
        )

    def test_kv_shared_layers_not_charged_mlx_vlm_flags(self):
        """mlx-vlm Gemma 4: ``self_attn.is_kv_shared_layer`` is True on
        KV-shared layers."""
        model = self._model(flags="mlx_vlm")
        assert estimate_kv_cache_bytes(model, 40000) == self._expected(
            40000, quant=False
        )

    def test_short_layout_without_shared_flags_is_ignored(self):
        """A layout shorter than ``layers`` is only trusted when every layer
        past its end is flagged KV-shared. Otherwise the positional mapping
        can't be verified (a ``make_cache`` that skips non-attention layers
        would misalign it), so the layout is ignored and every attention
        layer is charged — over-, never under-counting."""
        model = self._model(flags="none")
        assert estimate_kv_cache_bytes(model, 40000) == self._expected(
            40000, quant=False, owned=self.N_LAYERS
        )

    def test_short_layout_with_partially_flagged_tail_is_ignored(self):
        model = self._model(flags="mlx_lm")
        # One tail layer loses its flag: the tail is no longer provably shared.
        del model.model.layers[-1].self_attn.has_kv
        model.model.layers[-1].self_attn.has_kv = None
        result = estimate_kv_cache_bytes(model, 40000)
        # Flagged layers are still skipped; the unflagged one is charged, and
        # the layout no longer caps/excludes anything by position.
        charged = [*range(self.N_LAYERS - self.N_SHARED), self.N_LAYERS - 1]
        assert result == self._expected(40000, quant=False, layers=charged)

    def test_kv_shared_flag_honoured_without_make_cache(self):
        model = self._model(flags="mlx_lm", make_cache=False)
        assert estimate_kv_cache_bytes(model, 40000) == self._expected(
            40000, quant=False
        )

    def test_sliding_cap_includes_prefill_chunk_without_layout(self):
        """mlx-lm's ``RotatingKVCache`` keeps ``max_size - 1 + S`` tokens
        while prefilling a chunk of S, so a chunked prefill peaks at window +
        one chunk, not at the window."""
        model = self._model(make_cache=False)
        n = self.WINDOW + PREFILL_CHUNK_TOKENS + 100  # the cap bites
        assert estimate_kv_cache_bytes(model, n) == self._expected(n, quant=False)

    def test_rotating_entry_in_hybrid_layout_is_chunk_capped(self):
        """With an ``ArraysCache`` in the layout the prefill is chunked, so a
        rotating entry is capped at its ``max_size`` + one chunk — even when
        ``self_attn`` doesn't report ``is_sliding`` (the layout is
        authoritative) — and stays fp16 under ``kv_cache_quant``."""
        from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache

        args = MagicMock(spec=[])
        args.num_hidden_layers = 3
        args.num_attention_heads = 8
        args.num_key_value_heads = 2
        args.hidden_size = 1024
        args.head_dim = 128
        model = MagicMock(spec=["args", "model", "make_cache"])
        model.args = args
        model.model = MagicMock()
        linear = MagicMock()
        linear.self_attn = None  # GatedDeltaNet layer
        layers = [linear]
        for _ in range(2):
            layer = MagicMock()
            layer.self_attn = MagicMock(spec=["n_kv_heads", "head_dim"])
            layer.self_attn.n_kv_heads = 2
            layer.self_attn.head_dim = 128
            layers.append(layer)
        model.model.layers = layers
        model.make_cache = MagicMock(
            side_effect=lambda: [
                ArraysCache(size=2),
                RotatingKVCache(max_size=512),
                KVCache(),
            ]
        )
        n = 40000
        ratio = self._tq4_ratio(128)
        raw = (
            2 * 2 * 128 * (512 + PREFILL_CHUNK_TOKENS) * 2 + 2 * 2 * 128 * n * 2 * ratio
        )
        result = estimate_kv_cache_bytes(model, n, kv_cache_quant="turboquant:4")
        assert result == int(raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_pure_rotating_layout_is_chunk_capped(self):
        """gpt-oss: a pure-rotating layout (no ``ArraysCache``) is prefilled in
        chunks like any other (it used to take one call that kept every
        prompt token), so its sliding layers peak at window + one chunk."""
        from mlx_lm.models.cache import RotatingKVCache

        args = MagicMock(spec=[])
        args.num_hidden_layers = 4
        args.num_attention_heads = 8
        args.num_key_value_heads = 2
        args.hidden_size = 1024
        args.head_dim = 64
        model = MagicMock(spec=["args", "model", "make_cache"])
        model.args = args
        model.model = MagicMock()
        layers = []
        for _ in range(4):
            layer = MagicMock()
            # gpt-oss's attention exposes neither is_sliding nor a window.
            layer.self_attn = MagicMock(spec=["num_key_value_heads", "head_dim"])
            layer.self_attn.num_key_value_heads = 2
            layer.self_attn.head_dim = 64
            layers.append(layer)
        model.model.layers = layers
        model.make_cache = MagicMock(
            side_effect=lambda: [RotatingKVCache(max_size=128) for _ in range(4)]
        )
        n = 100_000
        expected = int(
            4
            * 2
            * 2
            * 64
            * (128 + PREFILL_CHUNK_TOKENS)
            * 2
            * _inf_mod.MEMORY_SAFETY_FACTOR
        )
        assert estimate_kv_cache_bytes(model, n) == expected

    def test_plain_entry_overrides_is_sliding(self):
        """The layout is authoritative both ways: an unbounded plain
        ``KVCache`` entry on a layer reporting ``is_sliding=True`` (mlx-vlm
        inkling) holds every token, so no window cap applies."""
        from mlx_lm.models.cache import KVCache

        model = self._model(
            layout=[KVCache() for _ in range(self.N_LAYERS - self.N_SHARED)]
        )
        owned = self.N_LAYERS - self.N_SHARED
        raw = sum(
            2 * (512 if self._is_full(i) else 256) * 40000 * 2 for i in range(owned)
        )
        assert estimate_kv_cache_bytes(model, 40000) == int(
            raw * _inf_mod.MEMORY_SAFETY_FACTOR
        )

    def test_nemotron_nas_compacted_layout_charges_every_attention_layer(self):
        """Nemotron-NAS ``make_cache`` skips no-op layers, so the layout is
        shorter than ``layers`` and misaligned with it. The trailing real
        attention layers must still be charged."""
        from mlx_lm.models.cache import KVCache

        args = MagicMock(spec=[])
        args.num_hidden_layers = 10
        args.num_attention_heads = 8
        args.hidden_size = 1024
        model = MagicMock(spec=["args", "model", "make_cache"])
        model.args = args
        model.model = MagicMock()
        layers = []
        for i in range(10):
            layer = MagicMock()
            if i in (1, 4, 6):
                layer.self_attn = None  # no-op attention
            else:
                layer.self_attn = MagicMock()
                layer.self_attn.n_kv_heads = 8
            layers.append(layer)
        model.model.layers = layers
        model.make_cache = MagicMock(
            side_effect=lambda: [
                KVCache() for layer in layers if layer.self_attn is not None
            ]
        )
        expected = int(7 * 2 * 8 * 128 * 1000 * 2 * _inf_mod.MEMORY_SAFETY_FACTOR)
        assert estimate_kv_cache_bytes(model, 1000) == expected

    def test_unmapped_mixed_layout_never_charges_below_fp16(self):
        """When a short layout can't be mapped onto layers, which of them the
        factory quantizes is unknown. With mixed entry types an unmapped layer
        must not be charged below fp16 (shard's ratio is < 1)."""
        model = self._model(flags="none")
        result = estimate_kv_cache_bytes(model, 40000, kv_cache_quant="shard:4")
        assert result == self._expected(40000, quant=False, owned=self.N_LAYERS)

    def test_unmapped_all_plain_layout_keeps_quant_ratio(self):
        """Nemotron-NAS: the compacted layout can't be mapped, but every entry
        is a plain ``KVCache``, so every cache is quantized."""
        from mlx_lm.models.cache import KVCache

        args = MagicMock(spec=[])
        args.num_hidden_layers = 4
        args.num_attention_heads = 8
        args.hidden_size = 1024
        model = MagicMock(spec=["args", "model", "make_cache"])
        model.args = args
        model.model = MagicMock()
        layers = []
        for i in range(4):
            layer = MagicMock()
            if i == 1:
                layer.self_attn = None
            else:
                layer.self_attn = MagicMock()
                layer.self_attn.n_kv_heads = 8
            layers.append(layer)
        model.model.layers = layers
        model.make_cache = MagicMock(side_effect=lambda: [KVCache() for _ in range(3)])
        fp16 = estimate_kv_cache_bytes(model, 1000)
        shard = estimate_kv_cache_bytes(model, 1000, kv_cache_quant="shard:4")
        assert fp16 == int(3 * 2 * 8 * 128 * 1000 * 2 * _inf_mod.MEMORY_SAFETY_FACTOR)
        assert shard < fp16

    def test_args_fallback_charges_largest_declared_dims(self):
        """With no per-layer dims, the fallback charges every entry the
        largest head dim / KV-head count the config declares, so it can't
        undercount Gemma 4's 512-dim full-attention layers."""
        model = self._model(flags="mlx_lm")
        model.args.global_head_dim = 512
        model.args.num_global_key_value_heads = 2
        for layer in model.model.layers:
            layer.self_attn.n_kv_heads = None  # breaks introspection
        n = 40000
        owned = self.N_LAYERS - self.N_SHARED
        sliding = min(n, self.WINDOW + PREFILL_CHUNK_TOKENS)
        raw = sum(
            2 * 2 * 512 * (n if self._is_full(i) else sliding) * 2 for i in range(owned)
        )
        assert estimate_kv_cache_bytes(model, n) == int(
            raw * _inf_mod.MEMORY_SAFETY_FACTOR
        )

    def test_empty_layout_is_ignored(self):
        """An empty ``make_cache()`` result must not zero the estimate (that
        would disable the preflight); it counts as no layout."""
        model = self._model(flags="mlx_lm", layout=[])
        for layer in model.model.layers:
            layer.self_attn.n_kv_heads = None  # force the args fallback
        n = 1000
        raw = self.N_LAYERS * 2 * 1 * 256 * n * 2
        assert estimate_kv_cache_bytes(model, n) == int(
            raw * _inf_mod.MEMORY_SAFETY_FACTOR
        )

    def test_no_quant_skips_entry_type_checks(self):
        """Without ``kv_cache_quant`` the entry types don't change the charge,
        so the estimate must not call ``_is_plain_kv_cache`` (it can import
        mlx-vlm on the event loop / warn on text-only deployments)."""
        model = self._model()
        with patch(
            "applerum.engine.turboquant_cache._is_plain_kv_cache",
            side_effect=AssertionError("called without kv_cache_quant"),
        ):
            estimate_kv_cache_bytes(model, 40000)

    def test_args_fallback_follows_layout(self):
        """When per-layer introspection fails (no int ``n_kv_heads``), the
        args-based fallback charges one entry per cache in the layout —
        KV-shared layers own none, rotating entries are capped, and only
        plain entries get the quant ratio."""
        model = self._model(flags="mlx_lm")
        for layer in model.model.layers:
            layer.self_attn.n_kv_heads = None  # breaks introspection
        n = 40000
        owned = self.N_LAYERS - self.N_SHARED
        raw = 0.0
        for i in range(owned):
            # args: n_kv=1, head_dim=256 for every entry; the rotating ones
            # are capped at window + one prefill chunk.
            if self._is_full(i):
                raw += 2 * 256 * n * 2 * self._tq4_ratio(256)
            else:
                raw += 2 * 256 * min(n, self.WINDOW + PREFILL_CHUNK_TOKENS) * 2
        result = estimate_kv_cache_bytes(model, n, kv_cache_quant="turboquant:4")
        assert result == int(raw * _inf_mod.MEMORY_SAFETY_FACTOR)

    def test_quant_ratio_only_on_plain_kv_entries(self):
        """Sliding layers keep a fp16 ``RotatingKVCache`` under
        ``kv_cache_quant``; only the full-attention ``KVCache`` entries the
        factory replaces get the quant ratio."""
        model = self._model()
        result = estimate_kv_cache_bytes(model, 40000, kv_cache_quant="turboquant:4")
        assert result == self._expected(40000, quant=True)

    def test_mlx_vlm_layout(self):
        """mlx-vlm cache classes: its plain ``KVCache`` is quantized (exact
        type, like the factories), its ``RotatingKVCache`` caps the window."""
        from mlx_vlm.models.cache import KVCache as VlmKVCache
        from mlx_vlm.models.cache import RotatingKVCache as VlmRotating

        model = self._model(
            flags="mlx_vlm",
            layout=self._layout(kv_cls=VlmKVCache, rot_cls=VlmRotating),
        )
        result = estimate_kv_cache_bytes(model, 40000, kv_cache_quant="turboquant:4")
        assert result == self._expected(40000, quant=True)

    def test_non_plain_kv_subclass_stays_fp16(self):
        """An mlx-vlm ``KVCache`` subclass (Qwen3.8's ``QSAKVCache``) carries
        model state, so the factories leave it unquantized; the estimate
        must charge it at fp16."""
        from mlx_vlm.models.cache import KVCache as VlmKVCache

        class _QSALike(VlmKVCache):
            pass

        args = MagicMock(spec=[])
        args.num_hidden_layers = 4
        args.num_attention_heads = 8
        args.num_key_value_heads = 2
        args.hidden_size = 1024
        args.head_dim = 128
        model = MagicMock(spec=["args", "model", "make_cache"])
        model.args = args
        model.model = MagicMock()
        layers = []
        for _ in range(4):
            layer = MagicMock()
            layer.self_attn = MagicMock()
            layer.self_attn.n_kv_heads = 2
            layer.self_attn.head_dim = 128
            layer.self_attn.is_sliding = False
            layers.append(layer)
        model.model.layers = layers
        model.make_cache = MagicMock(side_effect=lambda: [_QSALike() for _ in range(4)])

        fp16 = estimate_kv_cache_bytes(model, 10000)
        quant = estimate_kv_cache_bytes(model, 10000, kv_cache_quant="shard:4")
        assert quant == fp16

    def test_make_cache_failure_falls_back_to_layers(self):
        """A ``make_cache()`` that raises or returns a non-list is ignored —
        the estimate falls back to per-layer introspection."""
        model = self._model(flags="mlx_lm")
        model.make_cache = MagicMock(side_effect=RuntimeError("boom"))
        assert estimate_kv_cache_bytes(model, 40000) == self._expected(
            40000, quant=False
        )
        model.make_cache = MagicMock(return_value=MagicMock())
        assert estimate_kv_cache_bytes(model, 40000) == self._expected(
            40000, quant=False
        )


class TestKvCachePreflightCheck:
    """Tests for the pre-flight KV cache memory check in _stream_completion."""

    @pytest.fixture
    def mock_lm(self):
        lm = MagicMock()
        lm.is_vlm = False
        lm.is_distributed = False
        lm.speculative_decoder = None
        type(lm).is_speculative = property(
            lambda self: self.speculative_decoder is not None
        )
        lm.model = MagicMock()
        lm.model.args = MagicMock()
        lm.model.args.num_hidden_layers = 32
        lm.model.args.num_attention_heads = 32
        lm.model.args.num_key_value_heads = 8
        lm.model.args.hidden_size = 4096
        lm.tokenizer = MagicMock()
        lm.text_tokenizer = MagicMock()
        lm.prompt_cache_store = MagicMock()
        lm.prompt_cache_store.get.return_value = None
        lm.prompt_cache_store.evict_all_to_disk = MagicMock()
        lm.prompt_cache_store.async_get = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_set = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_evict_all_to_disk = AsyncMock()
        lm.active_refs = 0
        lm.inference_timeout = None
        lm.inference_queue_timeout = None
        lm.sync_mode = None
        return lm

    @pytest.mark.asyncio
    async def test_rejects_when_kv_cache_exceeds_memory(self, mock_lm):
        """_stream_completion should raise MemoryError when estimated KV cache
        would push Metal memory over the limit."""
        stats = TimingStats()

        # Simulate: current memory is 10GB, limit is 12GB, KV cache needs 3GB
        # 10GB + 3GB > 12GB → should reject
        total_mem = 24 * 1024**3  # 24GB system
        current_metal = 10 * 1024**3  # 10GB used
        kv_estimate = 3 * 1024**3  # 3GB KV cache

        # Pre-acquire the real lock so the finally block can release it
        await _inference_lock.acquire()
        try:
            with (
                patch(
                    "applerum.utils.memory.get_system_memory_bytes",
                    return_value=total_mem,
                ),
                patch(
                    "applerum.utils.memory.get_metal_memory", return_value=current_metal
                ),
                patch("applerum.engine.inference.settings") as mock_settings,
                patch("applerum.engine.inference.mx"),
                patch(
                    "applerum.engine.inference.estimate_kv_cache_bytes",
                    return_value=kv_estimate,
                ),
                patch("applerum.engine.inference._safe_sync"),
                patch(
                    "applerum.engine.inference._await_deferred_cleanup",
                    new_callable=AsyncMock,
                ),
                patch(
                    "applerum.engine.inference._acquire_inference_lock",
                    new_callable=AsyncMock,
                ),
            ):
                mock_settings.memory_limit_fraction = 0.5  # 12GB limit
                mock_settings.prompt_cache = False
                mock_settings.inference_timeout = None
                mock_settings.sync_mode = "full"

                gen = _inf_mod._stream_completion(
                    mock_lm, list(range(22000)), 512, {}, stats
                )
                with pytest.raises(MemoryError, match="prompt too long"):
                    async for _ in gen:
                        pass
        finally:
            # Ensure lock is released even if test fails
            if _inference_lock.locked():
                _inference_lock.release()

    @pytest.mark.asyncio
    async def test_allows_when_kv_cache_fits(self, mock_lm):
        """Should proceed normally when KV cache fits in memory."""
        stats = TimingStats()

        total_mem = 24 * 1024**3
        current_metal = 5 * 1024**3  # 5GB used
        kv_estimate = 1 * 1024**3  # 1GB KV cache — fits within 12GB limit

        # Create a proper async iterable mock with one token
        final_token = StreamToken(
            text="hi",
            token=1,
            prompt_tokens=100,
            generation_tokens=1,
            prompt_tps=100.0,
            generation_tps=50.0,
        )
        mock_stream = AsyncMock()
        mock_stream.__aiter__ = MagicMock(return_value=mock_stream)
        mock_stream.__anext__ = AsyncMock(side_effect=[final_token, StopAsyncIteration])
        mock_stream._thread = None
        mock_stream.drain_and_join = AsyncMock()
        mock_stream.cancel = MagicMock()

        # Pre-acquire the real lock so the finally block can release it
        await _inference_lock.acquire()
        try:
            with (
                patch(
                    "applerum.utils.memory.get_system_memory_bytes",
                    return_value=total_mem,
                ),
                patch(
                    "applerum.utils.memory.get_metal_memory", return_value=current_metal
                ),
                patch("applerum.engine.inference.settings") as mock_settings,
                patch("applerum.engine.inference.mx"),
                patch(
                    "applerum.engine.inference.estimate_kv_cache_bytes",
                    return_value=kv_estimate,
                ),
                patch("applerum.engine.inference._safe_sync"),
                patch(
                    "applerum.engine.inference._await_deferred_cleanup",
                    new_callable=AsyncMock,
                ),
                patch(
                    "applerum.engine.inference._acquire_inference_lock",
                    new_callable=AsyncMock,
                ),
                patch(
                    "applerum.engine.inference.async_mlx_stream",
                    return_value=mock_stream,
                ),
                patch("applerum.engine.inference.parse_keep_alive", return_value=300),
            ):
                mock_settings.memory_limit_fraction = 0.5  # 12GB limit
                mock_settings.prompt_cache = False
                mock_settings.default_keep_alive = "5m"
                mock_settings.inference_timeout = None
                mock_settings.sync_mode = "full"

                gen = _inf_mod._stream_completion(
                    mock_lm, list(range(100)), 512, {}, stats
                )
                # Should not raise — just exhaust the generator
                chunks = []
                async for chunk in gen:
                    chunks.append(chunk)
                # Generator completed without MemoryError
        finally:
            if _inference_lock.locked():
                _inference_lock.release()

    # --- kv_eviction: the preflight estimate follows the bounded cache ---
    # (#755 review). The bounded RotatingKVCache holds at most
    # sink + window + one prefill chunk, so an over-window prompt that was
    # admitted *because* eviction is configured must not be 503'd by an
    # estimator charging the full prompt+max_tokens horizon.

    def _eviction_args(self):
        """Model args whose uncapped KV estimate for 22000+512 tokens is
        ~1.9 GB: the cap trims it to ~0.2 GB."""
        args = MagicMock()
        args.num_hidden_layers = 17
        args.num_attention_heads = 32
        args.num_key_value_heads = 8
        args.hidden_size = 4096
        args.head_dim = 128
        return args

    @pytest.mark.asyncio
    async def test_eviction_bounded_prompt_not_rejected(self, mock_lm):
        """Over-window prompt + eviction configured: the capped estimate fits,
        so the preflight admits the request it used to 503."""
        mock_lm.model.args = self._eviction_args()
        # Eviction governs: text, no quant, layout probe already True.
        mock_lm.kv_cache_quant = None
        mock_lm.kv_eviction = "4:512"
        mock_lm.kv_eviction_effective = True
        stats = TimingStats()

        total_mem = 24 * 1024**3
        current_metal = 10.5 * 1024**3  # only 1.5 GB headroom under the 12 GB limit
        # Uncapped horizon estimate (22000 + 512 tokens) ≈ 1.9 GB → would
        # exceed the limit; capped (sink+window+chunk = 2564 tokens) ≈ 0.2 GB.

        final_token = StreamToken(
            text="hi",
            token=1,
            prompt_tokens=100,
            generation_tokens=1,
            prompt_tps=100.0,
            generation_tps=50.0,
        )
        mock_stream = AsyncMock()
        mock_stream.__aiter__ = MagicMock(return_value=mock_stream)
        mock_stream.__anext__ = AsyncMock(side_effect=[final_token, StopAsyncIteration])
        mock_stream._thread = None
        mock_stream.drain_and_join = AsyncMock()
        mock_stream.cancel = MagicMock()

        await _inference_lock.acquire()
        try:
            with (
                patch(
                    "applerum.utils.memory.get_system_memory_bytes",
                    return_value=total_mem,
                ),
                patch(
                    "applerum.utils.memory.get_metal_memory", return_value=current_metal
                ),
                patch("applerum.engine.inference.settings") as mock_settings,
                patch("applerum.engine.inference.mx"),
                patch("applerum.engine.inference._safe_sync"),
                patch(
                    "applerum.engine.inference._await_deferred_cleanup",
                    new_callable=AsyncMock,
                ),
                patch(
                    "applerum.engine.inference._acquire_inference_lock",
                    new_callable=AsyncMock,
                ),
                patch(
                    "applerum.engine.inference.async_mlx_stream",
                    return_value=mock_stream,
                ),
                patch("applerum.engine.inference.parse_keep_alive", return_value=300),
            ):
                mock_settings.memory_limit_fraction = 0.5
                mock_settings.prompt_cache = False
                mock_settings.default_keep_alive = "5m"
                mock_settings.inference_timeout = None
                mock_settings.sync_mode = "full"

                gen = _inf_mod._stream_completion(
                    mock_lm, list(range(22000)), 512, {}, stats
                )
                # The adversarial setup leaves ~1.9 GB of KV headroom: only the
                # capped estimate fits. Must not raise MemoryError.
                chunks = []
                async for chunk in gen:
                    chunks.append(chunk)
        finally:
            if _inference_lock.locked():
                _inference_lock.release()

    @pytest.mark.asyncio
    async def test_horizon_without_eviction_still_rejected(self, mock_lm):
        """Same numbers without kv_eviction (its own failure mode kept green):
        the unbounded fp16 cache is charged the full horizon → MemoryError."""
        mock_lm.model.args = self._eviction_args()
        mock_lm.kv_cache_quant = None
        mock_lm.kv_eviction = None
        stats = TimingStats()

        await _inference_lock.acquire()
        try:
            with (
                patch(
                    "applerum.utils.memory.get_system_memory_bytes",
                    return_value=24 * 1024**3,
                ),
                patch(
                    "applerum.utils.memory.get_metal_memory",
                    return_value=10.5 * 1024**3,
                ),
                patch("applerum.engine.inference.settings") as mock_settings,
                patch("applerum.engine.inference.mx"),
                patch("applerum.engine.inference._safe_sync"),
                patch(
                    "applerum.engine.inference._await_deferred_cleanup",
                    new_callable=AsyncMock,
                ),
                patch(
                    "applerum.engine.inference._acquire_inference_lock",
                    new_callable=AsyncMock,
                ),
            ):
                mock_settings.memory_limit_fraction = 0.5
                mock_settings.prompt_cache = False
                mock_settings.inference_timeout = None
                mock_settings.sync_mode = "full"

                gen = _inf_mod._stream_completion(
                    mock_lm, list(range(22000)), 512, {}, stats
                )
                with pytest.raises(MemoryError, match="prompt too long"):
                    async for _ in gen:
                        pass
        finally:
            if _inference_lock.locked():
                _inference_lock.release()

    @pytest.mark.asyncio
    async def test_speculative_model_stays_charged_on_horizon(self, mock_lm):
        """Speculative models never receive the bounded cache, so their
        preflight keeps the full-horizon charge (the safe direction)."""
        mock_lm.model.args = self._eviction_args()
        mock_lm.kv_cache_quant = None
        mock_lm.kv_eviction = "4:512"
        mock_lm.kv_eviction_effective = True
        mock_lm.speculative_decoder = object()
        stats = TimingStats()

        await _inference_lock.acquire()
        try:
            with (
                patch(
                    "applerum.utils.memory.get_system_memory_bytes",
                    return_value=24 * 1024**3,
                ),
                patch(
                    "applerum.utils.memory.get_metal_memory",
                    return_value=10.5 * 1024**3,
                ),
                patch("applerum.engine.inference.settings") as mock_settings,
                patch("applerum.engine.inference.mx"),
                patch("applerum.engine.inference._safe_sync"),
                patch(
                    "applerum.engine.inference._await_deferred_cleanup",
                    new_callable=AsyncMock,
                ),
                patch(
                    "applerum.engine.inference._acquire_inference_lock",
                    new_callable=AsyncMock,
                ),
            ):
                mock_settings.memory_limit_fraction = 0.5
                mock_settings.prompt_cache = False
                mock_settings.inference_timeout = None
                mock_settings.sync_mode = "full"

                gen = _inf_mod._stream_completion(
                    mock_lm, list(range(22000)), 512, {}, stats
                )
                with pytest.raises(MemoryError, match="prompt too long"):
                    async for _ in gen:
                        pass
        finally:
            if _inference_lock.locked():
                _inference_lock.release()

    @staticmethod
    def _tight_memory_patches():
        """24 GB system / 12 GB limit with 10.5 GB resident: the uncapped
        horizon estimate (22000+512 tokens ≈ 1.9 GB) breaches it, the capped
        estimate (sink+window+chunk ≈ 0.2 GB) fits."""
        return (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch(
                "applerum.utils.memory.get_metal_memory",
                return_value=10.5 * 1024**3,
            ),
        )

    def _eviction_lm(self, mock_lm):
        mock_lm.model.args = self._eviction_args()
        mock_lm.kv_cache_quant = None
        mock_lm.kv_eviction = "4:512"
        mock_lm.kv_eviction_effective = True  # layout probe memo (text model)
        return mock_lm

    @pytest.mark.asyncio
    async def test_preflight_cap_follows_request_level_will_speculate(self, mock_lm):
        """#755 review round 2: the preflight must judge the *request*, not
        the model. A speculative model on a grammar/media request (for which
        the dispatch keeps plain decoding and ``_attach_kv_cache`` installs
        the bounded cache) is estimated via the cap and admitted — previously
        it was charged the full horizon and 503'd after the surface had
        already waived the window check for exactly this case."""
        from applerum.engine.inference import _kv_cache_preflight_check

        lm = self._eviction_lm(mock_lm)
        gen_kwargs: dict = {}
        p1, p2 = self._tight_memory_patches()
        with p1, p2:
            with (
                patch("applerum.engine.inference.settings") as mock_settings,
                patch("applerum.engine.inference.mx"),
                patch("applerum.engine.inference._safe_sync"),
            ):
                mock_settings.memory_limit_fraction = 0.5
                mock_settings.prompt_cache = False
                # Round trip 1: will_speculate=False reproduces the request the
                # surface decided to keep plain (grammar active / media) —
                # bounded cache governs, admission rides the cap.
                result = await _kv_cache_preflight_check(
                    lm,
                    list(range(22000)),
                    512,
                    gen_kwargs,
                    cache_read_tokens=0,
                    cache_creation_tokens=0,
                    full_prompt_tokens=None,
                    cache_id="",
                    will_speculate=False,
                )
                assert result.prompt == list(range(22000))  # unchanged
                assert "prompt_cache" not in gen_kwargs  # nothing dropped

                # Round trip 2: will_speculate=True on the same model (a true
                # speculative request, unbounded generation) keeps the
                # conservative full-horizon rejection.
                mock_settings.memory_limit_fraction = 0.5
                mock_settings.prompt_cache = False
                with pytest.raises(MemoryError, match="prompt too long"):
                    await _kv_cache_preflight_check(
                        self._eviction_lm(mock_lm),
                        list(range(22000)),
                        512,
                        {},
                        cache_read_tokens=0,
                        cache_creation_tokens=0,
                        full_prompt_tokens=None,
                        cache_id="",
                        will_speculate=True,
                    )


class TestPrefillMemoryCallback:
    """Tests for memory checking during prefill."""

    def test_prefill_callback_returns_false_on_memory_exceeded(self):
        """The prefill progress callback should return False when memory exceeds limit."""
        from applerum.utils.streaming import _make_prefill_progress

        cancel_event = MagicMock()
        cancel_event.is_set.return_value = False

        # memory_limit = 12GB, current memory at 13GB → over limit
        mock_mx = MagicMock()
        mock_mx.get_active_memory.return_value = 10 * 1024**3
        mock_mx.get_cache_memory.return_value = 3 * 1024**3

        callback = _make_prefill_progress(
            cancel_event, memory_limit=12 * 1024**3, mx_module=mock_mx
        )
        # At 50% progress, should check memory and return False
        result = callback(0.5)
        assert result is False

    def test_prefill_callback_returns_true_when_memory_ok(self):
        """The prefill progress callback should return True when memory is fine."""
        from applerum.utils.streaming import _make_prefill_progress

        cancel_event = MagicMock()
        cancel_event.is_set.return_value = False

        mock_mx = MagicMock()
        mock_mx.get_active_memory.return_value = 5 * 1024**3
        mock_mx.get_cache_memory.return_value = 1 * 1024**3

        callback = _make_prefill_progress(
            cancel_event, memory_limit=12 * 1024**3, mx_module=mock_mx
        )
        result = callback(0.5)
        assert result is True

    def test_prefill_callback_respects_cancel_event(self):
        """Cancel event should still take priority."""
        from applerum.utils.streaming import _make_prefill_progress

        cancel_event = MagicMock()
        cancel_event.is_set.return_value = True

        callback = _make_prefill_progress(cancel_event, memory_limit=12 * 1024**3)
        result = callback(0.5)
        assert result is False

    def test_prefill_callback_no_limit(self):
        """With no memory limit, should only check cancel event."""
        from applerum.utils.streaming import _make_prefill_progress

        cancel_event = MagicMock()
        cancel_event.is_set.return_value = False

        callback = _make_prefill_progress(cancel_event, memory_limit=0)
        result = callback(0.5)
        assert result is True


class TestSetupPromptCache:
    """Tests for the extracted _setup_prompt_cache helper."""

    @pytest.fixture
    def mock_lm(self):
        lm = MagicMock()
        lm.is_vlm = False
        lm.kv_cache_quant = None
        lm.kv_eviction = None
        lm.model = MagicMock()
        lm.prompt_cache_store = MagicMock()
        lm.prompt_cache_store.async_get = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_set = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_evict_all_to_disk = AsyncMock()
        # Radix lookup must return None (no sibling found) for generic cache-miss
        # tests — the full MagicMock store would otherwise return a truthy
        # MagicMock that fails the 3-tuple unpack in _setup_prompt_cache.
        lm.prompt_cache_store.find_by_prefix = MagicMock(return_value=None)
        return lm

    @pytest.mark.asyncio
    async def test_cache_disabled_returns_defaults(self, mock_lm):
        """When prompt_tokens is None, returns default result."""
        from applerum.engine.inference import _setup_prompt_cache

        gen_kwargs = {}
        result = await _setup_prompt_cache(
            mock_lm, "hello", gen_kwargs, prompt_tokens=None, cache_id="test"
        )
        assert result.cache_read_tokens == 0
        assert result.cache_creation_tokens == 0
        assert result.full_prompt_tokens is None
        assert result.cache_setup_done is False
        assert result.prompt == "hello"
        assert "prompt_cache" not in gen_kwargs

    @pytest.mark.asyncio
    async def test_cache_miss_creates_fresh(self, mock_lm):
        """Cache miss creates a fresh cache and sets cache_creation_tokens."""
        from applerum.engine.inference import _setup_prompt_cache

        mock_cache = MagicMock()
        gen_kwargs = {}
        prompt_tokens = [1, 2, 3, 4, 5]

        with (
            patch(
                "applerum.engine.inference.make_prompt_cache", return_value=mock_cache
            ),
            patch("applerum.utils.memory.is_memory_pressure_high", return_value=False),
            patch("applerum.engine.inference._find_common_prefix", return_value=0),
            patch(
                "applerum.engine.inference._get_model_for_cache",
                return_value=MagicMock(),
            ),
        ):
            result = await _setup_prompt_cache(
                mock_lm,
                "hello",
                gen_kwargs,
                prompt_tokens=prompt_tokens,
                cache_id="test",
            )

        assert result.cache_setup_done is True
        assert result.cache_creation_tokens == 5
        assert result.cache_read_tokens == 0
        assert result.prompt == prompt_tokens
        assert gen_kwargs["prompt_cache"] is mock_cache

    @pytest.mark.asyncio
    async def test_cache_hit_sets_read_tokens(self, mock_lm):
        """Cache hit with prefix match sets cache_read_tokens and mutates gen_kwargs."""
        from applerum.engine.inference import _setup_prompt_cache
        from applerum.engine.model_manager import CachedPromptState

        cached_state = CachedPromptState(tokens=[1, 2, 3], cache=MagicMock())
        mock_lm.prompt_cache_store.async_get = AsyncMock(return_value=cached_state)

        gen_kwargs = {}
        prompt_tokens = [1, 2, 3, 4, 5]

        with (
            patch("applerum.utils.memory.is_memory_pressure_high", return_value=False),
            patch("applerum.engine.inference._find_common_prefix", return_value=3),
            patch("applerum.engine.inference.trim_prompt_cache"),
        ):
            result = await _setup_prompt_cache(
                mock_lm,
                "hello",
                gen_kwargs,
                prompt_tokens=prompt_tokens,
                cache_id="test",
            )

        assert result.cache_setup_done is True
        # suffix_start = min(prefix_len=3, len(prompt_tokens)-1=4) = 3
        assert result.cache_read_tokens == 3
        assert result.cache_creation_tokens == 2  # suffix tokens [4, 5]
        assert "prompt_cache" in gen_kwargs
        mock_lm.prompt_cache_store.remove.assert_called_with("test")

    @pytest.mark.asyncio
    async def test_memory_pressure_evicts_caches(self, mock_lm):
        """High memory pressure triggers evict_all_to_disk."""
        from applerum.engine.inference import _setup_prompt_cache

        gen_kwargs = {}
        prompt_tokens = [1, 2, 3]

        with (
            patch("applerum.utils.memory.is_memory_pressure_high", return_value=True),
            patch("applerum.engine.inference._safe_sync"),
            patch("applerum.engine.inference.mx"),
        ):
            result = await _setup_prompt_cache(
                mock_lm,
                "hello",
                gen_kwargs,
                prompt_tokens=prompt_tokens,
                cache_id="test",
            )

        mock_lm.prompt_cache_store.async_evict_all_to_disk.assert_awaited_once()
        # After eviction, memory still high → no cache setup
        assert result.cache_setup_done is False

    @pytest.mark.asyncio
    async def test_vlm_prompt_set_to_tokens(self, mock_lm):
        """VLM path sets result.prompt to token list (same as text models).

        The old input_ids workaround was removed (#429) because it dropped
        images.  Task 6 will redirect VLMs away from _setup_prompt_cache
        entirely; until then the cache-miss branch sets prompt = prompt_tokens.
        """
        from applerum.engine.inference import _setup_prompt_cache

        mock_lm.is_vlm = True
        mock_cache = MagicMock()
        gen_kwargs = {}
        prompt_tokens = [1, 2, 3]

        with (
            patch(
                "applerum.engine.inference.make_prompt_cache", return_value=mock_cache
            ),
            patch("applerum.utils.memory.is_memory_pressure_high", return_value=False),
            patch("applerum.engine.inference._find_common_prefix", return_value=0),
            patch(
                "applerum.engine.inference._get_model_for_cache",
                return_value=MagicMock(),
            ),
        ):
            result = await _setup_prompt_cache(
                mock_lm,
                "hello",
                gen_kwargs,
                prompt_tokens=prompt_tokens,
                cache_id="test",
            )

        assert "input_ids" not in gen_kwargs
        assert result.prompt == prompt_tokens  # tokens propagated like text models


class TestKvCachePreflightCheckHelper:
    """Tests for the extracted _kv_cache_preflight_check helper."""

    @pytest.fixture
    def mock_lm(self):
        lm = MagicMock()
        lm.is_vlm = False
        lm.kv_cache_quant = None
        lm.kv_eviction = None
        lm.model = MagicMock()
        lm.text_tokenizer = MagicMock()
        lm.prompt_cache_store = MagicMock()
        lm.prompt_cache_store.async_set = AsyncMock(return_value=None)
        lm.prompt_cache_store.async_evict_all_to_disk = AsyncMock()
        return lm

    @pytest.mark.asyncio
    async def test_allows_when_fits(self, mock_lm):
        from applerum.engine.inference import _kv_cache_preflight_check

        gen_kwargs = {}
        with (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch(
                "applerum.utils.memory.get_metal_memory",
                return_value=5 * 1024**3,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.estimate_kv_cache_bytes",
                return_value=1 * 1024**3,
            ),
        ):
            mock_settings.memory_limit_fraction = 0.5
            result = await _kv_cache_preflight_check(
                mock_lm,
                [1, 2, 3],
                100,
                gen_kwargs,
                cache_read_tokens=0,
                cache_creation_tokens=3,
                full_prompt_tokens=None,
                cache_id="test",
                will_speculate=False,
            )

        assert result.memory_limit == 12 * 1024**3
        assert result.prompt == [1, 2, 3]  # unchanged

    @pytest.mark.asyncio
    async def test_rejects_when_exceeds_memory(self, mock_lm):
        from applerum.engine.inference import _kv_cache_preflight_check

        gen_kwargs = {}
        with (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch(
                "applerum.utils.memory.get_metal_memory",
                return_value=10 * 1024**3,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.estimate_kv_cache_bytes",
                return_value=3 * 1024**3,
            ),
            patch("applerum.engine.inference._safe_sync"),
            patch("applerum.engine.inference.mx"),
        ):
            mock_settings.memory_limit_fraction = 0.5
            with pytest.raises(MemoryError, match="prompt too long"):
                await _kv_cache_preflight_check(
                    mock_lm,
                    [1, 2, 3],
                    100,
                    gen_kwargs,
                    cache_read_tokens=0,
                    cache_creation_tokens=3,
                    full_prompt_tokens=None,
                    cache_id="test",
                    will_speculate=False,
                )

    @pytest.mark.asyncio
    async def test_skips_when_zero_prefill(self, mock_lm):
        from applerum.engine.inference import _kv_cache_preflight_check

        gen_kwargs = {}
        with (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.memory_limit_fraction = 0.5
            result = await _kv_cache_preflight_check(
                mock_lm,
                "hello",
                100,
                gen_kwargs,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                full_prompt_tokens=None,
                cache_id="test",
                will_speculate=False,
            )

        # cache_creation_tokens=0 and no tokenizable prompt → num_prefill_tokens=0 → skip check
        assert result.memory_limit == 12 * 1024**3

    @pytest.mark.asyncio
    async def test_handles_estimation_error(self, mock_lm):
        from applerum.engine.inference import _kv_cache_preflight_check

        gen_kwargs = {}
        with (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.estimate_kv_cache_bytes",
                side_effect=ValueError("bad model"),
            ),
        ):
            mock_settings.memory_limit_fraction = 0.5
            # Should not raise — estimation error is caught and logged
            result = await _kv_cache_preflight_check(
                mock_lm,
                [1, 2, 3],
                100,
                gen_kwargs,
                cache_read_tokens=0,
                cache_creation_tokens=3,
                full_prompt_tokens=None,
                cache_id="test",
                will_speculate=False,
            )

        assert result.memory_limit > 0

    @pytest.mark.asyncio
    async def test_does_not_re_store_cache_for_non_persistable_model(self, mock_lm):
        """Issue #284: under memory pressure the preflight check temporarily
        re-stores the working cache so ``async_evict_all_to_disk`` can flush
        it.  For non-persistable models this would re-introduce the
        cross-request reuse path the persistence guard exists to prevent —
        the disk-stored cache would be picked up on the next request and
        crash mlx-lm.  Skip the re-store; eviction still runs to flush
        other in-memory entries."""
        from applerum.engine.inference import _kv_cache_preflight_check

        mock_lm.supports_cache_persistence = False
        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        with (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch(
                "applerum.utils.memory.get_metal_memory",
                return_value=10 * 1024**3,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.estimate_kv_cache_bytes",
                return_value=3 * 1024**3,
            ),
            patch("applerum.engine.inference._safe_sync"),
            patch("applerum.engine.inference.mx"),
        ):
            mock_settings.memory_limit_fraction = 0.5
            with pytest.raises(MemoryError, match="prompt too long"):
                await _kv_cache_preflight_check(
                    mock_lm,
                    [1, 2, 3],
                    100,
                    gen_kwargs,
                    cache_read_tokens=2,
                    cache_creation_tokens=1,
                    full_prompt_tokens=[1, 2, 3],
                    cache_id="test",
                    will_speculate=False,
                )

        # The non-persistable cache must NOT be re-stored, even though
        # had_cache=True and full_prompt_tokens is provided.  Eviction
        # still runs so other in-memory entries are flushed.
        mock_lm.prompt_cache_store.async_set.assert_not_awaited()
        mock_lm.prompt_cache_store.async_evict_all_to_disk.assert_awaited_once()
        # Defensive: remove(cache_id) is called on the OOM path even
        # though clear_disk() at load time should have wiped any pre-PR
        # stale entry already.  Belt-and-suspenders against a stale
        # entry created mid-session (e.g. probe ran before persistence
        # was correctly classified, or a future code path that bypasses
        # _setup_prompt_cache reaches this branch).
        mock_lm.prompt_cache_store.remove.assert_called_once_with("test")

    @staticmethod
    def _pressure_then_fits():
        """Patches: first estimate over the limit, re-estimate under it."""
        return (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch(
                "applerum.utils.memory.get_metal_memory",
                return_value=10 * 1024**3,
            ),
            patch(
                "applerum.engine.inference.estimate_kv_cache_bytes",
                side_effect=[3 * 1024**3, 1 * 1024**3],
            ),
            patch("applerum.engine.inference._safe_sync"),
            patch("applerum.engine.inference.mx"),
        )

    @pytest.mark.asyncio
    async def test_cold_checkpoint_drop_restores_full_prompt(self, mock_lm):
        """#761 item 2: a checkpoint cold start hands back a one-token suffix
        with ``cache_read_tokens == 0`` and defers the prefill. When pressure
        pops the cache, the full prompt must be restored (else decode starts
        from one token on a fresh cache) and the deferred prefill flagged for
        dropping (it would fill the orphaned cache)."""
        from applerum.engine.inference import _kv_cache_preflight_check

        mock_lm.supports_cache_persistence = True
        gen_kwargs = {"prompt_cache": MagicMock()}
        p1, p2, p3, p4, p5 = self._pressure_then_fits()
        with (
            p1,
            p2,
            p3,
            p4,
            p5,
            patch("applerum.engine.inference.settings") as mock_settings,
        ):
            mock_settings.memory_limit_fraction = 0.5
            result = await _kv_cache_preflight_check(
                mock_lm,
                [5],
                100,
                gen_kwargs,
                cache_read_tokens=0,
                cache_creation_tokens=5,
                full_prompt_tokens=[1, 2, 3, 4, 5],
                cache_id="test",
                has_deferred_prefill=True,
                will_speculate=False,
            )

        assert "prompt_cache" not in gen_kwargs
        assert result.prompt == [1, 2, 3, 4, 5]
        assert result.cache_dropped is True
        # The working cache is not yet filled to its key (the prefill/trim
        # was deferred), so it must not be re-stored under that key.
        mock_lm.prompt_cache_store.async_set.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_drop_flag_when_cache_kept(self, mock_lm):
        from applerum.engine.inference import _kv_cache_preflight_check

        gen_kwargs = {"prompt_cache": MagicMock()}
        with (
            patch(
                "applerum.utils.memory.get_system_memory_bytes",
                return_value=24 * 1024**3,
            ),
            patch(
                "applerum.utils.memory.get_metal_memory",
                return_value=1 * 1024**3,
            ),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.estimate_kv_cache_bytes",
                return_value=1 * 1024**3,
            ),
        ):
            mock_settings.memory_limit_fraction = 0.5
            result = await _kv_cache_preflight_check(
                mock_lm,
                [5],
                100,
                gen_kwargs,
                cache_read_tokens=0,
                cache_creation_tokens=5,
                full_prompt_tokens=[1, 2, 3, 4, 5],
                cache_id="test",
                has_deferred_prefill=True,
                will_speculate=False,
            )

        assert result.cache_dropped is False
        assert result.prompt == [5]


class TestStorePromptCacheAfterGeneration:
    """Tests for the extracted _store_prompt_cache_after_generation helper."""

    @pytest.fixture
    def mock_lm(self):
        lm = MagicMock()
        lm.prompt_cache_store = MagicMock()
        lm.prompt_cache_store.async_set = AsyncMock(return_value=None)
        # Ensure the checkpoint-path gate (Task 4.3) is disabled for these
        # tests, which exercise the normal flat-cache storage path.
        lm.uses_checkpoint_persistence = False
        return lm

    @pytest.mark.asyncio
    async def test_noop_when_no_cache(self, mock_lm):
        from applerum.engine.inference import _store_prompt_cache_after_generation

        gen_kwargs = {}  # no prompt_cache key
        await _store_prompt_cache_after_generation(
            mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 2, "test"
        )
        mock_lm.prompt_cache_store.async_set.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_noop_when_no_full_prompt_tokens(self, mock_lm):
        from applerum.engine.inference import _store_prompt_cache_after_generation

        gen_kwargs = {"prompt_cache": MagicMock()}
        await _store_prompt_cache_after_generation(
            mock_lm, gen_kwargs, None, [4, 5], 2, "test"
        )
        mock_lm.prompt_cache_store.async_set.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_stores_without_trimming(self, mock_lm):
        from applerum.engine.inference import _store_prompt_cache_after_generation

        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        with patch("applerum.engine.inference.settings") as mock_settings:
            mock_settings.prompt_cache_max_tokens = None
            mock_settings.memory_limit_fraction = 0.9
            await _store_prompt_cache_after_generation(
                mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 2, "test"
            )

        mock_lm.prompt_cache_store.async_set.assert_awaited_once()
        call_args = mock_lm.prompt_cache_store.async_set.call_args
        assert call_args[0][0] == "test"
        stored = call_args[0][1]
        assert stored.tokens == [1, 2, 3, 4, 5]

    @pytest.mark.asyncio
    async def test_trims_when_over_max(self, mock_lm):
        from applerum.engine.inference import _store_prompt_cache_after_generation

        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        # trim_prompt_cache must return the amount it was asked to trim
        # so that the trimmed != trim_amount check passes.
        # prompt=3 + eval=2 = 5 total > max 4 → trim_amount = 1
        with (
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                side_effect=lambda _cache, amount: amount,
            ),
        ):
            mock_settings.prompt_cache_max_tokens = 4
            mock_settings.memory_limit_fraction = 0.9
            await _store_prompt_cache_after_generation(
                mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 2, "test"
            )

        mock_lm.prompt_cache_store.async_set.assert_awaited_once()
        call_args = mock_lm.prompt_cache_store.async_set.call_args
        stored = call_args[0][1]
        assert len(stored.tokens) == 4

    @pytest.mark.asyncio
    async def test_trim_failure_invalidates(self, mock_lm):
        from applerum.engine.inference import _store_prompt_cache_after_generation

        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        with (
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.trim_prompt_cache",
                side_effect=RuntimeError("trim broke"),
            ),
            patch("applerum.engine.inference.mx"),
        ):
            mock_settings.prompt_cache_max_tokens = 4
            mock_settings.memory_limit_fraction = 0.9
            await _store_prompt_cache_after_generation(
                mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 2, "test"
            )

        # Cache should be invalidated (removed) on trim failure
        mock_lm.prompt_cache_store.remove.assert_called_with("test")
        mock_lm.prompt_cache_store.async_set.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_non_trimmable_stores_without_trim(self, mock_lm):
        """When supports_cache_trim=False and total > max, store as-is."""
        from applerum.engine.inference import _store_prompt_cache_after_generation

        mock_lm.supports_cache_trim = False
        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        with patch("applerum.engine.inference.settings") as mock_settings:
            mock_settings.prompt_cache_max_tokens = 4
            mock_settings.memory_limit_fraction = 0.9
            await _store_prompt_cache_after_generation(
                mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 2, "test"
            )

        # Cache stored as-is (3 prompt + 2 gen = 5, exceeding limit of 4)
        mock_lm.prompt_cache_store.async_set.assert_awaited_once()
        call_args = mock_lm.prompt_cache_store.async_set.call_args
        assert call_args[0][0] == "test"
        stored = call_args[0][1]
        assert stored.tokens == [1, 2, 3, 4, 5]

    @pytest.mark.asyncio
    async def test_non_trimmable_misaligned_eval_count(self, mock_lm):
        """When supports_cache_trim=False and eval_count != len(generated_tokens),
        skip storage entirely — stale generation entries in the ring buffer
        can't be trimmed out and would corrupt the next turn."""
        from applerum.engine.inference import _store_prompt_cache_after_generation

        mock_lm.supports_cache_trim = False
        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        # eval_count=7 != len(generated_tokens)=2: None-ID tokens produced
        with patch("applerum.engine.inference.settings") as mock_settings:
            mock_settings.prompt_cache_max_tokens = 4
            mock_settings.memory_limit_fraction = 0.9
            await _store_prompt_cache_after_generation(
                mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 7, "test"
            )

        # Cache must NOT be stored — stale ring-buffer entries would be unsafe.
        # The previous entry from a prior turn must be cleaned up since the
        # mutable ring buffer was shared and is now corrupted.
        mock_lm.prompt_cache_store.async_set.assert_not_awaited()
        mock_lm.prompt_cache_store.remove.assert_called_once_with("test")

    @pytest.mark.asyncio
    async def test_non_trimmable_within_limit_stores_as_is(self, mock_lm):
        """When supports_cache_trim=False and total <= max, store without trimming."""
        from applerum.engine.inference import _store_prompt_cache_after_generation

        mock_lm.supports_cache_trim = False
        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        with patch("applerum.engine.inference.settings") as mock_settings:
            mock_settings.prompt_cache_max_tokens = 32768  # well above 5
            mock_settings.memory_limit_fraction = 0.9
            await _store_prompt_cache_after_generation(
                mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 2, "test"
            )

        mock_lm.prompt_cache_store.async_set.assert_awaited_once()
        call_args = mock_lm.prompt_cache_store.async_set.call_args
        assert call_args[0][0] == "test"
        stored = call_args[0][1]
        assert stored.tokens == [1, 2, 3, 4, 5]

    @pytest.mark.asyncio
    async def test_lookup_skipped_for_non_persistable_model(self, mock_manager):
        """Issue #284: at request time, models with
        supports_cache_persistence=False must not load any prior cache
        (even from disk).  Pre-PR applerum may have left ArraysCache state on
        disk; loading it would crash the next prefill.  Skip the lookup
        and remove any stale entry so it doesn't survive process restart.
        """
        from applerum.engine.inference import _setup_prompt_cache
        from applerum.engine.model_manager import CachedPromptState

        lm = mock_manager._loaded["qwen3:latest"]
        lm.supports_cache_persistence = False
        # Stash a stale entry that mimics pre-PR storage.
        stale_cache = [MagicMock()]
        lm.prompt_cache_store.set(
            "stale-key",
            CachedPromptState(tokens=[1, 2, 3], cache=stale_cache),
        )
        # Spy on async_get to confirm it isn't called.
        from unittest.mock import AsyncMock as _AsyncMock

        lm.prompt_cache_store.async_get = _AsyncMock(
            side_effect=AssertionError("async_get must not be called")
        )

        gen_kwargs: dict = {}
        with patch("applerum.engine.inference.settings") as mock_settings:
            mock_settings.prompt_cache = True
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.memory_limit_fraction = 0.9
            await _setup_prompt_cache(
                lm,
                "the prompt",
                gen_kwargs,
                prompt_tokens=[1, 2, 3, 4, 5],
                cache_id="stale-key",
            )

        # Stale entry must be removed so it doesn't survive a restart.
        assert lm.prompt_cache_store.peek("stale-key") is None

    @pytest.mark.asyncio
    async def test_skips_storage_when_cache_not_persistable(self, mock_lm):
        """Issue #284: hybrid SSM-style models (Qwen3.5/Qwen3-Next, ArraysCache
        layers) cannot have their cache safely persisted across requests —
        cross-request reuse crashes mlx-lm with a GPU stream error.

        When supports_cache_persistence=False, skip storage entirely.
        Within-request cache reuse during generation continues to work
        normally.  No remove() call: _setup_prompt_cache already removed
        any stale entry at request setup time and we never stored
        anything between then and now.
        """
        from applerum.engine.inference import _store_prompt_cache_after_generation

        # supports_cache_trim is irrelevant: the persistence guard returns
        # before the trim branch is reached.
        mock_lm.supports_cache_persistence = False
        cache = MagicMock()
        gen_kwargs = {"prompt_cache": cache}
        with patch("applerum.engine.inference.settings") as mock_settings:
            mock_settings.prompt_cache_max_tokens = 32768
            mock_settings.memory_limit_fraction = 0.9
            await _store_prompt_cache_after_generation(
                mock_lm, gen_kwargs, [1, 2, 3], [4, 5], 2, "test"
            )

        mock_lm.prompt_cache_store.async_set.assert_not_awaited()
        mock_lm.prompt_cache_store.remove.assert_not_called()


class TestInferenceTimeout:
    @pytest.mark.asyncio
    async def test_streaming_stops_after_inference_timeout(self, mock_manager):
        """Streaming generation should stop and return done_reason=timeout."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.inference_timeout = 0.1  # 100ms timeout

        mock_mx = MagicMock()

        # Create a slow token stream: each token takes 60ms
        tokens = [
            StreamToken(
                text=f"tok{i}",
                token=i,
                prompt_tokens=5,
                generation_tokens=i + 1,
                prompt_tps=100.0,
                generation_tps=50.0,
            )
            for i in range(20)  # would take 1.2s total, well past 100ms
        ]

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None

        token_iter = iter(tokens)

        async def anext_impl():
            await asyncio.sleep(0.06)  # 60ms per token
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        with patch("applerum.engine.inference.mx", mock_mx):
            with patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ):
                gen = await generate_completion(
                    mock_manager,
                    "qwen3",
                    "Hello",
                    stream=True,
                )
                chunks = []
                async for chunk in gen:
                    chunks.append(chunk)

        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert done_chunk.get("done_reason") == "timeout"
        # Should have produced some tokens but not all 20
        text_chunks = [c for c in chunks if not c.get("done")]
        assert 0 < len(text_chunks) < 20

    @pytest.mark.asyncio
    async def test_streaming_no_timeout_when_none(self, mock_manager):
        """No timeout when inference_timeout is None — all tokens produced."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.inference_timeout = None

        mock_mx = MagicMock()

        tokens = [
            StreamToken(
                text=f"tok{i}",
                token=i,
                prompt_tokens=5,
                generation_tokens=i + 1,
                prompt_tps=100.0,
                generation_tps=50.0,
            )
            for i in range(3)
        ]

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None

        token_iter = iter(tokens)

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"
            gen = await generate_completion(
                mock_manager,
                "qwen3",
                "Hello",
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert "done_reason" not in done_chunk
        text_chunks = [c for c in chunks if not c.get("done") and "text" in c]
        assert len(text_chunks) == 3

    @pytest.mark.asyncio
    async def test_global_inference_timeout_used_when_model_none(self, mock_manager):
        """Global settings.inference_timeout is used when model has no override."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.inference_timeout = None  # No per-model override

        mock_mx = MagicMock()

        tokens = [
            StreamToken(
                text=f"tok{i}",
                token=i,
                prompt_tokens=5,
                generation_tokens=i + 1,
                prompt_tps=100.0,
                generation_tps=50.0,
            )
            for i in range(20)
        ]

        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None

        token_iter = iter(tokens)

        async def anext_impl():
            await asyncio.sleep(0.06)
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()

        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = 0.1  # Global 100ms timeout
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"
            gen = await generate_completion(
                mock_manager,
                "qwen3",
                "Hello",
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert done_chunk.get("done_reason") == "timeout"
        text_chunks = [c for c in chunks if not c.get("done")]
        assert 0 < len(text_chunks) < 20


class TestStreamCompletionLockLeakOnSyncFailure:
    """_stream_completion must release the inference lock even if a
    _lock_boundary_sync call raises. Mirrors the _inference_locked lock-leak
    regression tests."""

    def _mock_stream(self, n_tokens: int = 3):
        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None
        tokens = [
            StreamToken(
                text=f"tok{i}",
                token=i,
                prompt_tokens=5,
                generation_tokens=i + 1,
                prompt_tps=100.0,
                generation_tps=50.0,
            )
            for i in range(n_tokens)
        ]
        token_iter = iter(tokens)

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()
        return mock_stream

    @pytest.mark.asyncio
    async def test_lock_released_if_entry_sync_raises(self, mock_manager):
        """If _lock_boundary_sync raises on stream entry, the inference lock
        must not leak."""
        assert not _inference_lock.locked()
        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=self._mock_stream(),
            ),
            patch(
                "applerum.engine.inference._lock_boundary_sync",
                side_effect=ValueError("entry boom"),
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"
            gen = await generate_completion(mock_manager, "qwen3", "Hello", stream=True)
            with pytest.raises(ValueError, match="entry boom"):
                async for _ in gen:
                    pass
        assert not _inference_lock.locked()

    @pytest.mark.asyncio
    async def test_exit_sync_raise_is_suppressed_and_safe_sync_runs(self, mock_manager):
        """If exit _lock_boundary_sync raises during normal cleanup, the
        streaming path must catch it, run _safe_sync() as a fail-safe
        fallback, and release the lock. No exception should propagate
        from a successful stream body."""
        assert not _inference_lock.locked()
        call_count = {"n": 0}

        def side_effect(*_a, **_kw):
            call_count["n"] += 1
            # Let entry sync pass; raise only on exit sync (second call).
            if call_count["n"] >= 2:
                raise ValueError("exit boom")

        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=self._mock_stream(),
            ),
            patch(
                "applerum.engine.inference._lock_boundary_sync", side_effect=side_effect
            ),
            patch("applerum.engine.inference._safe_sync") as mock_safe_sync,
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"
            gen = await generate_completion(mock_manager, "qwen3", "Hello", stream=True)
            # No exception should escape — the exit-sync raise is caught.
            async for _ in gen:
                pass
        assert not _inference_lock.locked()
        # Entry + exit = exactly 2 lock_boundary_sync calls in the success path.
        assert call_count["n"] == 2
        mock_safe_sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_sync_mode_none_skips_lock_boundary_sync(self, mock_manager):
        """With lm.sync_mode='none', the streaming path must not call
        mx.synchronize at either lock-boundary site. Independent of the
        equivalent _inference_locked test because _stream_completion
        manages its own lock entry/exit.
        """
        lm = mock_manager._loaded["qwen3:latest"]
        lm.sync_mode = "none"
        mock_mx = MagicMock()
        with (
            patch("applerum.engine.inference.mx", mock_mx),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream",
                return_value=self._mock_stream(),
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"  # per-model "none" wins over global "full"
            gen = await generate_completion(mock_manager, "qwen3", "Hello", stream=True)
            async for _ in gen:
                pass
        assert not _inference_lock.locked()
        assert mock_mx.synchronize.call_count == 0


class TestConvertToolMessagesToUserText:
    """Folding tool turns into plain text for templates that only support
    user/system/assistant roles (e.g. the minimal Devstral/Mistral template)."""

    def test_no_tool_messages_unchanged(self):
        from applerum.engine.inference import _convert_tool_messages_to_user_text

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        assert _convert_tool_messages_to_user_text(messages) == messages

    def test_tool_result_folded_into_user_message(self):
        from applerum.engine.inference import _convert_tool_messages_to_user_text

        messages = [
            {"role": "user", "content": "weather where I am?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "get_user_location", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"city": "Paris"}'},
        ]
        result = _convert_tool_messages_to_user_text(messages)
        # No tool role survives — only roles the basic template accepts.
        assert all(m["role"] in ("user", "system", "assistant") for m in result)
        # The tool result content surfaces in a user message.
        assert any(m["role"] == "user" and "Paris" in m["content"] for m in result)
        # The assistant turn names the call it made (so the turn isn't empty).
        assert any(
            m["role"] == "assistant" and "get_user_location" in (m.get("content") or "")
            for m in result
        )

    def test_consecutive_tool_results_merged_into_one_user_message(self):
        from applerum.engine.inference import _convert_tool_messages_to_user_text

        messages = [
            {"role": "user", "content": "do things"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "f1", "arguments": {}},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "f2", "arguments": {}},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "r1"},
            {"role": "tool", "tool_call_id": "b", "content": "r2"},
        ]
        result = _convert_tool_messages_to_user_text(messages)
        assert not any(m["role"] == "tool" for m in result)
        user_msgs = [m for m in result if m["role"] == "user"]
        assert any("r1" in m["content"] and "r2" in m["content"] for m in user_msgs)


class TestIsPureRotatingCache:
    """Detection that drives single-chunk prefill for sliding-window models."""

    @staticmethod
    def _layer(name):
        # An object whose type().__name__ == name (matches the detector).
        return type(name, (), {})()

    def test_gpt_oss_like_kv_plus_rotating_is_pure_rotating(self):
        from applerum.engine.kv_budget import _is_pure_rotating_cache

        cache = [
            self._layer(n)
            for n in ["KVCache", "RotatingKVCache", "KVCache", "RotatingKVCache"]
        ]
        assert _is_pure_rotating_cache(cache) is True

    def test_pure_full_attention_is_not(self):
        from applerum.engine.kv_budget import _is_pure_rotating_cache

        assert _is_pure_rotating_cache([self._layer("KVCache")] * 3) is False

    def test_arrays_cache_present_is_not(self):
        # Hybrid SSM (Qwen3.5) — needs the two-chunk drive for GatedDeltaNet.
        from applerum.engine.kv_budget import _is_pure_rotating_cache

        cache = [self._layer("ArraysCache"), self._layer("KVCache")]
        assert _is_pure_rotating_cache(cache) is False

    def test_mixed_rotating_and_arrays_is_not(self):
        # Qwen3-Next: has rotating AND arrays — keep two-chunk for the SSM part.
        from applerum.engine.kv_budget import _is_pure_rotating_cache

        cache = [self._layer("RotatingKVCache"), self._layer("ArraysCache")]
        assert _is_pure_rotating_cache(cache) is False

    def test_empty_is_not(self):
        from applerum.engine.kv_budget import _is_pure_rotating_cache

        assert _is_pure_rotating_cache([]) is False


def _fake_gemma_processor():
    """Processor whose tokenizer renders one <|image|> per image content-part."""

    def fake_apply(messages, **kwargs):
        n = sum(
            1
            for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == "image"
        )
        tool_text = "<|tool>record_metric<tool|>" if kwargs.get("tools") else ""
        return tool_text + ("<|image|>" * n) + "describe"

    tok = MagicMock()
    tok.apply_chat_template = MagicMock(side_effect=fake_apply)
    tok.image_token = "<|image|>"
    processor = MagicMock()
    processor.tokenizer = tok
    return processor, tok


def test_vlm_tools_with_images_injects_markers(caplog):
    processor, tok = _fake_gemma_processor()
    messages = [{"role": "user", "content": "describe"}]
    tools = [{"type": "function", "function": {"name": "record_metric"}}]

    prompt = _apply_chat_template_vlm(
        processor, MagicMock(), messages, ["a.jpg"], tools=tools
    )

    sent = tok.apply_chat_template.call_args[0][0]
    user = [m for m in sent if m["role"] == "user"][-1]
    assert isinstance(user["content"], list)
    assert {"type": "image"} in user["content"]
    assert {"type": "text", "text": "describe"} in user["content"]
    assert prompt.count("<|image|>") == 1
    assert "will be ignored" not in caplog.text


def test_vlm_tools_two_images_inject_two_markers():
    processor, tok = _fake_gemma_processor()
    messages = [{"role": "user", "content": "compare"}]
    tools = [{"type": "function", "function": {"name": "record_metric"}}]

    prompt = _apply_chat_template_vlm(
        processor, MagicMock(), messages, ["a.jpg", "b.jpg"], tools=tools
    )
    assert prompt.count("<|image|>") == 2


def test_vlm_tools_no_images_unchanged():
    processor, tok = _fake_gemma_processor()
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "record_metric"}}]

    _apply_chat_template_vlm(processor, MagicMock(), messages, None, tools=tools)
    sent = tok.apply_chat_template.call_args[0][0]
    user = [m for m in sent if m["role"] == "user"][-1]
    assert user["content"] == "hi"  # still a plain string


def test_vlm_tools_image_count_mismatch_raises():
    """Template that ignores image parts -> placeholder count mismatch -> error."""

    def fake_apply(messages, **kwargs):
        return "<|tool>record_metric<tool|>describe"  # no <|image|> emitted

    tok = MagicMock()
    tok.apply_chat_template = MagicMock(side_effect=fake_apply)
    tok.image_token = "<|image|>"
    processor = MagicMock()
    processor.tokenizer = tok
    messages = [{"role": "user", "content": "describe"}]
    tools = [{"type": "function", "function": {"name": "record_metric"}}]

    with pytest.raises(ValueError, match="image placeholder"):
        _apply_chat_template_vlm(
            processor, MagicMock(), messages, ["a.jpg"], tools=tools
        )


def test_vlm_tools_no_user_message_warns_and_renders_text_only(caplog):
    """No user turn to attach images to -> warn, no markers injected."""

    def fake_apply(messages, **kwargs):
        # Emit a placeholder only if an image part is actually present.
        has_image = any(
            isinstance(m.get("content"), list)
            and any(p.get("type") == "image" for p in m["content"])
            for m in messages
        )
        return "system-only" + ("<|image|>" if has_image else "")

    tok = MagicMock()
    tok.apply_chat_template = MagicMock(side_effect=fake_apply)
    tok.image_token = "<|image|>"
    processor = MagicMock()
    processor.tokenizer = tok
    messages = [{"role": "system", "content": "you are a bot"}]
    tools = [{"type": "function", "function": {"name": "record_metric"}}]

    # No user message means no marker is injected; the count guard then sees 0
    # placeholders for 1 image and raises, after the helper logs its warning.
    with caplog.at_level("WARNING"):
        with pytest.raises(ValueError, match="image placeholder"):
            _apply_chat_template_vlm(
                processor, MagicMock(), messages, ["a.jpg"], tools=tools
            )
    assert "no user message to attach" in caplog.text


def test_extract_audio_collects_from_messages():
    from applerum.engine.inference import _extract_audio

    msgs = [
        {"role": "user", "content": "hi", "audio": ["a.wav"]},
        {"role": "user", "content": "x", "audio": ["b.mp3", "c.flac"]},
        {"role": "user", "content": "no audio"},
    ]
    assert _extract_audio(msgs) == ["a.wav", "b.mp3", "c.flac"]


def test_extract_audio_returns_none_when_absent():
    from applerum.engine.inference import _extract_audio

    assert _extract_audio([{"role": "user", "content": "hi"}]) is None


def test_audio_capable_true_for_vlm_with_feature_extractor():
    from types import SimpleNamespace

    from applerum.engine.inference import _audio_capable

    proc = SimpleNamespace(feature_extractor=object())
    lm = SimpleNamespace(is_vlm=True, tokenizer=proc)
    assert _audio_capable(lm) is True


def test_audio_capable_false_for_vlm_without_feature_extractor():
    from types import SimpleNamespace

    from applerum.engine.inference import _audio_capable

    proc = SimpleNamespace(feature_extractor=None)
    lm = SimpleNamespace(is_vlm=True, tokenizer=proc)
    assert _audio_capable(lm) is False


def test_audio_capable_false_for_text_model():
    from types import SimpleNamespace

    from applerum.engine.inference import _audio_capable

    lm = SimpleNamespace(is_vlm=False, tokenizer=object())
    assert _audio_capable(lm) is False


def test_apply_chat_template_vlm_passes_num_audios(monkeypatch):
    import mlx_vlm

    from applerum.engine import inference as inf

    captured = {}

    def fake_apply(processor, config, messages, num_images=0, num_audios=0, **kw):
        captured["num_images"] = num_images
        captured["num_audios"] = num_audios
        return "PROMPT"

    monkeypatch.setattr(mlx_vlm, "apply_chat_template", fake_apply)

    class _M:
        config = {}

    out = inf._apply_chat_template_vlm(
        processor=object(),
        model=_M(),
        messages=[{"role": "user", "content": "hi"}],
        images=None,
        audio=["a.wav", "b.wav"],
    )
    assert out == "PROMPT"
    assert captured == {"num_images": 0, "num_audios": 2}


def test_apply_chat_template_vlm_rejects_tools_with_audio():
    from applerum.engine import inference as inf

    with pytest.raises(ValueError, match="tools.*audio|audio.*tools"):
        inf._apply_chat_template_vlm(
            processor=object(),
            model=object(),
            messages=[{"role": "user", "content": "hi"}],
            images=None,
            audio=["a.wav"],
            tools=[{"type": "function", "function": {"name": "f"}}],
        )


def test_completion_functions_accept_audio_param():
    import inspect

    from applerum.engine import inference as inf

    for fn in (
        inf._stream_completion,
        inf._full_completion,
        inf._full_completion_inner,
    ):
        assert "audio" in inspect.signature(fn).parameters, fn.__name__


class TestFinishReasonLength:
    """Tests that done_reason='length' is emitted when max_tokens is exhausted."""

    def _make_stream(self, n_tokens: int):
        """Create a mock CancellableStream that yields exactly n_tokens tokens."""
        mock_stream = MagicMock(spec=CancellableStream)
        mock_stream.drain_and_join = AsyncMock()
        mock_stream._thread = None

        tokens = [
            StreamToken(
                text=f"tok{i}",
                token=i,
                prompt_tokens=5,
                generation_tokens=i + 1,
                prompt_tps=100.0,
                generation_tps=50.0,
            )
            for i in range(n_tokens)
        ]
        token_iter = iter(tokens)

        async def anext_impl():
            try:
                return next(token_iter)
            except StopIteration:
                raise StopAsyncIteration

        mock_stream.__aiter__ = lambda self: self
        mock_stream.__anext__ = lambda self: anext_impl()
        return mock_stream

    @pytest.mark.asyncio
    async def test_exclusive_path_emits_length_when_max_tokens_exhausted(
        self, mock_manager
    ):
        """Exclusive path: stream terminates after exactly max_tokens tokens.
        done_chunk must have done_reason=='length'."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.inference_timeout = None

        mock_stream = self._make_stream(3)

        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"
            gen = await generate_completion(
                mock_manager,
                "qwen3",
                "Hello",
                max_tokens=3,
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert done_chunk.get("done_reason") == "length"
        text_chunks = [c for c in chunks if not c.get("done") and "text" in c]
        assert len(text_chunks) == 3

    @pytest.mark.asyncio
    async def test_exclusive_path_stop_hit_reports_matched_sequence(self, mock_manager):
        """#711: a stop-sequence hit on the exclusive streaming path sets
        done_reason='stop' and names the matched sequence in the done chunk."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.inference_timeout = None

        mock_stream = self._make_stream(5)

        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"
            gen = await generate_completion(
                mock_manager,
                "qwen3",
                "Hello",
                options={"stop": ["ZZZ", "tok2"]},
                max_tokens=10,
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert done_chunk.get("done_reason") == "stop"
        assert done_chunk.get("stop_sequence") == "tok2"

    @pytest.mark.asyncio
    async def test_exclusive_path_no_length_on_eos_before_limit(self, mock_manager):
        """Exclusive path: stream ends before max_tokens (EOS). done_reason must
        not be 'length'."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.inference_timeout = None

        mock_stream = self._make_stream(2)

        with (
            patch("applerum.engine.inference.mx"),
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference.async_mlx_stream", return_value=mock_stream
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"
            gen = await generate_completion(
                mock_manager,
                "qwen3",
                "Hello",
                max_tokens=10,
                stream=True,
            )
            chunks = []
            async for chunk in gen:
                chunks.append(chunk)

        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert done_chunk.get("done_reason") != "length"

    @pytest.mark.asyncio
    async def test_batched_path_propagates_length_reason(self, mock_manager):
        """Batched path: a done event with reason='length' from the scheduler
        must produce done_chunk['done_reason']=='length'."""
        import asyncio

        from applerum.engine.inference import _stream_completion_batched
        from applerum.utils.timing import TimingStats

        lm = mock_manager._loaded["qwen3:latest"]
        lm.inference_timeout = None
        lm.inference_queue_timeout = None

        # Build a mock sequence whose out queue delivers:
        # one token event then a done event with reason='length'
        mock_seq = MagicMock()
        mock_seq.note_consumed = MagicMock()
        mock_seq.want_cache = True
        out_queue: asyncio.Queue = asyncio.Queue()

        async def _get():
            return await out_queue.get()

        mock_seq.out = MagicMock()
        mock_seq.out.get = _get

        # Detokenizer mock
        lm.tokenizer.detokenizer = MagicMock()
        lm.tokenizer.detokenizer.add_token = MagicMock()
        lm.tokenizer.detokenizer.last_segment = "hi"
        lm.tokenizer.detokenizer.finalize = MagicMock()

        mock_scheduler = MagicMock()
        mock_scheduler.submit = AsyncMock(return_value=mock_seq)
        mock_scheduler.cancel = MagicMock()

        # Populate the out queue: one token then done with length reason
        await out_queue.put({"type": "token", "token": 42})
        await out_queue.put({"type": "done", "reason": "length"})

        with (
            patch("applerum.engine.inference.settings") as mock_settings,
            patch(
                "applerum.engine.inference._get_batch_scheduler",
                return_value=mock_scheduler,
            ),
            patch("applerum.engine.inference._batched_kv_preflight"),
            patch(
                "applerum.engine.inference.tokenize_for_cache",
                return_value=[1, 2, 3],
            ),
        ):
            mock_settings.inference_queue_timeout = None
            mock_settings.inference_timeout = None
            mock_settings.prompt_cache = False
            mock_settings.memory_limit_fraction = 0.9
            mock_settings.sync_mode = "full"

            stats = TimingStats()
            chunks = []
            async for chunk in _stream_completion_batched(
                lm,
                "Hello",
                max_tokens=5,
                gen_kwargs={},
                stats=stats,
            ):
                chunks.append(chunk)

        done_chunk = chunks[-1]
        assert done_chunk["done"] is True
        assert done_chunk.get("done_reason") == "length"


class TestGenerateChatPositionalSystem:
    """generate_chat folds late system turns only for strict templates (#740)."""

    _MESSAGES = [
        {"role": "user", "content": "u1"},
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "u2"},
    ]

    async def _captured_messages(self, mock_manager, caps):
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = False
        lm.template_caps = caps

        class _Stop(Exception):
            pass

        captured = {}

        def fake_tpl(tok, messages, *a, **k):
            captured["messages"] = messages
            raise _Stop

        with patch(
            "applerum.engine.inference.apply_chat_template_text", side_effect=fake_tpl
        ):
            with pytest.raises(_Stop):
                await generate_chat(
                    mock_manager, "qwen3", list(self._MESSAGES), stream=False
                )
        return captured["messages"]

    @pytest.mark.asyncio
    async def test_strict_template_folds_late_system(self, mock_manager):
        msgs = await self._captured_messages(
            mock_manager, TemplateCaps(rejects_positional_system=True)
        )
        assert [m["role"] for m in msgs] == ["system", "user", "user"]
        assert msgs[0]["content"] == "be terse"

    @pytest.mark.asyncio
    async def test_positional_template_keeps_late_system(self, mock_manager):
        msgs = await self._captured_messages(mock_manager, TemplateCaps())
        assert [m["role"] for m in msgs] == ["user", "system", "user"]


class TestGenerateChatFoldMediaOrder:
    @pytest.mark.asyncio
    async def test_media_extracted_in_folded_order(self, mock_manager):
        """Images on a late system turn move to the front with the fold, so
        the extracted image list must follow the folded message order (#740)."""
        lm = mock_manager._loaded["qwen3:latest"]
        lm.is_vlm = True
        lm.template_caps = TemplateCaps(rejects_positional_system=True)

        class _Stop(Exception):
            pass

        captured = {}

        def fake_vlm(processor, model, messages, images=None, **kwargs):
            captured["images"] = images
            raise _Stop

        with patch(
            "applerum.engine.inference._apply_chat_template_vlm", side_effect=fake_vlm
        ):
            with pytest.raises(_Stop):
                await generate_chat(
                    mock_manager,
                    "qwen3",
                    [
                        {"role": "user", "content": "u1", "images": ["user.png"]},
                        {"role": "system", "content": "s", "images": ["sys.png"]},
                        {"role": "user", "content": "u2"},
                    ],
                    stream=False,
                )
        assert captured["images"] == ["sys.png", "user.png"]
