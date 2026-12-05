from __future__ import annotations

import difflib
import json
import math
import os
import tempfile
import threading
import dataclasses
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

import logging

from pydantic import ValidationError

from applerum.config import FlashMoeConfig, SyncMode, settings
from applerum.schemas.common import SKIP_TOKEN_LIMIT, ModelOptions
from applerum.utils.loop_affinity import assert_loop_thread

SpeculativeStrategy = Literal[
    "classic",
    "dflash",
    "eagle",
    "pld",
    "lookahead",
    "self_speculative",
    "mtp",
    "proxy_tuning",
]
_VALID_SPECULATIVE_STRATEGIES: frozenset[str] = frozenset(
    (
        "classic",
        "dflash",
        "eagle",
        "pld",
        "lookahead",
        "self_speculative",
        "mtp",
        "proxy_tuning",
    )
)
# Strategies that consume target hidden states / run a feature-conditioned
# verify forward and therefore can't compose with flash_moe's per-token expert
# offload. Rejected at load (model_manager) and flagged in the config audit
# (cli). Defined here — the lightweight registry module both consumers import —
# so CLI pre-flight checks don't pull in the heavy model_manager import chain.
_FLASH_MOE_INCOMPATIBLE_STRATEGIES: frozenset[str] = frozenset(
    ("dflash", "eagle", "mtp", "proxy_tuning")
)

logger = logging.getLogger(__name__)


class ModelsConfigError(Exception):
    """Raised when ``models.json`` exists but cannot be read as a JSON object.

    We refuse to silently substitute an empty registry and continue, because
    a subsequent save would overwrite the on-disk file and lose the user's
    config. Callers (CLI entry points, app lifespan) surface this as a
    startup failure so the operator can repair or remove the file.
    """


# Experimental keys that can be overridden per-model.
# Distributed settings are excluded — they affect process startup, not per-model behavior.
PER_MODEL_EXPERIMENTAL_KEYS: frozenset[str] = frozenset(
    {
        # Flash inference — advanced/tuning knobs only. The five
        # primary fields (``flash``, ``flash_sparsity_threshold``,
        # ``flash_min_active_neurons``, ``flash_max_active_neurons``,
        # ``flash_memory_budget_fraction``) were promoted to the top
        # level — see ``PROMOTED_EXPERIMENTAL_KEYS``.
        "flash_window_size",
        "flash_io_threads",
        "flash_cache_budget_neurons",
        "flash_bypass_os_cache",
        "flash_preallocated_buffer",
        # Flash prefetch — tuning/advanced knobs only.  The toggle
        # (``flash_prefetch``) was promoted to the top level — see
        # ``PROMOTED_EXPERIMENTAL_KEYS``.
        "flash_prefetch_confidence_threshold",
        "flash_prefetch_min_neurons",
        "flash_prefetch_max_neurons",
        "flash_prefetch_io_threads",
    }
)


# Keys that were once experimental but have since been promoted out of the
# ``experimental`` block. The dict is kept for forward compatibility (a
# future promotion may rename the key); today every entry maps to itself
# because the keys' names are unchanged — only their location moved.
PROMOTED_EXPERIMENTAL_KEYS: dict[str, str] = {
    "speculative": "speculative",
    "speculative_draft_model": "speculative_draft_model",
    "speculative_tokens": "speculative_tokens",
    "kv_cache_quant": "kv_cache_quant",
    "kv_eviction": "kv_eviction",
    # Flash primary knobs promoted to top-level in Settings/ModelConfig.
    "flash": "flash",
    "flash_sparsity_threshold": "flash_sparsity_threshold",
    "flash_min_active_neurons": "flash_min_active_neurons",
    "flash_max_active_neurons": "flash_max_active_neurons",
    "flash_memory_budget_fraction": "flash_memory_budget_fraction",
    # Flash-MoE promoted to top-level in Settings/ModelConfig.
    "flash_moe": "flash_moe",
    "flash_moe_cache_budget_experts": "flash_moe_cache_budget_experts",
    "flash_moe_io_threads": "flash_moe_io_threads",
    # Flash prefetch toggle + Flash-speculative promoted to top-level.
    "flash_prefetch": "flash_prefetch",
    "flash_speculative": "flash_speculative",
    "flash_speculative_draft_model": "flash_speculative_draft_model",
    "flash_speculative_tokens": "flash_speculative_tokens",
}


# DFlash legacy keys (formerly under ``experimental``) → migration target.
# DFlash is now a strategy of the unified speculative path:
#   - ``dflash`` → set ``speculative=true`` and ``speculative_strategy="dflash"``
#   - ``dflash_draft_model`` → ``speculative_draft_model``
#   - ``dflash_block_size`` → ``speculative_tokens``
DFLASH_LEGACY_KEYS: frozenset[str] = frozenset(
    {"dflash", "dflash_draft_model", "dflash_block_size"}
)


def _validate_experimental_overrides(overrides: dict[str, Any]) -> None:
    """Validate per-model experimental overrides.

    Checks key names against the whitelist, then validates values by
    calling ``resolve_experimental`` with the global defaults as base.
    This uses ``model_dump()`` + ``model_validate()`` on a complete dict
    (all fields present), so pydantic-settings env var resolution cannot
    override any values or produce confusing errors for unrelated fields.
    """
    dflash = set(overrides) & DFLASH_LEGACY_KEYS
    if dflash:
        raise ValueError(
            "DFlash settings have been folded into the unified speculative "
            "path: replace the 'experimental' block keys "
            f"{sorted(repr(k) for k in dflash)} with top-level fields "
            "'speculative=true', 'speculative_strategy=\"dflash\"', "
            "'speculative_draft_model=<hf-path>' (was 'dflash_draft_model'), "
            "and 'speculative_tokens=<N>' (was 'dflash_block_size')."
        )
    promoted = set(overrides) & PROMOTED_EXPERIMENTAL_KEYS.keys()
    if promoted:
        renamed = sorted(k for k in promoted if k != PROMOTED_EXPERIMENTAL_KEYS[k])
        unchanged = sorted(k for k in promoted if k == PROMOTED_EXPERIMENTAL_KEYS[k])
        parts: list[str] = []
        if unchanged:
            parts.append(
                "move " + ", ".join(repr(k) for k in unchanged) + " to the top level"
            )
        if renamed:
            renames = ", ".join(
                f"{k!r} → top-level {PROMOTED_EXPERIMENTAL_KEYS[k]!r}" for k in renamed
            )
            parts.append(f"rename {renames}")
        raise ValueError(
            "These keys have been promoted out of 'experimental': "
            + "; ".join(parts)
            + ". Update the models.json entry accordingly."
        )
    unknown = set(overrides) - PER_MODEL_EXPERIMENTAL_KEYS
    if unknown:
        raise ValueError(
            f"Unknown experimental keys: {sorted(unknown)}. "
            f"Allowed per-model keys: {sorted(PER_MODEL_EXPERIMENTAL_KEYS)}"
        )
    if overrides:
        from applerum.config import experimental as _global, resolve_experimental

        try:
            resolve_experimental(_global, overrides)
        except Exception as e:
            raise ValueError(f"Invalid experimental override: {e}") from e


VALID_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "num_predict",
        "repeat_penalty",
        "repeat_last_n",
        "stop",
        "frequency_penalty",
        "presence_penalty",
    }
)


_OPTION_TYPES: dict[str, type | tuple[type, ...]] = {
    "temperature": (int, float),
    "top_p": (int, float),
    "top_k": int,
    "min_p": (int, float),
    "seed": int,
    "num_predict": int,
    "repeat_penalty": (int, float),
    "repeat_last_n": int,
    "stop": list,
    "frequency_penalty": (int, float),
    "presence_penalty": (int, float),
}


def _validate_options(options: dict) -> None:
    """Validate option keys and value types."""
    unknown = set(options) - VALID_OPTION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown option key(s): {sorted(unknown)}. "
            f"Valid keys: {sorted(VALID_OPTION_KEYS)}"
        )
    for key, value in options.items():
        expected = _OPTION_TYPES.get(key)
        if expected is not None and (
            not isinstance(value, expected) or isinstance(value, bool)
        ):
            raise ValueError(
                f"Option '{key}' must be {expected}, got {type(value).__name__}"
            )
    # Per-model defaults are merged in after request validation, so apply
    # ModelOptions' range checks to the (narrower, whitelisted) keys above —
    # otherwise e.g. ``num_predict: 0`` would bypass them and crash generation
    # (#709). ``max_tokens_limit`` is exempt: it caps client-supplied lengths,
    # not operator config, which may deliberately set a larger default.
    try:
        ModelOptions.model_validate(options, context={SKIP_TOKEN_LIMIT: True})
    except ValidationError as e:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: "
            f"{err['msg'].removeprefix('Value error, ')}"
            for err in e.errors()
        )
        raise ValueError(f"Invalid option value(s): {details}") from None


def _validate_timeout(name: str, value: Any) -> float:
    """Validate a timeout value: must be a positive number, not bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"'{name}' must be a positive number, got {value!r}")
    return float(value)


_VALID_SYNC_MODES: frozenset[str] = frozenset(get_args(SyncMode))

#: Explicit ``"type"`` markers a models.json *model* entry may carry (#723).
#: ``"panel"`` is also a valid ``type`` but is routed to ``PanelConfig`` by the
#: registry before ``ModelConfig.from_entry`` ever sees it.
ModelType = Literal["image"]
_VALID_MODEL_TYPES: frozenset[str] = frozenset(get_args(ModelType))
#: mflux's accepted ``--quantize`` bit widths (``QUANTIZE_CHOICES``).
_VALID_IMAGE_QUANTIZE: frozenset[int] = frozenset({3, 4, 5, 6, 8})


def _validate_sync_mode(value: Any) -> SyncMode:
    if not isinstance(value, str) or value not in _VALID_SYNC_MODES:
        raise ValueError(
            f"'sync_mode' must be one of {sorted(_VALID_SYNC_MODES)}, got {value!r}"
        )
    return value  # type: ignore[return-value]


def _validate_keep_alive(value: str) -> None:
    """Validate keep_alive format at parse time."""
    import re

    v = str(value).strip()
    if v in ("-1", "0"):
        return
    if v.isdigit():
        return  # bare integer seconds, consistent with Ollama API
    if not re.match(r"^\d+(s|m|h)$", v):
        raise ValueError(
            f"Invalid keep_alive format: {value!r}. "
            f"Expected a duration like '5m', '1h', '300s', '0', or '-1'."
        )


_KNOWN_CONFIG_KEYS: frozenset[str] = frozenset()  # set after ModelConfig is defined


class ResolvedFlashConfig(NamedTuple):
    """Resolved Flash primary-knob config for a single model.

    Covers the user-facing knobs promoted out of ``experimental``:
    the five flash-dense fields, the flash-prefetch toggle, and the
    three flash-speculative fields. Advanced tuning fields live in
    ``ExperimentalSettings`` and are passed through separately.

    Distinct from ``applerum.engine.flash.flash_model.FlashConfig`` (the
    low-level runtime dataclass passed to ``FlashModelWrapper``) — the
    two are constructed at different layers and carry different fields.
    """

    enabled: bool
    sparsity_threshold: float
    min_active_neurons: int
    max_active_neurons: int | None
    memory_budget_fraction: float | None
    # Maps to ``FlashConfig.prefetch`` (the runtime dataclass in flash_model.py).
    # The ``flash_`` prefix is dropped here to match that dataclass field name;
    # the ``flash_speculative*`` fields below keep it to avoid confusion with the
    # top-level ``ModelConfig.speculative`` field (which is a different concept).
    prefetch: bool = False
    flash_speculative: bool = False
    flash_speculative_draft_model: str | None = None
    flash_speculative_tokens: int = 4


class SpeculativeConfig(NamedTuple):
    """Resolved speculative decoding config for a single model.

    Returned by ``ModelConfig.resolved_speculative()`` and threaded
    through the model loader. Using a ``NamedTuple`` (rather than a
    bare 3-tuple) keeps positional unpack ergonomics for tests while
    making call-site access self-documenting.
    """

    enabled: bool
    draft_model: str | None
    #: ``None`` means "use the strategy default" — 4 for classic and
    #: self_speculative, the draft model's pre-trained ``block_size``
    #: for DFlash and EAGLE.
    num_tokens: int | None
    strategy: SpeculativeStrategy = "classic"
    #: PLD-only n-gram tuning. ``None`` means "use the global
    #: ``Settings.speculative_pld_*`` value." Threaded through here (not
    #: read directly from settings) so per-model ``models.json``
    #: overrides take effect alongside ``num_tokens``.
    pld_max_ngram: int | None = None
    pld_min_ngram: int | None = None
    pld_lookup_window: int | None = None
    #: Number of layers to skip during self_speculative draft. ``None``
    #: means "use the strategy default" — L//4 at load time.
    layers_skip: int | None = None
    #: Proxy-tuning model paths + steering strength. Populated only when
    #: ``strategy == "proxy_tuning"``; otherwise left at their defaults.
    proxy_expert_model: str | None = None
    proxy_antiexpert_model: str | None = None
    proxy_alpha: float = 1.0


class KnownDraft(NamedTuple):
    """A curated speculative draft for a known target model (#513).

    ``block_size`` carries the validated token/block count for the draft
    (``num_tokens`` for classic, the trained block length for dflash/eagle/mtp);
    ``None`` defers to the strategy/draft default. ``quant`` records the draft's
    validated quantization for the compatibility matrix (informational).
    """

    draft_repo: str
    strategy: SpeculativeStrategy
    block_size: int | None = None
    quant: str | None = None


# Curated "known drafts" map: target ``hf_path`` -> matching speculative draft.
#
# Consulted by ``ModelConfig.resolved_speculative()`` only when neither a
# per-model nor a global draft is configured, so that
# ``APPLERUM_SPECULATIVE=true applerum serve`` on a supported target "just works"
# with no repo ids to memorise. Draft-model precedence is therefore:
#
#     explicit per-model > global env (Settings) > curated map > none
#
# Entries are validated draft repos — primarily the applerum-trained dflash/eagle
# drafts hosted under the project org (#512) — so this map is intentionally
# empty until those repos land; it grows as drafts are validated. A worked
# example of the shape:
#
#     "mlx-community/Qwen3-32B-4bit": KnownDraft(
#         draft_repo="<org>/Qwen3-32B-eagle-draft",
#         strategy="eagle",
#         block_size=4,
#         quant="4bit",
#     ),
#
# Only external-draft strategies belong here (classic/dflash/eagle/mtp); the
# draft-free strategies (pld, self_speculative) never consult the map.
KNOWN_DRAFTS: dict[str, KnownDraft] = {}


def lookup_known_draft(hf_path: str) -> KnownDraft | None:
    """Return the curated draft for ``hf_path``, or ``None`` if unknown."""
    return KNOWN_DRAFTS.get(hf_path)


#: ``reasoning_effort`` values a chat template may accept: gpt-oss takes the
#: middle three, Inkling 2 all of them.
_REASONING_EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass
class ModelConfig:
    """Per-model configuration resolved from models.json."""

    hf_path: str
    experimental: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    #: Per-model keep_alive duration (e.g. "30m"). Only applied on initial
    #: model load; changes to models.json are not picked up while the model
    #: is already loaded — an explicit unload is required.
    keep_alive: str | None = None
    inference_queue_timeout: float | None = None
    inference_timeout: float | None = None
    #: Metal sync behavior at inference lock boundaries: "full" (default),
    #: "minimal" (skip mlx_lm/mlx_vlm generation-stream sync), or "none"
    #: (skip lock-boundary sync entirely). None means use the global
    #: ``settings.sync_mode``.
    sync_mode: SyncMode | None = None
    #: Per-model speculative decoding overrides. ``None`` means inherit the
    #: global ``Settings.speculative*`` value.
    speculative: bool | None = None
    speculative_strategy: SpeculativeStrategy | None = None
    speculative_draft_model: str | None = None
    speculative_tokens: int | None = None
    #: PLD-only per-model overrides; ignored by other strategies.
    speculative_pld_max_ngram: int | None = None
    speculative_pld_min_ngram: int | None = None
    speculative_pld_lookup_window: int | None = None
    speculative_layers_skip: int | None = None
    #: KV cache quantization method and bits (e.g. "turboquant:4").
    #: ``None`` means inherit the global ``Settings.kv_cache_quant`` value.
    kv_cache_quant: str | None = None
    #: StreamingLLM sink+window KV eviction, "<sink>:<window>" (e.g. "4:512").
    #: ``None`` means inherit the global ``Settings.kv_eviction`` value (#505).
    kv_eviction: str | None = None
    #: Weight quantization method, bits, and optional group size
    #: (e.g. "hqq:4", "hqq:8:128").
    #: ``None`` means inherit the global ``Settings.weight_quant`` value.
    weight_quant: str | None = None
    #: Per-model override for stacking MoE expert gate/up projections at load
    #: (``APPLERUM_MOE_GATE_UP_FUSION``). ``None`` defers to the global setting.
    moe_gate_up_fusion: bool | None = None
    #: Load a vision-language checkpoint on the mlx-lm text path (no image /
    #: audio input). Gemma 4 needs this for cross-turn prompt-cache reuse:
    #: mlx-vlm can't roll its wrapped sliding-window cache back, while the
    #: text path checkpoints at message boundaries. ``None``/False = mlx-vlm.
    text_only: bool | None = None
    #: Per-model Flash overrides for the promoted primary knobs.
    #: ``None`` means inherit from the global ``Settings.flash*`` value.
    #: Advanced/tuning knobs still go under the ``experimental`` block.
    flash: bool | None = None
    flash_sparsity_threshold: float | None = None
    flash_min_active_neurons: int | None = None
    flash_max_active_neurons: int | None = None
    flash_memory_budget_fraction: float | None = None
    #: Flash-MoE expert offloading for MoE models.
    #: ``None`` means inherit the global ``Settings.flash_moe`` value.
    flash_moe: bool | None = None
    flash_moe_cache_budget_experts: int | None = None
    flash_moe_io_threads: int | None = None
    #: Per-model Flash prefetch + Flash-speculative overrides (promoted from
    #: ``experimental``). ``None`` means inherit from global ``Settings``.
    flash_prefetch: bool | None = None
    flash_speculative: bool | None = None
    flash_speculative_draft_model: str | None = None
    flash_speculative_tokens: int | None = None
    #: Per-model default for the chat-template ``enable_thinking`` kwarg.
    #: Applied by ``generate_chat`` when the request didn't set the flag.
    #: ``None`` means fall back to the engine default (think unless tools).
    enable_thinking: bool | None = None
    #: Per-model default reasoning level for templates that take one:
    #: ``"low"``, ``"medium"`` or ``"high"`` (gpt-oss / Harmony), and for
    #: Inkling 2 also ``"none"``, ``"minimal"``, ``"xhigh"`` and ``"max"``.
    #: Applied by ``generate_chat`` when the caller didn't pass one; ignored by
    #: templates that don't support ``reasoning_effort``. ``None`` uses the
    #: template default.
    reasoning_effort: str | None = None
    #: Per-model default system prompt (Ollama Modelfile ``SYSTEM``, #760).
    #: Prepended by ``generate_chat`` when the conversation has no system
    #: message, and used by ``/api/generate`` when the request has no
    #: ``system``. ``None`` means no default.
    system: str | None = None
    #: Per-model override for the cross-request prompt cache toggle. When set,
    #: fully overrides ``APPLERUM_PROMPT_CACHE`` for this model — useful when a
    #: specific architecture surfaces a checkpoint-path bug while the rest of
    #: the registry continues to benefit from caching. ``None`` means defer to
    #: the global ``settings.prompt_cache`` (default behaviour).
    prompt_cache: bool | None = None
    #: Per-model override for continuous batching (``APPLERUM_BATCHING``). When
    #: set, fully replaces the global opt-in gate for this model — enable
    #: batching for a known-good dense model without flipping the global
    #: default ("default-on per-model"), or opt one model out. ``None``
    #: defers to ``settings.batching``. Mechanical eligibility (plain
    #: ``KVCache``, no VLM/speculative/KV-quant/…) still applies on top.
    batching: bool | None = None
    #: Per-model overrides for the batch-size knobs (``APPLERUM_BATCH_*``).
    #: Each ``None`` defers to the corresponding global setting; a set value
    #: must be a positive int (mirrors the ``Field(ge=1)`` constraint).
    batch_completion_size: int | None = None
    batch_prefill_size: int | None = None
    batch_prefill_step: int | None = None
    #: Per-model override for the batch fairness quantum in seconds
    #: (``APPLERUM_BATCH_FAIRNESS_QUANTUM``). A non-negative number; ``None``
    #: defers to the global setting.
    batch_fairness_quantum: float | None = None
    #: Explicit model-kind marker (#723). ``"image"`` declares an mflux
    #: text-to-image model served on ``/v1/images/generations``. Image models
    #: are never auto-detected: their diffusers layout has no top-level
    #: ``config.json``, and mflux's name resolver is a loose substring matcher
    #: that maps plain ``Qwen/Qwen3-*`` text models to a Qwen-Image base.
    #: ``None`` means an ordinary (sniffed) model. ``"panel"`` entries are
    #: parsed separately by the registry and never reach ``ModelConfig``.
    type: ModelType | None = None
    #: mflux on-the-fly quantization bits for an image model (3/4/5/6/8).
    #: Only valid with ``type: "image"``; ``None`` loads full precision (or
    #: keeps a pre-quantized checkpoint's stored bits).
    image_quantize: int | None = None
    #: Unrecognized keys from the JSON entry, preserved for round-trip fidelity.
    _extra: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        # ``from_entry`` already validates JSON inputs, but direct
        # construction (tests, programmatic callers) bypasses it.
        if self.options:
            _validate_options(self.options)
        # Keep this in lockstep with ``Settings.speculative_tokens``'s
        # ``Field(gt=0)`` and the empty-string check in ``from_entry``.
        if self.speculative_tokens is not None and (
            isinstance(self.speculative_tokens, bool)
            or not isinstance(self.speculative_tokens, int)
            or self.speculative_tokens < 1
        ):
            raise ValueError(
                f"'speculative_tokens' must be a positive integer or None, "
                f"got {self.speculative_tokens!r}"
            )
        if (
            self.speculative_draft_model is not None
            and not self.speculative_draft_model.strip()
        ):
            raise ValueError(
                "'speculative_draft_model' must be a non-empty HuggingFace path or None"
            )
        if (
            self.speculative_strategy is not None
            and self.speculative_strategy not in _VALID_SPECULATIVE_STRATEGIES
        ):
            raise ValueError(
                f"'speculative_strategy' must be one of "
                f"{sorted(_VALID_SPECULATIVE_STRATEGIES)} or None, "
                f"got {self.speculative_strategy!r}"
            )
        for fname in (
            "speculative_pld_max_ngram",
            "speculative_pld_min_ngram",
            "speculative_pld_lookup_window",
        ):
            value = getattr(self, fname)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(
                    f"{fname!r} must be a positive integer or None, got {value!r}"
                )
        if (
            self.speculative_pld_max_ngram is not None
            and self.speculative_pld_min_ngram is not None
            and self.speculative_pld_min_ngram > self.speculative_pld_max_ngram
        ):
            raise ValueError(
                f"'speculative_pld_min_ngram' "
                f"({self.speculative_pld_min_ngram}) must be <= "
                f"'speculative_pld_max_ngram' "
                f"({self.speculative_pld_max_ngram})"
            )
        # ``PromptLookupDecoder.__init__`` requires the window to cover
        # at least one full n-gram of the largest size, else the largest
        # n-gram becomes unmatchable. Catch the within-layer case at
        # config load so a bad ``models.json`` entry fails at startup
        # rather than at first model load mid-request.
        if (
            self.speculative_pld_lookup_window is not None
            and self.speculative_pld_max_ngram is not None
            and self.speculative_pld_lookup_window < self.speculative_pld_max_ngram
        ):
            raise ValueError(
                f"'speculative_pld_lookup_window' "
                f"({self.speculative_pld_lookup_window}) must be >= "
                f"'speculative_pld_max_ngram' "
                f"({self.speculative_pld_max_ngram})"
            )
        if self.speculative_layers_skip is not None and (
            isinstance(self.speculative_layers_skip, bool)
            or not isinstance(self.speculative_layers_skip, int)
            or self.speculative_layers_skip < 1
        ):
            raise ValueError(
                f"'speculative_layers_skip' must be a positive integer or "
                f"None, got {self.speculative_layers_skip!r}"
            )
        # Flash primary-knob bounds match the Settings field constraints.
        # Kept here so direct ModelConfig() construction (tests,
        # programmatic callers) hits the same validation as from_entry().
        if self.flash is not None and not isinstance(self.flash, bool):
            raise ValueError(f"'flash' must be a bool or None, got {self.flash!r}")
        if self.flash_sparsity_threshold is not None and not (
            isinstance(self.flash_sparsity_threshold, (int, float))
            and not isinstance(self.flash_sparsity_threshold, bool)
            and 0 < self.flash_sparsity_threshold <= 1.0
        ):
            raise ValueError(
                f"'flash_sparsity_threshold' must be a number in (0, 1] or "
                f"None, got {self.flash_sparsity_threshold!r}"
            )
        if self.flash_min_active_neurons is not None and (
            isinstance(self.flash_min_active_neurons, bool)
            or not isinstance(self.flash_min_active_neurons, int)
            or self.flash_min_active_neurons < 1
        ):
            raise ValueError(
                f"'flash_min_active_neurons' must be a positive integer or "
                f"None, got {self.flash_min_active_neurons!r}"
            )
        if self.flash_max_active_neurons is not None and (
            isinstance(self.flash_max_active_neurons, bool)
            or not isinstance(self.flash_max_active_neurons, int)
            or self.flash_max_active_neurons < 1
        ):
            raise ValueError(
                f"'flash_max_active_neurons' must be a positive integer or "
                f"None, got {self.flash_max_active_neurons!r}"
            )
        if self.flash_memory_budget_fraction is not None and not (
            isinstance(self.flash_memory_budget_fraction, (int, float))
            and not isinstance(self.flash_memory_budget_fraction, bool)
            and 0 < self.flash_memory_budget_fraction <= 1.0
        ):
            raise ValueError(
                f"'flash_memory_budget_fraction' must be a number in (0, 1] "
                f"or None, got {self.flash_memory_budget_fraction!r}"
            )
        # Cross-field range check. Catches the case where the per-model
        # entry sets both ``flash_min_active_neurons`` and
        # ``flash_max_active_neurons`` to an inverted pair. The
        # global-vs-per-model interaction (per-model min > global max, or
        # vice versa) is caught in ``resolved_flash()`` below — at this
        # point we only know the per-model values.
        if (
            self.flash_min_active_neurons is not None
            and self.flash_max_active_neurons is not None
            and self.flash_min_active_neurons > self.flash_max_active_neurons
        ):
            raise ValueError(
                f"'flash_min_active_neurons' ({self.flash_min_active_neurons}) "
                f"must be <= 'flash_max_active_neurons' "
                f"({self.flash_max_active_neurons})"
            )
        if self.flash_moe is not None and not isinstance(self.flash_moe, bool):
            raise ValueError(
                f"'flash_moe' must be a bool or None, got {self.flash_moe!r}"
            )
        if self.flash_prefetch is not None and not isinstance(
            self.flash_prefetch, bool
        ):
            raise ValueError(
                f"'flash_prefetch' must be a bool or None, got {self.flash_prefetch!r}"
            )
        if self.flash_speculative is not None and not isinstance(
            self.flash_speculative, bool
        ):
            raise ValueError(
                f"'flash_speculative' must be a bool or None, "
                f"got {self.flash_speculative!r}"
            )
        if self.flash_speculative_draft_model is not None:
            stripped = self.flash_speculative_draft_model.strip()
            if not stripped:
                raise ValueError(
                    "'flash_speculative_draft_model' must be a non-empty HuggingFace "
                    "path or None"
                )
            self.flash_speculative_draft_model = stripped
        if self.flash_speculative_tokens is not None and (
            isinstance(self.flash_speculative_tokens, bool)
            or not isinstance(self.flash_speculative_tokens, int)
            or self.flash_speculative_tokens < 1
        ):
            raise ValueError(
                f"'flash_speculative_tokens' must be a positive integer or None, "
                f"got {self.flash_speculative_tokens!r}"
            )
        if self.enable_thinking is not None and not isinstance(
            self.enable_thinking, bool
        ):
            raise ValueError(
                f"'enable_thinking' must be a bool or None, got {self.enable_thinking!r}"
            )
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in _REASONING_EFFORT_LEVELS
        ):
            raise ValueError(
                "'reasoning_effort' must be one of "
                f"{', '.join(_REASONING_EFFORT_LEVELS)} (which of them a "
                "model takes depends on its chat template), or None, "
                f"got {self.reasoning_effort!r}"
            )
        if self.system is not None and not isinstance(self.system, str):
            raise ValueError(f"'system' must be a string or None, got {self.system!r}")
        if self.prompt_cache is not None and not isinstance(self.prompt_cache, bool):
            raise ValueError(
                f"'prompt_cache' must be a bool or None, got {self.prompt_cache!r}"
            )
        if self.batching is not None and not isinstance(self.batching, bool):
            raise ValueError(
                f"'batching' must be a bool or None, got {self.batching!r}"
            )
        if self.moe_gate_up_fusion is not None and not isinstance(
            self.moe_gate_up_fusion, bool
        ):
            raise ValueError(
                "'moe_gate_up_fusion' must be a bool or None, got "
                f"{self.moe_gate_up_fusion!r}"
            )
        if self.text_only is not None and not isinstance(self.text_only, bool):
            raise ValueError(
                f"'text_only' must be a bool or None, got {self.text_only!r}"
            )
        # Positive-int knobs (mirror the global ``Field(ge=1)`` constraints).
        # ``bool`` is an ``int`` subclass, so reject it explicitly.
        for _name in (
            "batch_completion_size",
            "batch_prefill_size",
            "batch_prefill_step",
        ):
            _val = getattr(self, _name)
            if _val is not None and (
                isinstance(_val, bool) or not isinstance(_val, int) or _val < 1
            ):
                raise ValueError(
                    f"'{_name}' must be a positive integer or None, got {_val!r}"
                )
        if self.batch_fairness_quantum is not None and (
            isinstance(self.batch_fairness_quantum, bool)
            or not isinstance(self.batch_fairness_quantum, (int, float))
            or not math.isfinite(self.batch_fairness_quantum)
            or self.batch_fairness_quantum < 0
        ):
            # Reject NaN/Infinity too (json.loads accepts those literals): a
            # non-finite quantum makes ``held >= quantum`` never true in the
            # worker, silently disabling the fairness latch and starving
            # exclusive requests.
            raise ValueError(
                "'batch_fairness_quantum' must be a finite non-negative number "
                f"or None, got {self.batch_fairness_quantum!r}"
            )
        if self.type is not None and self.type not in _VALID_MODEL_TYPES:
            raise ValueError(
                f"'type' must be one of {sorted(_VALID_MODEL_TYPES)} (or "
                f'"panel" for a panel entry), got {self.type!r}'
            )
        if self.image_quantize is not None:
            if (
                isinstance(self.image_quantize, bool)
                or not isinstance(self.image_quantize, int)
                or self.image_quantize not in _VALID_IMAGE_QUANTIZE
            ):
                raise ValueError(
                    f"'image_quantize' must be one of "
                    f"{sorted(_VALID_IMAGE_QUANTIZE)} or None, "
                    f"got {self.image_quantize!r}"
                )
            if self.type != "image":
                raise ValueError(
                    "'image_quantize' is only valid on a 'type': 'image' entry"
                )

    @property
    def is_image(self) -> bool:
        """True for an explicitly declared text-to-image model (#723)."""
        return self.type == "image"

    def resolved_speculative(self) -> SpeculativeConfig:
        """Resolve speculative config: per-model overrides global settings.

        Returns a ``SpeculativeConfig(enabled, draft_model, num_tokens,
        strategy, pld_max_ngram, pld_min_ngram, pld_lookup_window,
        layers_skip)``.
        When ``enabled`` is ``False`` the draft slot is forced to
        ``None`` even if a global ``speculative_draft_model`` is
        configured — callers should never see a non-None draft for a
        disabled model. The token count, PLD knobs, and layers_skip are
        always returned so callers that flip ``enabled`` at runtime keep
        a sensible default.
        """
        from applerum.config import settings

        enabled = (
            self.speculative if self.speculative is not None else settings.speculative
        )
        tokens = (
            self.speculative_tokens
            if self.speculative_tokens is not None
            else settings.speculative_tokens
        )
        strategy: SpeculativeStrategy = (
            self.speculative_strategy
            if self.speculative_strategy is not None
            else settings.speculative_strategy
        )
        pld_max_ngram = (
            self.speculative_pld_max_ngram
            if self.speculative_pld_max_ngram is not None
            else settings.speculative_pld_max_ngram
        )
        pld_min_ngram = (
            self.speculative_pld_min_ngram
            if self.speculative_pld_min_ngram is not None
            else settings.speculative_pld_min_ngram
        )
        pld_lookup_window = (
            self.speculative_pld_lookup_window
            if self.speculative_pld_lookup_window is not None
            else settings.speculative_pld_lookup_window
        )
        layers_skip = (
            self.speculative_layers_skip
            if self.speculative_layers_skip is not None
            else settings.speculative_layers_skip
        )
        # Cross-field checks: per-model overrides combined with global
        # values may produce inverted/under-sized pairs that pass each
        # layer's local validation. ``Settings`` and
        # ``ModelConfig.__post_init__`` catch within-layer cases; these
        # catch the cross-layer ones. Scoped to ``enabled and
        # strategy == 'pld'`` so a model that has stray PLD knobs but
        # disables speculative (or runs classic/dflash/eagle) doesn't
        # fail to load on a config it would never read.
        if enabled and strategy == "pld":
            if pld_min_ngram > pld_max_ngram:
                raise ValueError(
                    f"Resolved speculative_pld_min_ngram ({pld_min_ngram}) "
                    f"must be <= speculative_pld_max_ngram ({pld_max_ngram}) "
                    f"for {self.hf_path!r} (per-model overrides combined "
                    f"with global Settings produced an inverted range)."
                )
            if pld_lookup_window < pld_max_ngram:
                raise ValueError(
                    f"Resolved speculative_pld_lookup_window "
                    f"({pld_lookup_window}) must be >= "
                    f"speculative_pld_max_ngram ({pld_max_ngram}) for "
                    f"{self.hf_path!r} (per-model overrides combined with "
                    f"global Settings produced a window smaller than the "
                    f"largest n-gram)."
                )
        # v1: proxy-tuning fields are global-only (no per-model models.json
        # override, unlike draft_model/num_tokens above). Deliberate scope —
        # see docs/superpowers/plans/2026-06-14-proxy-tuning-decode-mode.md.
        proxy_expert_model = settings.speculative_proxy_expert_model
        proxy_antiexpert_model = settings.speculative_proxy_antiexpert_model
        proxy_alpha = settings.speculative_proxy_alpha
        if not enabled:
            return SpeculativeConfig(
                enabled=False,
                draft_model=None,
                num_tokens=tokens,
                strategy=strategy,
                pld_max_ngram=pld_max_ngram,
                pld_min_ngram=pld_min_ngram,
                pld_lookup_window=pld_lookup_window,
                layers_skip=layers_skip,
                proxy_expert_model=proxy_expert_model,
                proxy_antiexpert_model=proxy_antiexpert_model,
                proxy_alpha=proxy_alpha,
            )
        draft = (
            self.speculative_draft_model
            if self.speculative_draft_model is not None
            else settings.speculative_draft_model
        )
        # Curated "known drafts" map (#513): only when no explicit per-model or
        # global draft is configured. The map entry describes a specific draft,
        # so its strategy/block_size come along with it — but an explicit
        # per-model strategy / token override still wins.
        if draft is None:
            curated = lookup_known_draft(self.hf_path)
            if curated is not None:
                draft = curated.draft_repo
                if self.speculative_strategy is None:
                    strategy = curated.strategy
                if (
                    self.speculative_tokens is None
                    and settings.speculative_tokens is None
                ):
                    tokens = curated.block_size
        return SpeculativeConfig(
            enabled=True,
            draft_model=draft,
            num_tokens=tokens,
            strategy=strategy,
            pld_max_ngram=pld_max_ngram,
            pld_min_ngram=pld_min_ngram,
            pld_lookup_window=pld_lookup_window,
            layers_skip=layers_skip,
            proxy_expert_model=proxy_expert_model,
            proxy_antiexpert_model=proxy_antiexpert_model,
            proxy_alpha=proxy_alpha,
        )

    def resolved_kv_cache_quant(self) -> str | None:
        """Resolve KV cache quant config: per-model overrides global settings."""
        if self.kv_cache_quant is not None:
            return self.kv_cache_quant
        return settings.kv_cache_quant

    def resolved_kv_eviction(self) -> str | None:
        """Resolve KV eviction config: per-model overrides global settings (#505)."""
        if self.kv_eviction is not None:
            return self.kv_eviction
        return settings.kv_eviction

    def resolved_weight_quant(self) -> str | None:
        """Resolve weight quant config: per-model overrides global settings."""
        if self.weight_quant is not None:
            return self.weight_quant
        return settings.weight_quant

    def resolved_moe_gate_up_fusion(self) -> bool:
        """Per-model ``moe_gate_up_fusion`` if set, else the global setting."""
        if self.moe_gate_up_fusion is not None:
            return self.moe_gate_up_fusion
        # Identity check: a MagicMock ``settings`` in tests must not enable it.
        return settings.moe_gate_up_fusion is True

    def resolved_flash(self) -> ResolvedFlashConfig:
        """Resolve Flash primary knobs: per-model overrides global settings.

        Resolves the five flash-dense knobs, the flash-prefetch toggle,
        and the three flash-speculative fields.
        Advanced tuning (window size, IO threads, cache budget, etc.) lives
        on ``ExperimentalSettings`` and is resolved through
        ``resolve_experimental`` on ``ModelConfig.experimental``.
        """
        from applerum.config import settings

        min_active = (
            self.flash_min_active_neurons
            if self.flash_min_active_neurons is not None
            else settings.flash_min_active_neurons
        )
        max_active = (
            self.flash_max_active_neurons
            if self.flash_max_active_neurons is not None
            else settings.flash_max_active_neurons
        )
        # Cross-field range check. Both ``Settings`` and
        # ``ModelConfig.__post_init__`` already catch inverted pairs
        # within a single config layer; this final check catches the
        # case where a per-model override on one bound combined with the
        # global value for the other bound produces an inverted pair.
        if max_active is not None and min_active > max_active:
            raise ValueError(
                f"Resolved flash_min_active_neurons ({min_active}) must be "
                f"<= flash_max_active_neurons ({max_active}) for {self.hf_path!r} "
                f"(per-model overrides combined with global Settings produced "
                f"an inverted range)."
            )
        return ResolvedFlashConfig(
            enabled=self.flash if self.flash is not None else settings.flash,
            sparsity_threshold=(
                self.flash_sparsity_threshold
                if self.flash_sparsity_threshold is not None
                else settings.flash_sparsity_threshold
            ),
            min_active_neurons=min_active,
            max_active_neurons=max_active,
            memory_budget_fraction=(
                self.flash_memory_budget_fraction
                if self.flash_memory_budget_fraction is not None
                else settings.flash_memory_budget_fraction
            ),
            prefetch=(
                self.flash_prefetch
                if self.flash_prefetch is not None
                else settings.flash_prefetch
            ),
            flash_speculative=(
                self.flash_speculative
                if self.flash_speculative is not None
                else settings.flash_speculative
            ),
            flash_speculative_draft_model=(
                self.flash_speculative_draft_model
                if self.flash_speculative_draft_model is not None
                else settings.flash_speculative_draft_model
            ),
            flash_speculative_tokens=(
                self.flash_speculative_tokens
                if self.flash_speculative_tokens is not None
                else settings.flash_speculative_tokens
            ),
        )

    def resolved_flash_moe(self) -> FlashMoeConfig:
        """Resolve Flash-MoE config: per-model overrides global Settings."""
        from applerum.config import settings

        return FlashMoeConfig(
            enabled=(
                self.flash_moe if self.flash_moe is not None else settings.flash_moe
            ),
            cache_budget_experts=(
                self.flash_moe_cache_budget_experts
                if self.flash_moe_cache_budget_experts is not None
                else settings.flash_moe_cache_budget_experts
            ),
            io_threads=(
                self.flash_moe_io_threads
                if self.flash_moe_io_threads is not None
                else settings.flash_moe_io_threads
            ),
        )

    @classmethod
    def from_entry(cls, entry: str | dict) -> ModelConfig:
        """Create a ModelConfig from a models.json entry (string or dict)."""
        if isinstance(entry, str):
            validate_hf_path(entry)
            return cls(hf_path=entry)
        if isinstance(entry, dict):
            hf_path = entry.get("hf_path")
            if not hf_path:
                raise ValueError("Model config dict must contain 'hf_path'")
            validate_hf_path(hf_path)
            experimental = dict(entry.get("experimental", {}))
            if experimental:
                _validate_experimental_overrides(experimental)
            # Validated by ``__post_init__`` (shared with direct construction).
            options = dict(entry.get("options", {}))
            keep_alive_raw = entry.get("keep_alive")
            if keep_alive_raw is not None:
                keep_alive = str(keep_alive_raw)
                _validate_keep_alive(keep_alive)
            else:
                keep_alive = None
            iqt_raw = entry.get("inference_queue_timeout")
            inference_queue_timeout = (
                _validate_timeout("inference_queue_timeout", iqt_raw)
                if iqt_raw is not None
                else None
            )
            it_raw = entry.get("inference_timeout")
            inference_timeout = (
                _validate_timeout("inference_timeout", it_raw)
                if it_raw is not None
                else None
            )
            sync_mode_raw = entry.get("sync_mode")
            sync_mode = (
                _validate_sync_mode(sync_mode_raw)
                if sync_mode_raw is not None
                else None
            )
            speculative_raw = entry.get("speculative")
            if speculative_raw is not None and not isinstance(speculative_raw, bool):
                raise ValueError(
                    f"'speculative' must be a bool, got {speculative_raw!r}"
                )
            speculative = speculative_raw

            speculative_draft_model_raw = entry.get("speculative_draft_model")
            if speculative_draft_model_raw is not None:
                if not isinstance(speculative_draft_model_raw, str):
                    raise ValueError(
                        f"'speculative_draft_model' must be a string, "
                        f"got {speculative_draft_model_raw!r}"
                    )
                if not speculative_draft_model_raw.strip():
                    # Empty/whitespace-only would slip past the load
                    # check and surface as the misleading "draft model
                    # not set" error. Reject it at parse time.
                    raise ValueError(
                        "'speculative_draft_model' must be a non-empty "
                        "HuggingFace path; use ``null`` to inherit from "
                        "the global setting."
                    )
            speculative_draft_model = speculative_draft_model_raw

            speculative_strategy_raw = entry.get("speculative_strategy")
            if speculative_strategy_raw is not None:
                if (
                    not isinstance(speculative_strategy_raw, str)
                    or speculative_strategy_raw not in _VALID_SPECULATIVE_STRATEGIES
                ):
                    raise ValueError(
                        f"'speculative_strategy' must be one of "
                        f"{sorted(_VALID_SPECULATIVE_STRATEGIES)}, "
                        f"got {speculative_strategy_raw!r}"
                    )
            speculative_strategy = speculative_strategy_raw

            speculative_tokens_raw = entry.get("speculative_tokens")
            if speculative_tokens_raw is not None:
                if (
                    isinstance(speculative_tokens_raw, bool)
                    or not isinstance(speculative_tokens_raw, int)
                    or speculative_tokens_raw < 1
                ):
                    raise ValueError(
                        f"'speculative_tokens' must be a positive integer, "
                        f"got {speculative_tokens_raw!r}"
                    )
            speculative_tokens = speculative_tokens_raw

            # PLD ngram knobs. Type/bounds validation happens in
            # ``__post_init__`` (cross-field check included) — pull the
            # raw values verbatim and let the dataclass validator
            # produce the canonical error.
            speculative_pld_max_ngram = entry.get("speculative_pld_max_ngram")
            speculative_pld_min_ngram = entry.get("speculative_pld_min_ngram")
            speculative_pld_lookup_window = entry.get("speculative_pld_lookup_window")

            speculative_layers_skip_raw = entry.get("speculative_layers_skip")
            if speculative_layers_skip_raw is not None:
                if (
                    isinstance(speculative_layers_skip_raw, bool)
                    or not isinstance(speculative_layers_skip_raw, int)
                    or speculative_layers_skip_raw < 1
                ):
                    raise ValueError(
                        f"'speculative_layers_skip' must be a positive integer, "
                        f"got {speculative_layers_skip_raw!r}"
                    )
            speculative_layers_skip = speculative_layers_skip_raw

            # Flash primary-knob fields: type/bounds checks live in
            # ``ModelConfig.__post_init__`` (which fires from the
            # ``cls(...)`` call below). Pull raw values verbatim and let
            # the dataclass validator produce the error message.
            flash = entry.get("flash")
            flash_sparsity_threshold = entry.get("flash_sparsity_threshold")
            flash_min_active_neurons = entry.get("flash_min_active_neurons")
            flash_max_active_neurons = entry.get("flash_max_active_neurons")
            flash_memory_budget_fraction = entry.get("flash_memory_budget_fraction")
            flash_moe = entry.get("flash_moe")
            flash_moe_cache_budget_experts = entry.get("flash_moe_cache_budget_experts")
            flash_moe_io_threads = entry.get("flash_moe_io_threads")
            flash_prefetch = entry.get("flash_prefetch")
            flash_speculative = entry.get("flash_speculative")
            flash_speculative_draft_model = entry.get("flash_speculative_draft_model")
            flash_speculative_tokens = entry.get("flash_speculative_tokens")
            enable_thinking_raw = entry.get("enable_thinking")
            reasoning_effort_raw = entry.get("reasoning_effort")
            system_raw = entry.get("system")
            prompt_cache_raw = entry.get("prompt_cache")
            batching_raw = entry.get("batching")
            moe_gate_up_fusion_raw = entry.get("moe_gate_up_fusion")
            text_only_raw = entry.get("text_only")
            batch_completion_size_raw = entry.get("batch_completion_size")
            batch_prefill_size_raw = entry.get("batch_prefill_size")
            batch_prefill_step_raw = entry.get("batch_prefill_step")
            batch_fairness_quantum_raw = entry.get("batch_fairness_quantum")
            model_type_raw = entry.get("type")
            image_quantize_raw = entry.get("image_quantize")

            kv_cache_quant_raw = entry.get("kv_cache_quant")
            if kv_cache_quant_raw is not None:
                if not isinstance(kv_cache_quant_raw, str):
                    raise ValueError(
                        f"'kv_cache_quant' must be a string, got {kv_cache_quant_raw!r}"
                    )
                if not kv_cache_quant_raw.strip():
                    raise ValueError(
                        "'kv_cache_quant' must be a non-empty string; "
                        "use ``null`` to inherit from the global setting."
                    )
                # Validate format so bad values fail at config load time,
                # not at inference time with a confusing internal error.
                from applerum.config import validate_kv_cache_quant_format

                kv_cache_quant_raw = validate_kv_cache_quant_format(kv_cache_quant_raw)

            kv_eviction_raw = entry.get("kv_eviction")
            if kv_eviction_raw is not None:
                if not isinstance(kv_eviction_raw, str):
                    raise ValueError(
                        f"'kv_eviction' must be a string, got {kv_eviction_raw!r}"
                    )
                if not kv_eviction_raw.strip():
                    raise ValueError(
                        "'kv_eviction' must be a non-empty string; "
                        "use ``null`` to inherit from the global setting."
                    )
                from applerum.config import validate_kv_eviction_format

                kv_eviction_raw = validate_kv_eviction_format(kv_eviction_raw)

            weight_quant_raw = entry.get("weight_quant")
            if weight_quant_raw is not None:
                if not isinstance(weight_quant_raw, str):
                    raise ValueError(
                        f"'weight_quant' must be a string, got {weight_quant_raw!r}"
                    )
                if not weight_quant_raw.strip():
                    raise ValueError(
                        "'weight_quant' must be a non-empty string; "
                        "use ``null`` to inherit from the global setting."
                    )
                from applerum.config import validate_weight_quant_format

                weight_quant_raw = validate_weight_quant_format(weight_quant_raw)

            extra = {k: v for k, v in entry.items() if k not in _KNOWN_CONFIG_KEYS}
            return cls(
                hf_path=hf_path,
                experimental=experimental,
                options=options,
                keep_alive=keep_alive,
                inference_queue_timeout=inference_queue_timeout,
                inference_timeout=inference_timeout,
                sync_mode=sync_mode,
                speculative=speculative,
                speculative_strategy=speculative_strategy,
                speculative_draft_model=speculative_draft_model,
                speculative_tokens=speculative_tokens,
                speculative_pld_max_ngram=speculative_pld_max_ngram,
                speculative_pld_min_ngram=speculative_pld_min_ngram,
                speculative_pld_lookup_window=speculative_pld_lookup_window,
                speculative_layers_skip=speculative_layers_skip,
                kv_cache_quant=kv_cache_quant_raw,
                kv_eviction=kv_eviction_raw,
                weight_quant=weight_quant_raw,
                moe_gate_up_fusion=moe_gate_up_fusion_raw,
                text_only=text_only_raw,
                flash=flash,
                flash_sparsity_threshold=flash_sparsity_threshold,
                flash_min_active_neurons=flash_min_active_neurons,
                flash_max_active_neurons=flash_max_active_neurons,
                flash_memory_budget_fraction=flash_memory_budget_fraction,
                flash_moe=flash_moe,
                flash_moe_cache_budget_experts=flash_moe_cache_budget_experts,
                flash_moe_io_threads=flash_moe_io_threads,
                flash_prefetch=flash_prefetch,
                flash_speculative=flash_speculative,
                flash_speculative_draft_model=flash_speculative_draft_model,
                flash_speculative_tokens=flash_speculative_tokens,
                enable_thinking=enable_thinking_raw,
                reasoning_effort=reasoning_effort_raw,
                system=system_raw,
                prompt_cache=prompt_cache_raw,
                batching=batching_raw,
                batch_completion_size=batch_completion_size_raw,
                batch_prefill_size=batch_prefill_size_raw,
                batch_prefill_step=batch_prefill_step_raw,
                batch_fairness_quantum=batch_fairness_quantum_raw,
                type=model_type_raw,
                image_quantize=image_quantize_raw,
                _extra=extra,
            )
        raise TypeError(
            f"Model config entry must be str or dict, got {type(entry).__name__}"
        )

    def to_entry(self) -> str | dict:
        """Serialize to models.json format. Plain models become strings."""
        if (
            not self.experimental
            and not self.options
            and self.keep_alive is None
            and self.inference_queue_timeout is None
            and self.inference_timeout is None
            and self.sync_mode is None
            and self.speculative is None
            and self.speculative_strategy is None
            and self.speculative_draft_model is None
            and self.speculative_tokens is None
            and self.speculative_pld_max_ngram is None
            and self.speculative_pld_min_ngram is None
            and self.speculative_pld_lookup_window is None
            and self.speculative_layers_skip is None
            and self.kv_cache_quant is None
            and self.kv_eviction is None
            and self.weight_quant is None
            and self.moe_gate_up_fusion is None
            and self.text_only is None
            and self.flash is None
            and self.flash_sparsity_threshold is None
            and self.flash_min_active_neurons is None
            and self.flash_max_active_neurons is None
            and self.flash_memory_budget_fraction is None
            and self.flash_moe is None
            and self.flash_moe_cache_budget_experts is None
            and self.flash_moe_io_threads is None
            and self.flash_prefetch is None
            and self.flash_speculative is None
            and self.flash_speculative_draft_model is None
            and self.flash_speculative_tokens is None
            and self.enable_thinking is None
            and self.reasoning_effort is None
            and self.system is None
            and self.prompt_cache is None
            and self.batching is None
            and self.batch_completion_size is None
            and self.batch_prefill_size is None
            and self.batch_prefill_step is None
            and self.batch_fairness_quantum is None
            and self.type is None
            and self.image_quantize is None
            and not self._extra
        ):
            return self.hf_path
        # Put hf_path first for readability, then known keys, then extra
        result: dict[str, Any] = {"hf_path": self.hf_path}
        if self.type is not None:
            result["type"] = self.type
        if self.image_quantize is not None:
            result["image_quantize"] = self.image_quantize
        if self.experimental:
            result["experimental"] = self.experimental
        if self.options:
            result["options"] = self.options
        if self.keep_alive is not None:
            result["keep_alive"] = self.keep_alive
        if self.inference_queue_timeout is not None:
            result["inference_queue_timeout"] = self.inference_queue_timeout
        if self.inference_timeout is not None:
            result["inference_timeout"] = self.inference_timeout
        if self.sync_mode is not None:
            result["sync_mode"] = self.sync_mode
        if self.speculative is not None:
            result["speculative"] = self.speculative
        if self.speculative_strategy is not None:
            result["speculative_strategy"] = self.speculative_strategy
        if self.speculative_draft_model is not None:
            result["speculative_draft_model"] = self.speculative_draft_model
        if self.speculative_tokens is not None:
            result["speculative_tokens"] = self.speculative_tokens
        if self.speculative_pld_max_ngram is not None:
            result["speculative_pld_max_ngram"] = self.speculative_pld_max_ngram
        if self.speculative_pld_min_ngram is not None:
            result["speculative_pld_min_ngram"] = self.speculative_pld_min_ngram
        if self.speculative_pld_lookup_window is not None:
            result["speculative_pld_lookup_window"] = self.speculative_pld_lookup_window
        if self.speculative_layers_skip is not None:
            result["speculative_layers_skip"] = self.speculative_layers_skip
        if self.kv_cache_quant is not None:
            result["kv_cache_quant"] = self.kv_cache_quant
        if self.kv_eviction is not None:
            result["kv_eviction"] = self.kv_eviction
        if self.weight_quant is not None:
            result["weight_quant"] = self.weight_quant
        if self.moe_gate_up_fusion is not None:
            result["moe_gate_up_fusion"] = self.moe_gate_up_fusion
        if self.text_only is not None:
            result["text_only"] = self.text_only
        if self.flash is not None:
            result["flash"] = self.flash
        if self.flash_sparsity_threshold is not None:
            result["flash_sparsity_threshold"] = self.flash_sparsity_threshold
        if self.flash_min_active_neurons is not None:
            result["flash_min_active_neurons"] = self.flash_min_active_neurons
        if self.flash_max_active_neurons is not None:
            result["flash_max_active_neurons"] = self.flash_max_active_neurons
        if self.flash_memory_budget_fraction is not None:
            result["flash_memory_budget_fraction"] = self.flash_memory_budget_fraction
        if self.flash_moe is not None:
            result["flash_moe"] = self.flash_moe
        if self.flash_moe_cache_budget_experts is not None:
            result["flash_moe_cache_budget_experts"] = (
                self.flash_moe_cache_budget_experts
            )
        if self.flash_moe_io_threads is not None:
            result["flash_moe_io_threads"] = self.flash_moe_io_threads
        if self.flash_prefetch is not None:
            result["flash_prefetch"] = self.flash_prefetch
        if self.flash_speculative is not None:
            result["flash_speculative"] = self.flash_speculative
        if self.flash_speculative_draft_model is not None:
            result["flash_speculative_draft_model"] = self.flash_speculative_draft_model
        if self.flash_speculative_tokens is not None:
            result["flash_speculative_tokens"] = self.flash_speculative_tokens
        if self.enable_thinking is not None:
            result["enable_thinking"] = self.enable_thinking
        if self.reasoning_effort is not None:
            result["reasoning_effort"] = self.reasoning_effort
        if self.system is not None:
            result["system"] = self.system
        if self.prompt_cache is not None:
            result["prompt_cache"] = self.prompt_cache
        if self.batching is not None:
            result["batching"] = self.batching
        if self.batch_completion_size is not None:
            result["batch_completion_size"] = self.batch_completion_size
        if self.batch_prefill_size is not None:
            result["batch_prefill_size"] = self.batch_prefill_size
        if self.batch_prefill_step is not None:
            result["batch_prefill_step"] = self.batch_prefill_step
        if self.batch_fairness_quantum is not None:
            result["batch_fairness_quantum"] = self.batch_fairness_quantum
        # Filter known keys defensively — from_entry() already excludes them,
        # but _extra can be set directly via ModelConfig construction.
        result.update(
            {k: v for k, v in self._extra.items() if k not in _KNOWN_CONFIG_KEYS}
        )
        return result


# Derived from ModelConfig fields so it stays in sync automatically.
# Used to separate known config keys from _extra in from_entry()/to_entry().
_KNOWN_CONFIG_KEYS = frozenset(
    f.name for f in dataclasses.fields(ModelConfig) if f.name != "_extra"
)


def _atomic_write_json(data: dict, path: Path) -> None:
    """Write JSON data to path atomically using temp file + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w") as f:
            fd = -1  # ownership transferred to the file object
            json.dump(data, f, indent=2)
        os.replace(tmp_path, path)
    except BaseException:
        if fd != -1:
            os.close(fd)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def validate_model_name(name: str) -> None:
    """Validate a model name. Raises ValueError for invalid names."""
    if not name or not name.strip():
        raise ValueError("Model name must not be empty")
    if "\x00" in name:
        raise ValueError("Model name must not contain null bytes")
    if (
        name == ".."
        or name.startswith("/")
        or "/../" in name
        or name.startswith("../")
        or name.endswith("/..")
    ):
        raise ValueError(f"Model name {name!r} contains path traversal sequence")
    if len(name) > 256:
        raise ValueError(f"Model name must be at most 256 characters, got {len(name)}")


def validate_hf_path(hf_path: str) -> None:
    """Validate a HuggingFace repo path. Raises ValueError for invalid paths."""
    if not hf_path or not hf_path.strip():
        raise ValueError("HuggingFace path must not be empty")
    if "\x00" in hf_path:
        raise ValueError("HuggingFace path must not contain null bytes")
    if (
        hf_path == ".."
        or hf_path.startswith("/")
        or "/../" in hf_path
        or hf_path.startswith("../")
        or hf_path.endswith("/..")
    ):
        raise ValueError(
            f"HuggingFace path {hf_path!r} contains path traversal sequence"
        )
    if len(hf_path) > 512:
        raise ValueError(
            f"HuggingFace path must be at most 512 characters, got {len(hf_path)}"
        )
    if hf_path.count("/") != 1:
        raise ValueError(f"HuggingFace path {hf_path!r} must be in 'owner/repo' format")


@dataclass(frozen=True)
class PanelConfig:
    """A ``type: "panel"`` entry from models.json.

    A panel is not a loadable model: it has no weights. ``classifier``,
    ``judge`` and the per-route member lists all reference other
    models.json entries by name. See engine/panel.py for the coordinator
    that executes a panel.
    """

    name: str
    classifier: str
    judge: str
    routes: dict[str, list[str]]
    #: When to stop issuing tool calls and let the judge synthesize. ``"all"``
    #: (default) finalizes only when no panelist proposes tools; ``"majority"``
    #: finalizes once a majority of panelists are ready; ``"judge"`` asks the
    #: judge each turn. See engine/panel.py.
    stop_condition: str = "all"

    @classmethod
    def from_entry(cls, name: str, entry: dict) -> "PanelConfig":
        classifier = entry.get("classifier")
        judge = entry.get("judge")
        routes = entry.get("routes")
        stop_condition = entry.get("stop_condition", "all")
        if stop_condition not in ("all", "majority", "judge"):
            raise ValueError(
                f"panel {name!r}: 'stop_condition' must be one of "
                f"'all', 'majority', 'judge'; got {stop_condition!r}"
            )
        if not classifier or not isinstance(classifier, str):
            raise ValueError(
                f"panel {name!r}: 'classifier' must be a non-empty model name"
            )
        if not judge or not isinstance(judge, str):
            raise ValueError(f"panel {name!r}: 'judge' must be a non-empty model name")
        if not isinstance(routes, dict) or not routes:
            raise ValueError(f"panel {name!r}: 'routes' must be a non-empty object")
        for key, members in routes.items():
            if (
                not isinstance(members, list)
                or not members
                or not all(isinstance(m, str) and m for m in members)
            ):
                raise ValueError(
                    f"panel {name!r}: route {key!r} must be a non-empty list "
                    "of model names"
                )
        if "default" not in routes:
            raise ValueError(f"panel {name!r}: 'routes' must contain a 'default' key")
        return cls(
            name=name,
            classifier=classifier,
            judge=judge,
            routes=dict(routes),
            stop_condition=stop_condition,
        )

    def all_member_names(self) -> set[str]:
        names: set[str] = set()
        for members in self.routes.values():
            names.update(members)
        return names


@dataclass(frozen=True)
class AdapterConfig:
    """A LoRA adapter loaded on top of a shared base model (issue #362).

    Addressed by the Ollama colon syntax ``base:adapter`` (e.g.
    ``qwen3-8b:my-coder-lora``).  ``base`` names a regular model entry whose
    weights are shared in RAM across every adapter loaded for it; ``hf_path``
    is the HuggingFace repo holding the adapter's ``adapter_config.json`` /
    ``adapters.safetensors``.
    """

    name: str
    base: str
    hf_path: str
    keep_alive: str | None = None

    @classmethod
    def from_entry(cls, name: str, entry: Any) -> "AdapterConfig":
        if not isinstance(entry, dict):
            raise ValueError(f"adapter {name!r}: entry must be a JSON object")
        base = entry.get("base")
        hf_path = entry.get("hf_path")
        if not base or not isinstance(base, str):
            raise ValueError(f"adapter {name!r}: 'base' must be a non-empty model name")
        if not hf_path or not isinstance(hf_path, str):
            raise ValueError(
                f"adapter {name!r}: 'hf_path' must be a non-empty HF repo path"
            )
        validate_hf_path(hf_path)
        keep_alive = entry.get("keep_alive")
        if keep_alive is not None:
            if not isinstance(keep_alive, str):
                raise ValueError(f"adapter {name!r}: 'keep_alive' must be a string")
            _validate_keep_alive(keep_alive)
        return cls(name=name, base=base, hf_path=hf_path, keep_alive=keep_alive)

    def to_entry(self) -> dict:
        entry: dict[str, Any] = {"base": self.base, "hf_path": self.hf_path}
        if self.keep_alive is not None:
            entry["keep_alive"] = self.keep_alive
        return entry


class ModelRegistry:
    """Resolves Ollama model names to HuggingFace paths via config file."""

    def __init__(self):
        self._mappings: dict[str, ModelConfig] = {}
        self._panels: dict[str, PanelConfig] = {}
        self._adapters: dict[str, AdapterConfig] = {}
        self._raw_unrecognized: dict[str, Any] = {}
        self._dirty_keys: set[str] = set()
        self._removed_keys: set[str] = set()
        self._save_lock = threading.Lock()
        self._aliases: dict[str, str] = {}
        self._aliases_path = settings.models_config.parent / "aliases.json"

    def load(self):
        """Load model mappings from config file and aliases.

        Raises ``ModelsConfigError`` when ``models.json`` exists but cannot
        be parsed as a JSON object — refusing to load prevents a later save
        from clobbering an unreadable file with empty in-memory state.
        """
        if settings.models_config.exists():
            try:
                with open(settings.models_config) as f:
                    raw = json.load(f)
            except json.JSONDecodeError as exc:
                raise ModelsConfigError(
                    f"Could not parse {settings.models_config}: {exc}. "
                    f"Refusing to start so the file is not overwritten — "
                    f"fix the JSON or remove the file and retry."
                ) from exc
            except OSError as exc:
                raise ModelsConfigError(
                    f"Could not read {settings.models_config}: {exc}. "
                    f"Refusing to start — check file permissions and retry."
                ) from exc
            if not isinstance(raw, dict):
                raise ModelsConfigError(
                    f"{settings.models_config} must contain a JSON object, "
                    f"got {type(raw).__name__}. Refusing to start so the "
                    f"file is not overwritten."
                )
            self._mappings = {}
            self._panels = {}
            self._adapters = {}
            self._raw_unrecognized = {}
            self._dirty_keys = set()
            self._removed_keys = set()
            # "adapters" is a reserved top-level section (issue #362), parsed
            # separately so its colon-named children aren't treated as models.
            adapters_raw = raw.pop("adapters", None)
            if adapters_raw is not None:
                if isinstance(adapters_raw, dict):
                    for ak, av in adapters_raw.items():
                        an = self.normalize_name(ak)
                        try:
                            self._adapters[an] = AdapterConfig.from_entry(an, av)
                        except (ValueError, TypeError) as exc:
                            logger.warning(
                                "Skipping invalid adapter entry %r: %s", ak, exc
                            )
                else:
                    logger.warning(
                        "Ignoring 'adapters' section: expected an object, got %s",
                        type(adapters_raw).__name__,
                    )
            # Keys claimed by an explicit `:latest` form. If a file holds both
            # a bare name and its tagged twin, the tagged entry wins regardless
            # of order — matching resolve() and the on-disk _normalize_disk_keys.
            tagged_mappings: set[str] = set()
            for k, v in raw.items():
                normalized = self.normalize_name(k)
                if isinstance(v, dict) and v.get("type") == "panel":
                    try:
                        self._panels[normalized] = PanelConfig.from_entry(normalized, v)
                    except (ValueError, TypeError) as exc:
                        logger.warning("Skipping invalid panel entry %r: %s", k, exc)
                        self._raw_unrecognized[normalized] = v
                    continue
                if k != normalized and normalized in tagged_mappings:
                    # Bare form colliding with an explicit `:latest` twin that
                    # already won — drop the bare one (issue #619 review).
                    continue
                try:
                    # Store under the normalized (`:latest`-tagged) key so the
                    # mutators — which all normalize (remove/add_mapping) —
                    # can find hand-edited untagged entries (issue #619).
                    self._mappings[normalized] = ModelConfig.from_entry(v)
                    if k == normalized:
                        tagged_mappings.add(normalized)
                except (ValueError, TypeError) as exc:
                    logger.warning("Skipping invalid models.json entry %r: %s", k, exc)
                    self._raw_unrecognized[normalized] = v
            self._validate_panels()
        if self._aliases_path.exists():
            # Unlike models.json (authoritative — a parse error blocks
            # startup), aliases.json is rebuildable: warn and fall back to an
            # empty table on any problem. Catch OSError too (a permissions
            # error would otherwise propagate a raw traceback out of load()),
            # and validate the parsed value is a dict — a valid-JSON non-dict
            # (e.g. a list) would sail past json.load and only blow up later
            # at ``self._aliases[normalized]`` in resolve() (#635).
            try:
                with open(self._aliases_path) as f:
                    loaded = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning(
                    "Could not read %s, ignoring aliases: %s",
                    self._aliases_path,
                    exc,
                )
                loaded = {}
            if isinstance(loaded, dict):
                self._aliases = loaded
            else:
                logger.warning(
                    "%s must contain a JSON object, got %s; ignoring aliases",
                    self._aliases_path,
                    type(loaded).__name__,
                )
                self._aliases = {}

    @staticmethod
    def normalize_name(name: str) -> str:
        """Append :latest if no tag present."""
        if ":" not in name:
            return f"{name}:latest"
        return name

    def resolve(self, name: str) -> ModelConfig | None:
        """Resolve an Ollama model name to a ModelConfig.

        Returns the ModelConfig or None if not found.
        Direct HF paths (containing '/') are wrapped in a plain ModelConfig.
        """
        if "/" in name:
            validate_hf_path(name)
            if name in self._mappings:
                return self._mappings[name]
            # Try with :latest tag appended (models.json keys include tags)
            normalized = self.normalize_name(name)
            if normalized in self._mappings:
                return self._mappings[normalized]
            # A declared image model (#723) addressed by its repo id instead of
            # its alias: image models are never sniffed, so a marker-less
            # synthetic config would route it as a text model (a wrong 400 on
            # /v1/images, and a full diffusers download before failing on the
            # text paths). First declared match wins.
            # Compare tag-stripped like every other hf_path consumer
            # (``_strip_ollama_tag``; inlined — importing it from the store
            # would be an import cycle).
            for mc in self._mappings.values():
                if mc.is_image and mc.hf_path.partition(":")[0] == name:
                    return mc
            return ModelConfig(hf_path=name)
        validate_model_name(name)
        normalized = self.normalize_name(name)
        # Check aliases first, then mappings
        if normalized in self._aliases:
            canonical = self._aliases[normalized]
            # Direct lookup by canonical model name
            if canonical in self._mappings:
                return self._mappings[canonical]
            # Backward compat: old aliases.json stored hf_path instead of name
            return ModelConfig(hf_path=canonical)
        if normalized in self._mappings:
            return self._mappings[normalized]
        # Try without tag normalization
        if name in self._mappings:
            return self._mappings[name]
        return None

    def is_panel(self, name: str) -> bool:
        """True if *name* resolves to a ``type: "panel"`` entry."""
        return self.normalize_name(name) in self._panels

    def resolve_panel(self, name: str) -> "PanelConfig | None":
        """Resolve *name* to a PanelConfig, or None if it is not a panel."""
        return self._panels.get(self.normalize_name(name))

    def list_panels(self) -> dict[str, "PanelConfig"]:
        """Return all configured panel name → PanelConfig mappings.

        Panels are synthetic (no weights), so they're kept separate from
        ``list_models`` — model-listing surfaces (``/v1/models``, ``/api/tags``,
        the CLI) append these so panels are selectable by clients like opencode.
        """
        return dict(self._panels)

    def is_adapter(self, name: str) -> bool:
        """True if *name* resolves to a ``base:adapter`` entry (issue #362)."""
        return self.normalize_name(name) in self._adapters

    def resolve_adapter(self, name: str) -> "AdapterConfig | None":
        """Resolve *name* to an AdapterConfig, or None if it is not an adapter."""
        return self._adapters.get(self.normalize_name(name))

    def list_adapters(self) -> dict[str, "AdapterConfig"]:
        """Return all configured adapter name → AdapterConfig mappings."""
        return dict(self._adapters)

    def _validate_panels(self) -> None:
        """Drop panels referencing unknown models; warn on judge-in-panel.

        Cross-reference validation runs after all entries are loaded so a
        panel may reference members declared anywhere in the file.
        """
        for name, panel in list(self._panels.items()):
            refs = {panel.classifier, panel.judge} | panel.all_member_names()
            missing = sorted(r for r in refs if self.resolve(r) is None)
            if missing:
                logger.warning(
                    "Dropping panel %r: references unknown models %s",
                    name,
                    missing,
                )
                del self._panels[name]
                continue
            if panel.judge in panel.all_member_names():
                logger.warning(
                    "Panel %r: judge %r is also a panelist; this invites "
                    "self-preference bias.",
                    name,
                    panel.judge,
                )

    def list_models(self) -> dict[str, ModelConfig]:
        """Return all known model name → ModelConfig mappings.

        Aliases take priority over mappings with the same name,
        matching the behavior of ``resolve()``.
        """
        combined: dict[str, ModelConfig] = {}
        # Aliases first (matching resolve() priority)
        for alias_name, canonical in self._aliases.items():
            if canonical in self._mappings:
                combined[alias_name] = self._mappings[canonical]
            else:
                # Backward compat: old aliases.json stored hf_path
                combined[alias_name] = ModelConfig(hf_path=canonical)
        # Then mappings for names not already covered by aliases
        for name, mc in self._mappings.items():
            if name not in combined:
                combined[name] = mc
        return combined

    def add_alias(self, alias: str, source: str):
        """Create an alias from source model."""
        # _aliases mutation + save is lock-free; safe only on the loop (#463).
        assert_loop_thread("ModelRegistry.add_alias")
        validate_model_name(alias)
        alias = self.normalize_name(alias)
        resolved = self.resolve(source)
        if resolved is None:
            raise ValueError(f"Source model '{source}' not found")
        # Store canonical model name (key in _mappings) for deterministic lookup
        source_normalized = self.normalize_name(source)
        if source_normalized in self._mappings:
            self._aliases[alias] = source_normalized
        elif source in self._mappings:
            self._aliases[alias] = source
        else:
            # Source is itself an alias — walk the chain to find the _mappings key
            canonical = source_normalized
            seen: set[str] = set()
            while canonical in self._aliases and canonical not in seen:
                seen.add(canonical)
                canonical = self._aliases[canonical]
            if canonical in self._mappings:
                self._aliases[alias] = canonical
            else:
                # Ultimate fallback: store hf_path
                self._aliases[alias] = resolved.hf_path
        self._save_aliases()

    def add_mapping(
        self,
        name: str,
        hf_path: str,
        *,
        model_config: ModelConfig | None = None,
    ):
        """Add a name → HF path mapping and persist to models.json.

        If *model_config* is provided, its experimental/options/keep_alive
        are stored.  When *model_config* is ``None`` and an existing entry
        already has the same ``hf_path``, the existing entry is preserved
        (avoids erasing per-model config from callers that don't carry it).
        """
        # The mutate-then-save below is a lock-free read-modify-write of
        # _mappings/_dirty_keys; safe only on the loop thread (#463).
        assert_loop_thread("ModelRegistry.add_mapping")
        validate_model_name(name)
        validate_hf_path(hf_path)
        normalized = self.normalize_name(name)
        existing = self._mappings.get(normalized)
        if model_config is not None:
            if model_config.hf_path != hf_path:
                raise ValueError(
                    f"hf_path mismatch: argument {hf_path!r} != "
                    f"model_config.hf_path {model_config.hf_path!r}"
                )
            if existing is not None and existing._extra:
                merged = {**existing._extra, **model_config._extra}
                mc = replace(model_config, _extra=merged)
            else:
                mc = model_config
        else:
            # No rich config supplied — preserve existing entry if hf_path matches
            if existing is not None and existing.hf_path == hf_path:
                return
            if existing is not None:
                mc = replace(existing, hf_path=hf_path)
            else:
                mc = ModelConfig(hf_path=hf_path)
        if existing is not None and existing == mc:
            return  # identical, no save needed
        self._mappings[normalized] = mc
        self._raw_unrecognized.pop(normalized, None)
        self._dirty_keys.add(normalized)
        self._removed_keys.discard(normalized)
        self._save_mappings()

    def add_adapter_mapping(
        self,
        name: str,
        *,
        base: str,
        hf_path: str,
        keep_alive: str | None = None,
    ):
        """Register a ``base:adapter`` entry and persist it (issue #362).

        Used by ``ModelStore.pull_adapter`` so a pulled adapter becomes
        addressable across restarts.
        """
        # Lock-free read-modify-write of _adapters; loop-only (#463).
        assert_loop_thread("ModelRegistry.add_adapter_mapping")
        validate_model_name(name)
        validate_model_name(base)
        validate_hf_path(hf_path)
        normalized = self.normalize_name(name)
        cfg = AdapterConfig(
            name=normalized, base=base, hf_path=hf_path, keep_alive=keep_alive
        )
        if self._adapters.get(normalized) == cfg:
            return
        self._adapters[normalized] = cfg
        self._save_adapters()

    def _save_adapters(self):
        with self._save_lock:
            disk_data = self._read_models_config_for_update()
            if self._adapters:
                disk_data["adapters"] = {
                    cfg.name: cfg.to_entry() for cfg in self._adapters.values()
                }
            else:
                disk_data.pop("adapters", None)
            _atomic_write_json(disk_data, settings.models_config)

    def _normalize_disk_keys(self, loaded: dict[str, Any]) -> dict[str, Any]:
        """Normalize model keys of a loaded models.json to their ``:latest``
        form so removal/overlay (which key by the normalized form) match
        hand-edited untagged entries, instead of leaving a dangling entry or
        writing a duplicate (issue #619). ``adapters`` is a reserved section
        keyed by its colon-named children, not a model — leave it untouched.

        Shared by both disk read-modify-write paths (``_save_mappings_locked``
        and ``_save_adapters`` via ``_read_models_config_for_update``) so they
        agree on the on-disk key form.

        If a file holds both a bare name and its explicit ``:latest`` twin
        (e.g. ``"foo"`` and ``"foo:latest"``), the two collapse to one key.
        The tagged entry wins regardless of file order — matching ``resolve``,
        which normalizes and so already returns the ``:latest`` entry — instead
        of letting dict-iteration order silently pick a winner.
        """
        out: dict[str, Any] = {}
        tagged: set[str] = set()  # keys claimed by an explicit `:latest` form
        for dk, dv in loaded.items():
            if dk == "adapters":
                out[dk] = dv
                continue
            nk = self.normalize_name(dk)
            if dk == nk:  # already tagged — always wins
                out[nk] = dv
                tagged.add(nk)
            elif nk not in tagged:  # bare form — only if no tagged twin present
                out[nk] = dv
        return out

    def _read_models_config_for_update(self) -> dict[str, Any]:
        """Read models.json as a dict for a read-modify-write, or {} if absent.

        Refuses (raises ``ModelsConfigError``) when the file exists but is
        unreadable/non-object, mirroring ``_save_mappings_locked`` so an
        adapter save never clobbers a user's config.
        """
        if not settings.models_config.exists():
            return {}
        try:
            with open(settings.models_config) as f:
                loaded = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            raise ModelsConfigError(
                f"Refusing to overwrite {settings.models_config}: existing "
                f"file is unreadable ({exc}). Fix or remove the file and retry."
            ) from exc
        if not isinstance(loaded, dict):
            raise ModelsConfigError(
                f"Refusing to overwrite {settings.models_config}: existing "
                f"file is not a JSON object (got {type(loaded).__name__})."
            )
        return self._normalize_disk_keys(loaded)

    def _save_mappings(self):
        with self._save_lock:
            self._save_mappings_locked()

    def _save_mappings_locked(self):
        # The lock is defensive — it serializes disk I/O but does not cover
        # dict mutations in add_mapping/remove. This is safe today because
        # all callers run on the single-threaded asyncio event loop. If
        # multi-threaded access is ever needed, the lock must be expanded
        # to cover all _mappings/_dirty_keys/_removed_keys mutations.
        #
        # Snapshot dirty/removed sets so only keys visible at flush-start are
        # cleared afterward; additions arriving after the snapshot survive.
        dirty_snapshot = set(self._dirty_keys)
        removed_snapshot = set(self._removed_keys)

        # Re-read disk state as base to preserve external edits (e.g. user
        # editing models.json while the server is running).
        disk_data: dict[str, Any] = {}
        disk_read_ok = False
        file_exists = settings.models_config.exists()
        if file_exists:
            try:
                with open(settings.models_config) as f:
                    loaded = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                # Refuse to overwrite an unreadable on-disk file — silently
                # rewriting it from in-memory state would clobber the
                # user's config. Surface the error to the caller (a model
                # load, pull, or auto-register).
                raise ModelsConfigError(
                    f"Refusing to overwrite {settings.models_config}: "
                    f"existing file is unreadable ({exc}). Fix or remove "
                    f"the file and retry."
                ) from exc
            if not isinstance(loaded, dict):
                raise ModelsConfigError(
                    f"Refusing to overwrite {settings.models_config}: "
                    f"existing file is not a JSON object (got "
                    f"{type(loaded).__name__})."
                )
            # Normalize on-disk keys (issue #619) — shared with the adapter
            # save path so both agree on the `:latest`-tagged form.
            disk_data = self._normalize_disk_keys(loaded)
            disk_read_ok = True

        if not disk_read_ok and self._mappings:
            # File was missing — write full in-memory state to avoid
            # silently dropping live entries. Removed keys are already
            # absent from _mappings (remove() pops them), so they won't
            # reappear. dirty/removed snapshots are not needed here.
            disk_data = {k: v.to_entry() for k, v in self._mappings.items()}
        else:
            # Remove explicitly deleted keys
            for key in removed_snapshot:
                disk_data.pop(key, None)

            # Overlay only keys that were modified in this process.
            # For dirty keys, the in-memory state is authoritative for known
            # fields (hf_path, experimental, options, etc.) — external edits
            # to those fields are overwritten. Unknown extra keys from the
            # disk entry ARE merged so user-added keys survive.
            for k in dirty_snapshot:
                if k in self._mappings:
                    mc = self._mappings[k]
                    disk_entry = disk_data.get(k)
                    if isinstance(disk_entry, dict):
                        disk_extras = {
                            ek: ev
                            for ek, ev in disk_entry.items()
                            if ek not in _KNOWN_CONFIG_KEYS
                        }
                        if disk_extras:
                            merged = {**mc._extra, **disk_extras}
                            mc = replace(mc, _extra=merged)
                    disk_data[k] = mc.to_entry()

        # Preserve unrecognized entries (forward/backward compatibility).
        # These may be valid entries written by a newer version. Only inject
        # when the disk file was unreadable (recovery) — if the file was read
        # successfully and an entry is absent, the user intentionally removed it.
        if not disk_read_ok:
            for k, v in self._raw_unrecognized.items():
                if k not in disk_data:
                    disk_data[k] = v

        _atomic_write_json(disk_data, settings.models_config)
        # Only clear the keys we actually flushed — concurrent additions
        # that arrived after the snapshot are preserved for the next save.
        self._dirty_keys -= dirty_snapshot
        self._removed_keys -= removed_snapshot

    def alias_chain(self, name: str) -> list[str]:
        """Names visited resolving *name* through aliases (normalized),
        starting with *name* itself. Loop thread only."""
        current = self.normalize_name(name)
        chain = [current]
        while current in self._aliases:
            current = self._aliases[current]
            if current in chain:
                break
            chain.append(current)
        return chain

    def promote_aliases_of(self, name: str) -> list[str]:
        """Turn aliases of the mapping *name* into standalone entries with the
        same config, so removing *name* doesn't leave them dangling (#760).

        Returns the promoted alias names. Loop thread only.
        """
        assert_loop_thread("ModelRegistry.promote_aliases_of")
        normalized = self.normalize_name(name)
        mc = self._mappings.get(normalized)
        if mc is None:
            return []
        dependents = [
            alias
            for alias in list(self._aliases)
            if alias != normalized and normalized in self.alias_chain(alias)[1:]
        ]
        if not dependents:
            return []
        # Snapshot everything the promotion touches, so a failed write can
        # put memory back in line with what's on disk (#769 review).
        _absent = object()
        snapshot = {
            alias: (
                self._aliases[alias],
                self._mappings.get(alias, _absent),
                self._raw_unrecognized.get(alias, _absent),
                alias in self._dirty_keys,
                alias in self._removed_keys,
            )
            for alias in dependents
        }

        def _restore(*, mappings_too: bool) -> None:
            for alias, (target, mapping, raw, dirty, removed) in snapshot.items():
                self._aliases[alias] = target
                if not mappings_too:
                    continue
                if mapping is _absent:
                    self._mappings.pop(alias, None)
                else:
                    self._mappings[alias] = mapping
                if raw is not _absent:
                    self._raw_unrecognized[alias] = raw
                (self._dirty_keys.add if dirty else self._dirty_keys.discard)(alias)
                (self._removed_keys.add if removed else self._removed_keys.discard)(
                    alias
                )

        for alias in dependents:
            del self._aliases[alias]
            self._mappings[alias] = mc
            self._raw_unrecognized.pop(alias, None)
            self._dirty_keys.add(alias)
            self._removed_keys.discard(alias)
        # Mappings first: the reverse order could drop the names from
        # aliases.json before models.json gained them, orphaning them after a
        # restart. Either write failing restores memory to match disk and
        # re-raises, so the caller never goes on to remove *name* — the
        # aliases still need it.
        try:
            self._save_mappings()
        except Exception:
            # Nothing reached disk: undo the whole promotion.
            _restore(mappings_too=True)
            raise
        try:
            self._save_aliases()
        except Exception:
            # models.json has the standalone entries, aliases.json still the
            # aliases (which resolve() prefers): restore just the aliases.
            # The mapping bookkeeping is deliberately left as is — the
            # successful _save_mappings() above already made _mappings,
            # _dirty_keys, _removed_keys and _raw_unrecognized describe what
            # models.json now holds, so rolling them back would desync memory
            # from disk.
            _restore(mappings_too=False)
            raise
        return dependents

    def remove(self, name: str):
        """Remove a model alias, mapping, or adapter."""
        # Lock-free pop-then-save of _aliases/_mappings/_adapters; loop-only (#463).
        assert_loop_thread("ModelRegistry.remove")
        validate_model_name(name)
        normalized = self.normalize_name(name)
        if self._adapters.pop(normalized, None) is not None:
            self._save_adapters()
            return
        if self._aliases.pop(normalized, None) is not None:
            self._save_aliases()
        raw_removed = self._raw_unrecognized.pop(normalized, None)
        if self._mappings.pop(normalized, None) is not None or raw_removed is not None:
            self._removed_keys.add(normalized)
            self._dirty_keys.discard(normalized)
            self._save_mappings()

    def search(self, query: str, max_results: int = 5) -> list[tuple[str, str]]:
        """Fuzzy search models by name. Returns [(name, hf_path), ...]."""
        if not query or len(query) > 200:
            return []
        all_models = self.list_models()
        all_names = list(all_models.keys())
        # Map each base name (without tag) to all full names that share it
        base_to_full: dict[str, list[str]] = {}
        for n in all_names:
            base_to_full.setdefault(n.split(":")[0], []).append(n)
        # Deduplicated candidate list: full names + base names
        candidates = list(dict.fromkeys(all_names + list(base_to_full.keys())))
        matches = difflib.get_close_matches(
            query, candidates, n=max(max_results * 4, 20), cutoff=0.4
        )
        seen: set[str] = set()
        results: list[tuple[str, str]] = []
        for m in matches:
            # Expand base name matches to all full names
            full_names = base_to_full.get(m, [m])
            for full in full_names:
                if full not in seen and full in all_models:
                    seen.add(full)
                    results.append((full, all_models[full].hf_path))
        return results[:max_results]

    def _save_aliases(self):
        _atomic_write_json(self._aliases, self._aliases_path)
