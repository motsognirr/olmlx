"""KV-cache memory budget estimation and prompt tokenization helpers (extracted from inference.py)."""

import logging
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    pass

try:
    from mlx_lm.models.cache import (
        KVCache,
        RotatingKVCache,
        make_prompt_cache,
        trim_prompt_cache,
    )
    from mlx_lm.utils import common_prefix_len as _find_common_prefix
except ImportError:  # pragma: no cover
    make_prompt_cache = None  # type: ignore[assignment]
    trim_prompt_cache = None  # type: ignore[assignment]
    KVCache = None  # type: ignore[assignment]
    RotatingKVCache = None  # type: ignore[assignment]
    _find_common_prefix = None  # type: ignore[assignment]
    logging.getLogger(__name__).warning(
        "mlx-lm prompt cache imports unavailable — prompt caching disabled"
    )

try:
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
except ImportError:  # pragma: no cover
    make_sampler = None  # type: ignore[assignment]
    make_logits_processors = None  # type: ignore[assignment]
    logging.getLogger(__name__).warning(
        "mlx-lm sample_utils unavailable (mlx-lm < 0.30.7?) — sampler/logits_processors disabled"
    )

# Logits processors / decoding-output filters were extracted to a focused
# module (#454); re-exported here so existing call sites and the tests that
# import them from ``applerum.engine.inference`` keep working.
from applerum.engine.logits_processors import (
    _GPT_OSS_STRUCTURAL_TOKENS as _GPT_OSS_STRUCTURAL_TOKENS,
    _resolve_model_vocab_size as _resolve_model_vocab_size,
)

# Chat-template application + message normalization were extracted to a focused
# module (#454); re-exported here so existing call sites and the tests that
# import them from ``applerum.engine.inference`` keep working.
from applerum.engine.chat_templating import (
    _message_boundary_token_ids as _message_boundary_token_ids,
    _NATIVE_TOOL_HINT as _NATIVE_TOOL_HINT,
)


PREFILL_CHUNK_TOKENS = 2048
"""Tokens per prefill ``model()`` call: mlx-lm ``generate_step``'s
``prefill_step_size`` default, also used by the checkpoint path's segmented
drive. A ``RotatingKVCache`` holds up to ``max_size - 1 + chunk`` tokens while
prefilling, so the KV estimate charges its window plus one chunk (#762)."""


def _parse_kv_eviction(spec: str) -> tuple[int, int]:
    """Split an ``APPLERUM_KV_EVICTION`` value like ``"4:512"`` into
    ``(sink, window)`` (#505). Lives next to the estimate that uses it;
    ``applerum.engine.inference`` re-exports it."""
    if not isinstance(spec, str):
        raise TypeError(f"kv_eviction={spec!r} must be a string")
    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(f"kv_eviction={spec!r} must be '<sink>:<window>'")
    try:
        sink, window = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(
            f"Invalid kv_eviction={spec!r}. Sink and window must be integers "
            f"(e.g. '4:512')."
        ) from exc
    if sink < 0:
        raise ValueError(f"Invalid kv_eviction={spec!r}: sink must be >= 0.")
    if window < 1:
        raise ValueError(f"Invalid kv_eviction={spec!r}: window must be >= 1.")
    return sink, window


MEMORY_SAFETY_FACTOR = 1.3
"""Safety multiplier for KV cache memory estimates (Bug #125).

Metal alignment, intermediate buffers, and allocator overhead can cause actual
memory usage to exceed the raw 2-bytes-per-element calculation by 20-30%.
"""


logger = logging.getLogger(__name__)


def _parse_kv_cache_quant_kv(spec: str) -> tuple[str, int, int]:
    """Split an ``APPLERUM_KV_CACHE_QUANT`` value like ``"spectral:4"`` or
    ``"kvarn:k4v2"`` (#748) into ``(method, key_bits, value_bits)``.
    Symmetric methods report the same width for K and V. Format is validated
    at config load time. ``spectral-qa`` (#749) differs from ``spectral``
    only in calibration, so it reports the ``spectral`` codec."""
    method, bits_str = spec.split(":")
    if method == "spectral-qa":
        method = "spectral"
    if method == "kvarn":
        from applerum.config import parse_kvarn_bits

        key_bits, value_bits = parse_kvarn_bits(bits_str)
        return method, key_bits, value_bits
    return method, int(bits_str), int(bits_str)


def estimate_kv_cache_bytes(
    model: Any,
    num_tokens: int,
    *,
    kv_cache_quant: str | None = None,
    kv_eviction: str | None = None,
) -> int:
    """Estimate KV cache memory for a given number of tokens.

    Formula: sum_over_attn_layers(2 * kv_heads_i * head_dim) * num_tokens * bytes_per_element * MEMORY_SAFETY_FACTOR

    When *kv_cache_quant* is set (e.g. ``"turboquant:4"``), each layer's
    per-head bytes are scaled by its *live-generation* footprint relative to
    fp16 (``_quant_ratio``): packed indices + side data, plus — for the
    TurboQuant family (``turboquant``/``kvarn``) — the full-precision dequant
    side buffer they keep resident while generating. Layers whose head dim
    the codec can't take stay fp16.

    When *kv_eviction* is set (e.g. ``"4:512"``, #505), ``num_tokens`` is
    capped at ``sink + window + PREFILL_CHUNK_TOKENS`` — the peak a bounded
    ``RotatingKVCache`` holds while prefilling (#762's formula). Gated the
    same way the cache factory is gated: the default layout must be
    all-plain full attention (or layout introspection must be unavailable,
    trusting a caller that already made the gate's probe) AND
    ``kv_cache_quant`` must be unset — quant wins over eviction (#505), so a
    dual-configured call stays on the full horizon. Charging the full
    prompt+generation horizon for a bounded cache would 503 exactly the
    over-window prompts eviction exists to serve (#755 review); speculative
    and distributed requests never receive the bounded cache, so their
    callers pass ``None`` and stay on the horizon. The MLA early return
    below stays uncapped: its compressed layout isn't the all-plain probe
    the conversion runs on, and overestimating there is safe.

    For NAS models (e.g. nemotron-nas) that have per-layer variable attention
    (some layers are no-op with self_attn=None, and KV head counts vary per
    layer), we introspect model.model.layers to count only actual attention
    layers and read their n_kv_heads.  Falls back to args-based estimation
    when layer introspection isn't possible.
    """
    if num_tokens <= 0:
        return 0

    # MLA models use a different cache layout; KV quantization does not
    # apply there (see the early return below).

    # mlx-lm text models: model.args
    # mlx-vlm vision-language models: model.language_model.args or .config
    # Wrapper args (e.g. Qwen3_5_MoE ModelArgs) carry only a ``text_config``
    # dict; the real attention fields live on ``model.language_model.args``.
    args = getattr(model, "args", None)
    args_owner: Any = model
    is_wrapper = (
        args is not None
        and hasattr(args, "text_config")
        and not hasattr(args, "num_attention_heads")
        and not hasattr(args, "kv_lora_rank")
    )
    if args is None or is_wrapper:
        lang_model = getattr(model, "language_model", None)
        inner_args = None
        if lang_model is not None:
            inner_args = getattr(lang_model, "args", None) or getattr(
                lang_model, "config", None
            )
        if inner_args is not None:
            args = inner_args
            args_owner = lang_model
        elif is_wrapper:
            # Fail loudly — otherwise we'd fall through to args.num_attention_heads
            # on the wrapper itself and crash with an opaque AttributeError.
            raise AttributeError(
                "model.args is a text_config wrapper but could not resolve "
                "inner attention config (model.language_model missing or has "
                "no 'args'/'config')"
            )
    if args is None:
        args = getattr(model, "config", None)
    if args is None:
        raise AttributeError(
            "Model has no 'args' attribute (checked model.args, "
            "model.language_model.args/config, model.config)"
        )

    # MLA (Multi-head Latent Attention) models like DeepSeek V3 compress the
    # KV cache to (kv_lora_rank + qk_rope_head_dim) per layer instead of
    # (2 * num_kv_heads * head_dim).  Detect via kv_lora_rank in model args.
    kv_lora_rank = getattr(args, "kv_lora_rank", None)
    if isinstance(kv_lora_rank, int) and kv_lora_rank > 0:
        qk_rope_head_dim = getattr(args, "qk_rope_head_dim", 0)
        num_layers = args.num_hidden_layers
        bytes_per_element = 2  # float16/bfloat16
        # MLA stores compressed_kv (kv_lora_rank dims) as keys and
        # k_pe (qk_rope_head_dim dims) as values, each with 1 effective head.
        per_token = 2 * (kv_lora_rank + qk_rope_head_dim)
        # MLA hybrids (GigaChat 4) list their attention layers; the others
        # are Gated DeltaNet, whose state doesn't grow with the prompt.
        full_attention = getattr(args, "full_attention_layers", None)
        if isinstance(full_attention, (list, tuple)) and full_attention:
            num_layers = len(full_attention)
        elements = num_layers * per_token
        # A sparse-attention indexer caches its keys beside the latents, on
        # every attention layer not listed as dense.
        index_head_dim = getattr(args, "index_head_dim", None)
        if getattr(args, "index_topk", None) and isinstance(index_head_dim, int):
            dense = getattr(args, "dense_attention_layers", None)
            n_dense = 0
            # Only a dense layer that is an attention layer has an indexer
            # to leave out; counting any other would undercharge.
            if isinstance(dense, (list, tuple)) and isinstance(
                full_attention, (list, tuple)
            ):
                n_dense = len(set(dense) & set(full_attention))
            elements += (num_layers - n_dense) * index_head_dim
        raw = elements * num_tokens * bytes_per_element
        return int(raw * MEMORY_SAFETY_FACTOR)

    num_heads = args.num_attention_heads
    head_dim = (
        args.head_dim if hasattr(args, "head_dim") else args.hidden_size // num_heads
    )
    bytes_per_element = 2  # float16/bfloat16

    def _quant_ratio(layer_head_dim: int) -> float:
        """Live-generation bytes for one K+V entry at ``layer_head_dim``,
        relative to fp16. Computed per layer because the cache factories
        decide per layer: a head dim the codec can't take keeps a plain fp16
        ``KVCache`` (ratio 1.0)."""
        if kv_cache_quant is None:
            return 1.0
        method, key_bits, value_bits = _parse_kv_cache_quant_kv(kv_cache_quant)
        fp16_per_entry = layer_head_dim * bytes_per_element
        if method in ("turboquant", "kvarn"):
            # TurboQuant-family caches (KVarNKVCache subclasses
            # TurboQuantKVCache) hold the packed state AND a full-precision
            # dequant side buffer for the whole history while generating —
            # shed only when the cache is stored. This estimate gates live
            # generation, so it must charge both: the packed size alone
            # admitted prompts ~5x too large, OOMing Metal mid-prefill instead
            # of a clean MemoryError/400 (#748 review). Live TurboQuant is
            # therefore slightly *above* fp16; its compression applies to the
            # stored (between-turn) cache.
            if method == "kvarn":
                from applerum.engine.kvarn import choose_tile

                tile = choose_tile(layer_head_dim)
                if tile is None:
                    return 1.0
                side = 8 * (layer_head_dim // tile)  # f32 (mean, scale)/tile
            else:
                if layer_head_dim % (8 // key_bits) != 0:
                    return 1.0
                side = 4  # f32 norm
            k_entry = layer_head_dim // (8 // key_bits) + side + fp16_per_entry
            v_entry = layer_head_dim // (8 // value_bits) + side + fp16_per_entry
            return (k_entry + v_entry) / (2 * fp16_per_entry)
        if method == "spectral":
            # SpectralQuant: two packed regimes (semantic + tail) + float32 norm
            # Conservative estimate using avg_bits (actual varies per head).
            # Dequantizes on read — no resident side buffer.
            return (layer_head_dim // (8 // key_bits) + 4) / fp16_per_entry
        if method == "shard":
            # ShardQuant: PCA-basis-projected packed indices + float32 norm.
            # Rank truncation makes the real footprint smaller than this, so
            # the turboquant-style estimate is a safe upper bound — but still
            # far below fp16. Without it, shard-quant models were estimated at
            # full fp16 KV size, 503-ing long prompts that would actually fit
            # (#634).
            return (layer_head_dim // (8 // key_bits) + 4) / fp16_per_entry
        return 1.0

    # The cache layout the factories actually build (#762): only plain
    # ``KVCache`` entries get quantized — rotating (sliding) entries and
    # model-specific subclasses (Qwen3.8's ``QSAKVCache``) stay fp16 — and a
    # rotating entry is bounded by its own size, not by what ``self_attn``
    # reports. Lazy import: ``turboquant_cache`` imports mlx-lm
    # unconditionally, and this module degrades without it.
    try:
        from applerum.engine.turboquant_cache import _is_plain_kv_cache
    except ImportError:
        # No mlx-lm: estimate without a layout, as before #762.
        layout = None
        _is_plain_kv_cache = None  # type: ignore[assignment]
    else:
        layout = _default_cache_layout(args_owner)
    # Whether a layer with no layout entry is quantized: without a layout
    # mlx-lm builds a plain ``KVCache`` per layer (yes); with an all-plain
    # layout every cache is (yes); with a mixed layout that couldn't be mapped
    # onto the layers it's unknown, so never charge such a layer below fp16.
    # Entry types only matter under ``kv_cache_quant``; checking them
    # otherwise would resolve mlx-vlm's cache class on the event loop for
    # every text-only preflight.
    unmapped_quantized: bool | None = (
        True
        if kv_cache_quant is None
        or layout is None
        or all(_is_plain_kv_cache(e) for e in layout)
        else None
    )

    # #755 review: kv_eviction bounds the cache the request will actually
    # run with, so cap the charged horizon — but only where the bounded
    # RotatingKVCache is really built (same all-plain/hybrid rule the cache
    # factory applies; layout introspection unavailable ⇒ trust the caller,
    # which passed ``kv_eviction`` only after its own layout probe). A
    # hybrid layout here means the probe that admitted this spec can't have
    # taken it, so keep the (conservative) full horizon. The factory's
    # "KV quant wins over eviction" precedence is encoded here too: with
    # both configured the built cache is the quant one (unbounded), so no
    # cap — a future caller passing both can never get a compound
    # under-estimate (#755 round-4 review).
    if (
        kv_eviction is not None
        and kv_cache_quant is None
        and (layout is None or all(_is_plain_kv_cache(e) for e in layout))
    ):
        try:
            sink, window = _parse_kv_eviction(kv_eviction)
        except (ValueError, TypeError):
            # The spec format is validated at config load; a malformed one
            # just means no cap — the conservative full-horizon charge stands.
            pass
        else:
            num_tokens = min(num_tokens, sink + window + PREFILL_CHUNK_TOKENS)

    def _layer_bytes(
        kv_heads: int, layer_head_dim: int, entry: Any, window: int | None
    ) -> float:
        """Peak bytes for one layer's cache. ``window`` is the sliding cap
        derived from ``self_attn``; a layout ``entry`` overrides it."""
        if entry is not None:
            window = None
            if _is_rotating_cache(entry):
                size = getattr(entry, "max_size", None)
                window = size if isinstance(size, int) and size > 0 else None
        if window is None:
            tokens = num_tokens
        else:
            tokens = min(num_tokens, window + PREFILL_CHUNK_TOKENS)
        if kv_cache_quant is None:
            ratio = 1.0
        elif entry is not None:
            ratio = _quant_ratio(layer_head_dim) if _is_plain_kv_cache(entry) else 1.0
        elif unmapped_quantized:
            ratio = _quant_ratio(layer_head_dim)
        else:
            ratio = max(_quant_ratio(layer_head_dim), 1.0)
        return 2 * kv_heads * layer_head_dim * tokens * bytes_per_element * ratio

    # Try layer introspection for NAS/variable-attention/hybrid models.
    # ``args_owner`` was set above to the component whose args we resolved
    # (model.language_model for VLMs/wrappers, else model) so we introspect
    # the correct layer tree and avoid hitting a vision encoder.
    inner = getattr(args_owner, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if isinstance(layers, (list, tuple)) and len(layers) > 0:
        # Per-layer accounting for hybrid attention (e.g. Gemma 4): some
        # layers may use sliding-window attention with a different
        # n_kv_heads/head_dim and a hard cap on cache depth, while others
        # use full attention with their own dimensions.
        sliding_window = getattr(args, "sliding_window", None)
        # Entry ``i`` belongs to layer ``i``. That mapping is only verifiable
        # for a layout with exactly one entry per layer, or a prefix whose
        # missing tail is explicitly flagged KV-shared (Gemma 4). Anything
        # else — Nemotron-NAS's ``make_cache`` skips its no-op layers — could
        # misalign and undercount, letting the preflight admit an OOM, so the
        # per-layer walk ignores it.
        layer_layout = layout
        if layer_layout is not None and len(layer_layout) != len(layers):
            if len(layer_layout) > len(layers) or not all(
                _is_kv_shared_attn(getattr(layer, "self_attn", None))
                for layer in layers[len(layer_layout) :]
            ):
                layer_layout = None
        raw_total = 0.0
        found_attn_layer = False
        introspection_complete = True
        for i, layer in enumerate(layers):
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is None:
                continue  # no-op attention layer — no KV cache
            if _is_kv_shared_attn(self_attn):
                continue  # reads an earlier layer's cache, owns none
            entry = layer_layout[i] if layer_layout is not None else None
            layer_kv_heads = getattr(self_attn, "n_kv_heads", None)
            if not isinstance(layer_kv_heads, int):
                # Try alternate attribute name (e.g. Qwen3-Next uses
                # "num_key_value_heads" instead of "n_kv_heads")
                layer_kv_heads = getattr(self_attn, "num_key_value_heads", None)
            if not isinstance(layer_kv_heads, int):
                # Standard model — fall back to args
                introspection_complete = False
                break
            found_attn_layer = True
            # Per-layer head_dim falls back to the global head_dim if the
            # attention module doesn't expose its own as an int (most
            # uniform models).  isinstance check guards against test
            # MagicMocks auto-creating non-numeric attributes.
            attn_head_dim = getattr(self_attn, "head_dim", None)
            layer_head_dim = (
                attn_head_dim if isinstance(attn_head_dim, int) else head_dim
            )
            # Without a layout entry, sliding-window attention is read off
            # ``self_attn``.  Use `is True` to avoid being fooled by truthy
            # MagicMocks in tests; production code sets a literal bool.
            # Prefer a per-layer window if exposed (defensive — Gemma 4 today
            # shares a single window across all sliding layers via args, but
            # a future model could expose heterogeneous windows).
            is_sliding = getattr(self_attn, "is_sliding", None) is True
            layer_sw: int | None = None
            for attr in ("sliding_window_size", "sliding_window"):
                v = getattr(self_attn, attr, None)
                if isinstance(v, int) and v > 0:
                    layer_sw = v
                    break
            if layer_sw is None and isinstance(sliding_window, int):
                layer_sw = sliding_window
            if is_sliding and layer_sw is None and entry is None:
                # A sliding-window layer with no resolvable window size
                # falls through to a full-prompt estimate (safe overestimate
                # — won't cause OOM, just a spurious 503 on long prompts).
                # Log so the condition is diagnosable without a debugger.
                logger.debug(
                    "Layer %d reports is_sliding=True but no window size "
                    "found on self_attn or args; using full token count for "
                    "KV estimation (safe overestimate)",
                    getattr(self_attn, "layer_idx", -1),
                )
            raw_total += _layer_bytes(
                layer_kv_heads,
                layer_head_dim,
                entry,
                layer_sw if is_sliding else None,
            )
        # Only trust introspection when every encountered layer reported its
        # KV heads.  found_attn_layer == False likely means the attention
        # module uses a different attribute name (e.g. "attention" instead of
        # "self_attn"); fall through to the args-based estimate in that case.
        if introspection_complete and found_attn_layer:
            return int(raw_total * MEMORY_SAFETY_FACTOR)

    # Fallback: uniform per-layer dims from args.
    num_kv_heads = getattr(args, "num_key_value_heads", num_heads)
    if layout is not None:
        # One charge per cache the model actually builds — KV-shared layers
        # own none, and only plain entries are quantized. With no per-layer
        # dims, charge every entry the largest the config declares (Gemma 4's
        # full-attention layers use ``global_head_dim``/
        # ``num_global_key_value_heads``), so dropping the shared layers can't
        # turn the old overcount into an undercount. The dims are uniform, so
        # the entry-to-layer alignment doesn't matter.
        fb_kv_heads = _max_int(
            num_kv_heads, getattr(args, "num_global_key_value_heads", None)
        )
        fb_head_dim = _max_int(head_dim, getattr(args, "global_head_dim", None))
        raw = sum(
            _layer_bytes(fb_kv_heads, fb_head_dim, entry, None) for entry in layout
        )
        return int(raw * MEMORY_SAFETY_FACTOR)
    num_layers = args.num_hidden_layers
    raw = num_layers * 2 * num_kv_heads * head_dim * num_tokens * bytes_per_element
    return int(raw * _quant_ratio(head_dim) * MEMORY_SAFETY_FACTOR)


def _max_int(base: int, other: Any) -> int:
    """``max(base, other)``, ignoring a non-int ``other`` (unset config
    fields are ``None``; test MagicMocks are not ints)."""
    return max(base, other) if isinstance(other, int) else base


def _default_cache_layout(model: Any) -> list | None:
    """``turboquant_cache.default_cache_layout`` — the layout every KV-quant
    factory starts from — or ``None`` when it's unavailable.

    Building it is cheap (~2 µs on Gemma 4 E2B): the caches are empty until
    the first forward. Unlike the factories, a failing ``make_cache`` only
    degrades the estimate to per-layer introspection; it never fails it.
    """
    from applerum.engine.turboquant_cache import default_cache_layout

    try:
        layout = default_cache_layout(model)
    except Exception:
        logger.debug("make_cache() failed; estimating from layers", exc_info=True)
        return None
    # An empty layout would zero the args fallback and disable the preflight.
    return layout or None


def _has_cache_class(cache: Any, name: str) -> bool:
    """Whether ``cache``'s class or any base is named ``name``. By name so
    mlx-vlm's cache classes (which don't subclass mlx-lm's) match too."""
    return any(cls.__name__ == name for cls in type(cache).__mro__)


def _is_rotating_cache(cache: Any) -> bool:
    """True for a sliding-window ``RotatingKVCache`` layer cache."""
    return _has_cache_class(cache, "RotatingKVCache")


def _is_pure_rotating_cache(cache: list) -> bool:
    """True iff the cache is a sliding-window layout (has a
    ``RotatingKVCache``) with no ``ArraysCache`` (GatedDeltaNet/SSM) layers:
    gpt-oss, Step-3.5, Gemma 3/4. Mixed Rotating+Arrays layouts (Qwen3-Next)
    return False.

    Speculative cache reuse (#421) skips these layouts: it has not been
    verified with rotating layers. They used to be prefilled in one
    ``model()`` call everywhere, on the theory that a split corrupts windowed
    attention. That theory dates from when the checkpoint drive prefilled on
    the wrong Metal stream (#414, fixed in #415). On the generation stream a
    chunked prefill matches one forward to bf16 noise. Pure Python, so
    ``speculative`` can import it without mlx-lm.
    """
    return any(_is_rotating_cache(layer) for layer in cache) and not any(
        _has_cache_class(layer, "ArraysCache") for layer in cache
    )


def _is_kv_shared_attn(self_attn: Any) -> bool:
    """A KV-shared attention module (Gemma 4) reads an earlier layer's cache
    and owns none. mlx-lm marks it ``has_kv=False``, mlx-vlm
    ``is_kv_shared_layer=True``. Identity checks so MagicMock layers aren't
    mistaken for shared ones."""
    return (
        getattr(self_attn, "has_kv", None) is False
        or getattr(self_attn, "is_kv_shared_layer", None) is True
    )


def tokenize_for_cache(tokenizer: Any, prompt_text: str) -> list[int]:
    """Tokenize prompt text matching stream_generate's tokenization logic.

    Must exactly replicate the BOS heuristic in mlx_lm.generate.stream_generate
    to avoid token sequence divergence (which would cause every request to be a
    cache miss).  stream_generate uses ``bos_token is None``, NOT ``not bos_token``.
    """
    bos = getattr(tokenizer, "bos_token", None)
    add_special = bos is None or not prompt_text.startswith(bos)
    return tokenizer.encode(prompt_text, add_special_tokens=add_special)


def build_context_input_tokens(
    tokenizer: Any, prompt_text: str, context: list[int] | None
) -> list[int]:
    """Build the full input token sequence for Ollama ``/api/generate`` context.

    Tokenizes *prompt_text* (via :func:`tokenize_for_cache`, so the ids match
    what generation would produce for the string) and, when *context* is a
    non-empty prior token sequence, prepends it — the legacy Ollama
    stateless-continuation mechanism (issue #656).  A leading BOS on the fresh
    prompt is dropped when *context* is supplied so the concatenated sequence
    doesn't repeat the sequence-initial BOS (whether the BOS came from
    ``add_special_tokens`` or from a chat template that emits it as literal
    text — both surface as ``bos_token_id`` at position 0).
    """
    prompt_tokens = tokenize_for_cache(tokenizer, prompt_text)
    if not context:
        return prompt_tokens
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and prompt_tokens and prompt_tokens[0] == bos_id:
        prompt_tokens = prompt_tokens[1:]
    return list(context) + prompt_tokens


# config.json keys that declare a model's positional window, across the HF
# architectures mlx-lm/mlx-vlm serve (GPT-2 ``n_positions``, MPT
# ``max_seq_len``, ChatGLM ``seq_length``, ...).
_CONTEXT_LENGTH_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "max_sequence_length",
    "seq_length",
    "n_ctx",
)
# RoPE-scaling types whose ``factor`` multiplies the positional window.
_WINDOW_EXTENDING_ROPE_TYPES = ("yarn", "linear", "dynamic")
# transformers reports ``int(1e30)`` for "no limit"; anything this large is
# not a real window.
_TOKENIZER_MAX_LENGTH_SENTINEL = 10_000_000


def _positive_int(value: Any) -> int | None:
    # bool is an int subclass; a ``true`` in config.json is not a length.
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0 and value.is_integer():
        return int(value)
    return None


def _config_context_candidates(cfg: dict) -> list[int]:
    out: list[int] = []
    mpe = None
    for key in _CONTEXT_LENGTH_KEYS:
        v = _positive_int(cfg.get(key))
        if v is not None:
            out.append(v)
            if key == "max_position_embeddings":
                mpe = v
    # A window-extending RoPE-scaling block (``rope_parameters`` in newer
    # transformers) can push the window past ``max_position_embeddings`` —
    # Qwen2.5's recommended YaRN block keeps 32768 there and adds factor=4.
    # Other types (``llama3``, ``longrope``, ...) already report the extended
    # window in ``max_position_embeddings``; their ``factor`` isn't a window
    # multiplier (Llama 3.2: 32 x 8192 = 262144 vs a real 131072), so only the
    # extending types contribute a candidate.
    for scaling_key in ("rope_scaling", "rope_parameters"):
        scaling = cfg.get(scaling_key)
        if not isinstance(scaling, dict):
            continue
        factor = scaling.get("factor")
        if isinstance(factor, bool) or not isinstance(factor, (int, float)):
            continue
        if factor <= 1:
            continue
        rope_type = scaling.get("rope_type") or scaling.get("type")
        if rope_type not in _WINDOW_EXTENDING_ROPE_TYPES:
            continue
        original = _positive_int(scaling.get("original_max_position_embeddings"))
        if original is not None:
            out.append(int(original * factor))
        elif mpe is not None:
            out.append(int(mpe * factor))
    return out


def resolve_context_length(config: dict | None, tokenizer: Any = None) -> int | None:
    """Return the model's context window in tokens, or None when unknown.

    Considers the top-level config.json, a nested ``text_config`` (VLMs and
    multimodal wrappers), RoPE-scaling extensions, and the tokenizer's
    ``model_max_length``, returning the **largest** declared limit. The value
    backs a hard request rejection (#715), so it errs permissive: a prompt is
    only refused when it is beyond every limit the model declares.
    """
    candidates: list[int] = []
    if isinstance(config, dict):
        candidates.extend(_config_context_candidates(config))
        text_cfg = config.get("text_config")
        if isinstance(text_cfg, dict):
            candidates.extend(_config_context_candidates(text_cfg))
    tok_max = _positive_int(getattr(tokenizer, "model_max_length", None))
    if tok_max is not None and tok_max < _TOKENIZER_MAX_LENGTH_SENTINEL:
        candidates.append(tok_max)
    return max(candidates) if candidates else None
