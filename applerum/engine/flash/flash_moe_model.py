"""Flash MoE model wrapper.

Wraps an mlx-lm model, replacing MoE layers' SwitchGLU dispatch with
FlashMoE instances that load expert weights on demand from SSD.
Compatible with mlx_lm.stream_generate().
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn

from applerum.engine.flash.flash_moe import FlashMoE
from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

logger = logging.getLogger(__name__)


class _FlashMoEBase(nn.Module):
    """Base class for Flash-MoE replacement layers.

    Subclasses implement _route() and optionally _combine().
    """

    def __init__(self, original_moe, flash_moe: FlashMoE):
        super().__init__()
        if getattr(original_moe, "sharding_group", None) is not None:
            raise NotImplementedError(
                "Flash-MoE does not support distributed tensor parallelism. "
                "Each rank loads all needed experts, so all_sum would produce "
                "incorrect results. Disable distributed or Flash-MoE."
            )
        self._flash_moe = flash_moe

    def _route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Return (inds, scores) for expert selection."""
        raise NotImplementedError

    def _combine(self, x: mx.array, y: mx.array) -> mx.array:
        """Combine expert output with input. Default: returns expert output unchanged."""
        return y

    def __call__(self, x):
        inds, scores = self._route(x)
        y = self._flash_moe(x, inds, scores).astype(x.dtype)
        return self._combine(x, y)


class _FlashMoEDeepSeek(_FlashMoEBase):
    """Replacement MoE layer for DeepSeek-V3 / Kimi-K2.5 style models.

    Keeps gate and shared_experts in RAM, uses FlashMoE for expert dispatch.
    """

    def __init__(self, original_moe, flash_moe: FlashMoE):
        super().__init__(original_moe, flash_moe)
        self.gate = original_moe.gate
        # Some models (Step-3.5) name the shared expert `share_expert` (singular).
        se = getattr(original_moe, "shared_experts", None)
        if se is None:
            se = getattr(original_moe, "share_expert", None)
        self.shared_experts = se

    def _route(self, x):
        return self.gate(x)

    def _combine(self, x, y):
        if self.shared_experts is not None:
            return y + self.shared_experts(x)
        return y


class _FlashMoEGptOss(_FlashMoEBase):
    """Replacement MoE layer for gpt-oss style models.

    Keeps router in RAM, uses FlashMoE for expert dispatch.
    """

    def __init__(self, original_mlp, flash_moe: FlashMoE):
        super().__init__(original_mlp, flash_moe)
        self.router = original_mlp.router
        self.num_experts_per_tok = original_mlp.num_experts_per_tok

    def _route(self, x):
        g = self.router(x)
        k = self.num_experts_per_tok
        # topk
        part_inds = mx.argpartition(g, kth=-k, axis=-1)
        inds = part_inds[..., -k:]
        scores = mx.take_along_axis(g, inds, axis=-1)
        scores = mx.softmax(scores, axis=-1, precise=True)  # pyright: ignore[reportCallIssue]
        return inds, scores


class _FlashMoEQwen3Next(_FlashMoEBase):
    """Replacement MoE layer for Qwen3-Next style models.

    Gate is a plain nn.Linear (returns logits, not (inds, scores)).
    Keeps gate, shared_expert, and shared_expert_gate in RAM.
    """

    def __init__(self, original_moe, flash_moe: FlashMoE):
        super().__init__(original_moe, flash_moe)
        if not hasattr(original_moe, "norm_topk_prob"):
            raise NotImplementedError(
                f"{type(original_moe).__name__} has a linear gate and "
                "shared_expert_gate but no norm_topk_prob, so it is not an "
                "mlx-lm Qwen3-Next block; if it is an mlx-vlm Qwen3.5-family "
                "block, its _shared_expert_scale hook (which selects "
                "_FlashMoEQwen35Vlm) may have been renamed upstream."
            )
        self.gate = original_moe.gate
        self.top_k = original_moe.top_k
        self.norm_topk_prob = original_moe.norm_topk_prob
        self.shared_expert = original_moe.shared_expert
        self.shared_expert_gate = original_moe.shared_expert_gate

    def _route(self, x):
        scores = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        k = self.top_k
        inds = mx.argpartition(scores, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(scores, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores

    def _combine(self, x, y):
        shared_y = self.shared_expert(x)
        shared_y = mx.sigmoid(self.shared_expert_gate(x)) * shared_y
        return y + shared_y


class _FlashMoEQwen35Vlm(_FlashMoEBase):
    """Replacement MoE layer for mlx-vlm's Qwen3.5-family sparse MoE blocks.

    Covers ``Qwen3_5MoeSparseMoeBlock`` and its subclasses (Qwen4-Exp /
    Qwen3.8-Flash-Next). Unlike mlx-lm's Qwen3-Next block these carry no
    ``norm_topk_prob`` — top-k scores are always renormalized — and compute
    the shared-expert scale through ``_shared_expert_scale``, which Qwen4-Exp
    overrides with a row-invariant quantized projection. The class's own
    ``_shared_expert_scale`` is reused (it only reads ``self.shared_expert_gate``)
    so subclass overrides carry over without applerum mirroring them.
    """

    def __init__(self, original_moe, flash_moe: FlashMoE):
        super().__init__(original_moe, flash_moe)
        self.gate = original_moe.gate
        self.top_k = original_moe.top_k
        self.shared_expert = original_moe.shared_expert
        self.shared_expert_gate = original_moe.shared_expert_gate
        self._shared_expert_scale_fn = type(original_moe)._shared_expert_scale

    def _route(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)  # pyright: ignore[reportCallIssue]
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores

    def _combine(self, x, y):
        shared_y = self.shared_expert(x)
        return y + self._shared_expert_scale_fn(self, x) * shared_y


class _FlashMoEQwen3(_FlashMoEBase):
    """Replacement MoE layer for plain Qwen3-MoE style models.

    Covers Qwen3MoeSparseMoeBlock (e.g. Qwen3-235B-A22B): a plain nn.Linear
    gate (returns logits, not (inds, scores)), no shared experts, and no
    e_score_correction_bias. Routing mirrors mlx-lm's Qwen3MoeSparseMoeBlock:
    softmax over all experts, top-k, optional norm_topk_prob renormalization.
    """

    def __init__(self, original_moe, flash_moe: FlashMoE):
        super().__init__(original_moe, flash_moe)
        # This branch is the catch-all for linear-gated blocks; one carrying a
        # shared expert would lose it here and produce silently wrong logits.
        # All shared-expert spellings this file knows ("share_expert": Step-3.5).
        for attr in ("shared_expert", "shared_experts", "share_expert"):
            if getattr(original_moe, attr, None) is not None:
                raise NotImplementedError(
                    f"Flash-MoE has no router for {type(original_moe).__module__}."
                    f"{type(original_moe).__name__}: linear gate with an ungated "
                    f"{attr!r}. Disable flash_moe for this model."
                )
        self.gate = original_moe.gate
        self.top_k = original_moe.top_k
        self.norm_topk_prob = original_moe.norm_topk_prob

    def _route(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)  # pyright: ignore[reportCallIssue]
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        return inds, scores


class _FlashMoEMiniMax(_FlashMoEBase):
    """Replacement MoE layer for MiniMax-style models.

    Gate is nn.Linear returning logits; uses sigmoid scoring with
    e_score_correction_bias for expert selection.
    """

    def __init__(self, original_moe, flash_moe: FlashMoE):
        super().__init__(original_moe, flash_moe)
        self.gate = original_moe.gate
        self.num_experts_per_tok = original_moe.num_experts_per_tok
        self.e_score_correction_bias = original_moe.e_score_correction_bias
        self.shared_experts = getattr(original_moe, "shared_experts", None)

    def _route(self, x):
        gates = self.gate(x.astype(mx.float32))
        scores = mx.sigmoid(gates)
        orig_scores = scores
        scores = scores + self.e_score_correction_bias

        k = self.num_experts_per_tok
        inds = mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]
        scores = mx.take_along_axis(orig_scores, inds, axis=-1)
        scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-20)
        scores = scores.astype(x.dtype)
        return inds, scores

    def _combine(self, x, y):
        if self.shared_experts is not None:
            return y + self.shared_experts(x)
        return y


class _FlashMoEFlint(_FlashMoEBase):
    """Replacement MoE layer for Recursive Flint.

    Gate is nn.Linear returning logits; sigmoid scoring without a correction
    bias, renormalized top-k, plus an ungated ``shared_expert`` (singular).
    Structurally it looks like plain Qwen3-MoE, which would softmax-route
    and drop the shared expert, hence the explicit module check.
    """

    def __init__(self, original_moe, flash_moe: FlashMoE):
        super().__init__(original_moe, flash_moe)
        self.gate = original_moe.gate
        self.top_k = original_moe.top_k
        self.shared_expert = original_moe.shared_expert

    def _route(self, x):
        scores = mx.sigmoid(self.gate(x.astype(mx.float32)))
        k = self.top_k
        inds = mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]
        scores = mx.take_along_axis(scores, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)
        return inds, scores.astype(x.dtype)

    def _combine(self, x, y):
        return y + self.shared_expert(x)


class _FlashMoEGemma4(nn.Module):
    """Replacement experts module for Gemma4 VLM-style layers.

    In Gemma4 VLM, router and experts are separate attributes on the decoder
    layer.  The router stays untouched; this replaces ``layer.experts`` and
    accepts pre-routed ``(x, top_k_indices, top_k_weights)`` directly.
    """

    def __init__(self, flash_moe: FlashMoE):
        super().__init__()
        self._flash_moe = flash_moe

    def __call__(self, x, top_k_indices, top_k_weights):
        y = self._flash_moe(x, top_k_indices, top_k_weights)
        return y.astype(x.dtype)


class FlashMoeModelWrapper(nn.Module):
    """Wraps an mlx-lm model for Flash-MoE inference.

    - Router (gate), shared experts, attention, embeddings stay in RAM
    - SwitchGLU expert weights are replaced with FlashMoE (SSD-loaded)
    - Compatible with mlx_lm.stream_generate() without changes
    """

    def __init__(
        self,
        model: nn.Module,
        weight_store: FlashMoeWeightStore,
        moe_layer_indices: list[int],
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        dispatch_factory: Callable[[int], Any] | None = None,
    ):
        super().__init__()
        self._model = model
        # Module owning the decoder ``layers``. mlx-lm models and most mlx-vlm
        # VLMs expose ``layers`` at the top level; mlx-vlm's qwen3_5/qwen4_exp
        # VLMs only on ``language_model``. The full VLM is still the wrapped
        # model — ``mlx_vlm.stream_generate`` dereferences
        # ``model.language_model`` and vision inputs need the whole tree.
        self._moe_root = _moe_root(model)
        self._weight_store = weight_store
        # Always None for MoE (expert prefetch was removed), but surfaced so
        # the generic close/metrics paths' ``getattr(model, "prefetcher", None)``
        # resolves here rather than proxying to the wrapped model. Mirrors
        # FlashModelWrapper (dense), which still uses a real prefetcher.
        self.prefetcher = None
        _replace_moe_layers(
            self._moe_root,
            weight_store,
            moe_layer_indices,
            hidden_size,
            intermediate_size,
            num_experts,
            num_experts_per_tok,
            dispatch_factory=dispatch_factory,
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: Any | None = None,
        **kwargs: Any,
    ) -> mx.array:
        """Forward pass — delegates to the wrapped model."""
        return self._model(inputs, cache=cache, **kwargs)

    def __getattr__(self, name):
        """Proxy non-private attributes to the wrapped model."""
        if name.startswith("_") or name in ("training",):
            return super().__getattr__(name)
        return getattr(self._model, name)

    @property
    def layers(self):
        return self._moe_root.layers

    @property
    def args(self):
        return self._model.args


def _moe_root(model: nn.Module) -> nn.Module:
    """Return the module whose ``layers`` hold the decoder (see wrapper)."""
    try:
        model.layers  # noqa: B018 — property access may raise
        return model
    except AttributeError:
        language_model = getattr(model, "language_model", None)
        if language_model is None:
            raise
        return language_model


def wrap_flash_moe(
    model: Any,
    flash_moe_dir: Path | str,
    *,
    io_threads: int,
    cache_budget_experts: int,
) -> tuple[Any, Any]:
    """Wrap a lazily-loaded MoE model with SSD-streamed experts.

    The kernel shared by the serving loader
    (``ModelManager._load_flash_moe_model``) and the offline calibration
    loader (``load_flash_moe_model``): read the bundle config, open the
    weight store, replace MoE layers with streaming replacements, and eval
    only the non-expert params. Closes the store and re-raises if wrapping
    fails. Returns ``(wrapped_model, store)``; the caller owns the store.
    """
    import json

    # Call-time import so tests can patch the store on its home module.
    from applerum.engine.flash.moe_weight_store import FlashMoeWeightStore

    flash_moe_dir = Path(flash_moe_dir)
    moe_config = json.loads((flash_moe_dir / "flash_moe_config.json").read_text())

    if moe_config.get("format") == "edge0_latent":
        # Edge0 latent pack: experts are streamed from the pack's own
        # experts.bin, not from a .flashexperts bundle.
        from applerum.engine.edge0.loader import wrap_edge0_latent

        return wrap_edge0_latent(
            model,
            flash_moe_dir,
            moe_config,
            io_threads=io_threads,
            cache_budget_experts=cache_budget_experts,
        )

    store = FlashMoeWeightStore(
        flash_moe_dir,
        num_io_threads=io_threads,
        cache_budget_experts=cache_budget_experts,
    )
    try:
        wrapped = FlashMoeModelWrapper(
            model,
            store,
            moe_layer_indices=moe_config["moe_layer_indices"],
            hidden_size=moe_config["hidden_size"],
            intermediate_size=moe_config["intermediate_size"],
            num_experts=moe_config["num_experts"],
            num_experts_per_tok=moe_config["num_experts_per_tok"],
        )
        # Materialize only non-expert weights. Eval the INNER model's params,
        # not ``wrapped.parameters()``: the wrapper stores the model under the
        # underscore-prefixed ``self._model``, which mlx's nn.Module.parameters()
        # does NOT traverse, so ``wrapped.parameters()`` is empty and evaluating
        # it materializes nothing. ``model`` was mutated in place by
        # ``_replace_moe_layers`` (routed experts are now served from the SSD
        # store, not the module tree), so ``model.parameters()`` is exactly the
        # in-RAM non-expert set (embeddings, attention, router gates, norms).
        # Leaving these lazy binds them to the load thread; under mlx thread-local
        # streams (#499) the generation worker — a *different* asyncio.to_thread
        # thread — then crashes evaluating them ("There is no Stream(cpu, N) in
        # current thread") at flash-MoE's ``mx.eval(inds)`` on the first token.
        mx.eval(model.parameters())
    except Exception:
        store.close()
        raise
    return wrapped, store


def load_flash_moe_model(
    load_path: str,
    flash_moe_dir: Path | str,
    *,
    cache_budget_experts: int,
    io_threads: int,
) -> tuple[Any, Any, Any]:
    """Load a model in Flash-MoE mode for offline use (e.g. KV-quant calibration).

    Lazy-load so routed expert weights are never materialized, then
    ``wrap_flash_moe`` — the same kernel the serving loader uses. Returns
    ``(wrapped_model, tokenizer, store)``; the caller owns the store and must
    close it. Raises if the bundle is present but cannot be loaded.
    """
    from applerum.engine.flash.prepare import load_model_with_strict_fallback

    try:
        model, tokenizer = load_model_with_strict_fallback(load_path, lazy=True)
    except ValueError:
        # VLM-shaped architectures mlx-lm rejects (Gemma4-class, Kimi-K2.5)
        # are served via the same fallback in the manager's Flash-MoE loader;
        # without it here, bundle-bearing VLMs could not be calibrated.
        from applerum.engine.vlm_load import load_vlm

        model, processor = load_vlm(load_path, lazy=True)
        tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
    wrapped, store = wrap_flash_moe(
        model,
        flash_moe_dir,
        io_threads=io_threads,
        cache_budget_experts=cache_budget_experts,
    )
    return wrapped, tokenizer, store


def _find_moe_module(layer: nn.Module) -> tuple[str, nn.Module]:
    """Find the MoE module on a decoder layer.

    Returns (attr_name, module) — the attribute may be 'experts' (Gemma4 VLM,
    where router + experts live directly on the layer), 'mlp' (DeepSeek,
    Qwen3-Next, gpt-oss), or 'block_sparse_moe' (MiniMax).
    """
    # Gemma4 VLM: router + experts are on the layer, mlp is a separate dense path
    experts = getattr(layer, "experts", None)
    if (
        experts is not None
        and getattr(layer, "router", None) is not None
        and getattr(experts, "switch_glu", None) is not None
    ):
        return "experts", experts

    for attr in ("mlp", "block_sparse_moe", "mixer"):
        mod = getattr(layer, attr, None)
        if mod is not None:
            return attr, mod
    raise AttributeError(
        f"Layer {layer} has no 'mlp', 'block_sparse_moe', or 'mixer' attribute"
    )


def _is_flint_moe(moe_module: nn.Module) -> bool:
    """True for Flint's SparseMoeBlock (or a subclass) — upstream mlx-lm's
    module when it ships one, else the vendored backport."""
    import sys

    for name in ("mlx_lm.models.flint", "applerum.engine.backports.flint"):
        cls = getattr(sys.modules.get(name), "SparseMoeBlock", None)
        if cls is not None and isinstance(moe_module, cls):
            return True
    return False


def _replace_moe_layers(
    model: nn.Module,
    weight_store: FlashMoeWeightStore,
    moe_layer_indices: list[int],
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    num_experts_per_tok: int,
    dispatch_factory: Callable[[int], Any] | None = None,
) -> None:
    """Replace MoE layers with FlashMoE variants.

    *dispatch_factory* builds the per-layer routed-expert dispatch (called as
    ``dispatch(x, inds, scores)``) instead of the default SSD-bundle
    :class:`FlashMoE` — Edge0 latent packs supply one. Router detection and
    the removal of the original expert weights are unchanged.
    """
    layers = model.layers
    replaced = 0

    for layer_idx in moe_layer_indices:
        layer = layers[layer_idx]
        moe_attr, moe_module = _find_moe_module(layer)

        # Extract activation function from the original SwitchGLU before we delete it
        activation = None
        # For Gemma4 VLM, moe_module is the Experts wrapper itself
        switch_glu = getattr(moe_module, "switch_glu", None)
        if switch_glu is not None and hasattr(switch_glu, "activation"):
            activation = switch_glu.activation
        else:
            for attr in ("switch_mlp", "experts"):
                switch = getattr(moe_module, attr, None)
                if switch is not None and hasattr(switch, "activation"):
                    activation = switch.activation
                    break

        # Create the routed-expert dispatch for this layer
        if dispatch_factory is not None:
            flash_moe = dispatch_factory(layer_idx)
        else:
            flash_moe = FlashMoE(
                layer_idx=layer_idx,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                weight_store=weight_store,
                activation=activation,
            )

        if moe_attr == "experts":
            # Gemma4 VLM: router stays on layer, only replace experts
            if getattr(moe_module, "sharding_group", None) is not None:
                raise NotImplementedError(
                    "Flash-MoE does not support distributed tensor parallelism. "
                    "Each rank loads all needed experts, so all_sum would produce "
                    "incorrect results. Disable distributed or Flash-MoE."
                )
            replacement = _FlashMoEGemma4(flash_moe)
            # Free SwitchGLU weights from the original Experts module
            if switch_glu is not None:
                for proj in ("gate_proj", "up_proj", "down_proj", "fc1", "fc2"):
                    if hasattr(switch_glu, proj):
                        delattr(switch_glu, proj)
                delattr(moe_module, "switch_glu")
        else:
            # Detect router style and create appropriate replacement.
            # Structural checks use gate type: nn.Linear (or QuantizedLinear)
            # returns logits; custom gate modules return (inds, scores) directly.
            gate = getattr(moe_module, "gate", None)
            gate_is_linear = isinstance(gate, (nn.Linear,)) or (
                hasattr(nn, "QuantizedLinear") and isinstance(gate, nn.QuantizedLinear)
            )
            if (
                gate_is_linear
                and hasattr(moe_module, "shared_expert_gate")
                and hasattr(type(moe_module), "_shared_expert_scale")
            ):
                # mlx-vlm Qwen3.5-family block (Qwen4-Exp): always-renormalized
                # top-k, shared scale via the class's _shared_expert_scale.
                # Before Qwen3-Next, which expects mlx-lm's norm_topk_prob.
                replacement = _FlashMoEQwen35Vlm(moe_module, flash_moe)
            elif hasattr(moe_module, "shared_expert_gate") and gate_is_linear:
                # Qwen3-Next style: linear gate + shared_expert + shared_expert_gate
                replacement = _FlashMoEQwen3Next(moe_module, flash_moe)
            elif gate_is_linear and _is_flint_moe(moe_module):
                replacement = _FlashMoEFlint(moe_module, flash_moe)
            elif gate_is_linear and hasattr(moe_module, "e_score_correction_bias"):
                # MiniMax style: linear gate with sigmoid scoring + correction bias
                replacement = _FlashMoEMiniMax(moe_module, flash_moe)
            elif gate_is_linear:
                # Plain Qwen3-MoE style (e.g. Qwen3-235B-A22B): linear gate ->
                # softmax -> top-k. Must come before the DeepSeek branch — a
                # plain linear gate returns logits, never (inds, scores).
                replacement = _FlashMoEQwen3(moe_module, flash_moe)
            elif gate is not None:
                # DeepSeek-V3 / Kimi-K2.5 style: custom gate returns (inds, scores)
                replacement = _FlashMoEDeepSeek(moe_module, flash_moe)
            else:
                # gpt-oss style (has router + experts)
                replacement = _FlashMoEGptOss(moe_module, flash_moe)

            # Delete original SwitchGLU/expert weights before replacing
            for attr in ("switch_mlp", "experts"):
                if hasattr(moe_module, attr):
                    switch = getattr(moe_module, attr)
                    for proj in (
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                        "fc1",
                        "fc2",
                    ):
                        if hasattr(switch, proj):
                            delattr(switch, proj)
                    delattr(moe_module, attr)
                    break

        # Replace the MoE module on the layer
        setattr(layer, moe_attr, replacement)
        replaced += 1

    gc.collect()
    mx.clear_cache()
    logger.info("Replaced %d MoE layers with FlashMoE", replaced)
