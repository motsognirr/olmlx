"""Flash model wrapper for LLM in a Flash.

Wraps an mlx-lm model, replacing standard FFN layers with FlashMLP instances
that load weights on demand from SSD. Compatible with mlx_lm.stream_generate().
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from applerum.engine.flash.flash_mlp import FlashMLP, WindowManager
from applerum.engine.flash.prefetch import Prefetcher
from applerum.engine.flash.predictor import LookaheadBank, PredictorBank
from applerum.engine.flash.weight_store import FlashWeightStore

logger = logging.getLogger(__name__)


@dataclass
class FlashConfig:
    """Configuration for flash inference."""

    hidden_size: int
    intermediate_size: int
    num_layers: int
    sparsity_threshold: float = 0.5
    min_active_neurons: int = 128
    max_active_neurons: int | None = None
    window_size: int = 5
    io_threads: int = 32
    cache_budget_neurons: int = 1024
    memory_budget_fraction: float | None = None
    # Speculative prefetch settings
    prefetch: bool = False
    prefetch_confidence_threshold: float = 0.3
    prefetch_min_neurons: int = 64
    prefetch_max_neurons: int | None = None
    prefetch_io_threads: int = 16


class FlashModelWrapper(nn.Module):
    """Wraps an mlx-lm model for flash inference.

    - Attention layers, embeddings, layernorms, lm_head stay fully in RAM
    - FFN layers are replaced with FlashMLP instances
    - Compatible with mlx_lm.stream_generate() without changes
    """

    def __init__(
        self,
        model: nn.Module,
        predictor_bank: PredictorBank,
        weight_store: FlashWeightStore,
        flash_config: FlashConfig,
        lookahead_bank: LookaheadBank | None = None,
    ):
        super().__init__()
        # Store in __dict__ directly so __getattr__ can find it without
        # going through nn.Module's dict (which __getattr__ can't reach
        # for _-prefixed names).
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_sharded", False)
        object.__setattr__(self, "_shard_failed", False)
        # Surface the weight store so ModelManager can close it on
        # eviction / keep-alive expiry. Without this attribute, the
        # FlashWeightStore's 32-thread ThreadPoolExecutor and per-layer
        # file descriptors leak when a dense Flash model rolls out.
        # Mirrors FlashMoeModelWrapper._weight_store.
        object.__setattr__(self, "_weight_store", weight_store)
        self.window_manager = WindowManager(
            flash_config.num_layers,
            flash_config.window_size,
            memory_budget_fraction=flash_config.memory_budget_fraction,
            intermediate_size=flash_config.intermediate_size,
        )

        # Create speculative prefetcher if enabled
        self.prefetcher: Prefetcher | None = None
        if flash_config.prefetch:
            self.prefetcher = Prefetcher(
                predictor_bank=predictor_bank,
                weight_store=weight_store,
                num_layers=flash_config.num_layers,
                lookahead_bank=lookahead_bank,
                confidence_threshold=flash_config.prefetch_confidence_threshold,
                min_neurons=flash_config.prefetch_min_neurons,
                max_neurons=flash_config.prefetch_max_neurons,
                io_threads=flash_config.prefetch_io_threads,
            )
            logger.info(
                "Speculative prefetcher enabled (threshold=%.2f, io_threads=%d, "
                "lookahead=%s)",
                flash_config.prefetch_confidence_threshold,
                flash_config.prefetch_io_threads,
                "dedicated" if lookahead_bank is not None else "fallback",
            )

        self._replace_mlps(predictor_bank, weight_store, flash_config)

    def _replace_mlps(
        self,
        predictor_bank: PredictorBank,
        weight_store: FlashWeightStore,
        config: FlashConfig,
    ) -> None:
        """Replace each TransformerBlock.mlp with a FlashMLP."""
        layers = self._model.layers
        bundled = weight_store.layer_indices
        replaced = 0
        for i, layer in enumerate(layers):
            if not hasattr(layer, "mlp"):
                continue

            if i not in bundled:
                # The layer exposes an ``.mlp`` but has no bundled FFN weights.
                # This happens on mixed dense/MoE models: the flash bundler
                # only bundles dense FFN layers, but MoE blocks also satisfy
                # ``hasattr(layer, "mlp")``. Wrapping it would KeyError in
                # ``_read_neuron_raw`` on the first forward (#624). Fail at
                # load with a clear, actionable message instead.
                raise RuntimeError(
                    f"Flash layer {i} has an MLP but no bundled weights in "
                    f"flash_layout.json (bundled layers: "
                    f"{sorted(bundled)}). This usually means a mixed "
                    f"dense/MoE model was flash-prepared — only dense FFN "
                    f"layers get bundled, but MoE blocks also expose an "
                    f"``.mlp``. Flash (dense FFN offload) does not support "
                    f"MoE layers; use flash-MoE for MoE models."
                )

            flash_mlp = FlashMLP(
                layer_idx=i,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                predictor=predictor_bank.predictors[i],
                weight_store=weight_store,
                window_manager=self.window_manager,
                sparsity_threshold=config.sparsity_threshold,
                min_active_neurons=config.min_active_neurons,
                max_active_neurons=config.max_active_neurons,
                prefetcher=self.prefetcher,
            )

            # Free original MLP weights to reclaim RAM
            original_mlp = layer.mlp
            if hasattr(original_mlp, "gate_proj"):
                del original_mlp.gate_proj
            if hasattr(original_mlp, "up_proj"):
                del original_mlp.up_proj
            if hasattr(original_mlp, "down_proj"):
                del original_mlp.down_proj

            layer.mlp = flash_mlp
            replaced += 1

        gc.collect()
        mx.clear_cache()
        logger.info("Replaced %d MLP layers with FlashMLP", replaced)

    def shard(self, group=None):
        """Shard attention layers only — FlashMLP handles its own weights via SSD.

        In distributed mode, attention projections are split across ranks with
        all_sum synchronization, while FlashMLP layers remain unsharded. Each
        rank independently loads active neurons from its local SSD. This is
        correct because o_proj (sharded-to-all) replicates its output via
        all_sum, so every rank feeds identical input to FlashMLP.
        """
        if self._sharded:
            if self._shard_failed:
                raise RuntimeError(
                    "shard() failed mid-mutation — attention weights are "
                    "partially sharded; discard this instance and reload "
                    "the model"
                )
            raise RuntimeError("shard() has already been called")
        if group is None:
            raise ValueError("shard() requires an explicit distributed group")
        from mlx.nn.layers.distributed import shard_linear

        N = group.size()

        # Validate all layers before any mutation so a failure doesn't
        # leave the model in a partially-sharded state.
        attn_layer_count = 0
        for i, layer in enumerate(self._model.layers):
            if not hasattr(layer, "self_attn"):
                continue
            attn_layer_count += 1
            attn = layer.self_attn
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if not hasattr(attn, proj):
                    raise ValueError(
                        f"Layer {i}: self_attn has no '{proj}' — "
                        "fused-projection architectures are not supported "
                        "for Flash+distributed"
                    )
            if attn.n_heads % N != 0:
                raise ValueError(
                    f"Layer {i}: n_heads ({attn.n_heads}) is not divisible "
                    f"by world size ({N})"
                )
            if attn.n_kv_heads % N != 0:
                raise ValueError(
                    f"Layer {i}: n_kv_heads ({attn.n_kv_heads}) is not "
                    f"divisible by world size ({N})"
                )
        if attn_layer_count == 0:
            raise ValueError(
                "shard() found no self_attn layers — model may have an "
                "unexpected structure. Cannot shard."
            )

        # Mark sharded before mutation so a mid-loop failure still prevents
        # a second shard() call on a partially-mutated model; _shard_failed
        # distinguishes that case so the retry error doesn't claim a prior
        # success.
        object.__setattr__(self, "_sharded", True)
        try:
            # Shard projections first; update head counts in a second pass so
            # a shard_linear failure doesn't leave some layers with halved heads.
            for layer in self._model.layers:
                if not hasattr(layer, "self_attn"):
                    continue
                attn = layer.self_attn
                attn.q_proj = shard_linear(attn.q_proj, "all-to-sharded", group=group)
                attn.k_proj = shard_linear(attn.k_proj, "all-to-sharded", group=group)
                attn.v_proj = shard_linear(attn.v_proj, "all-to-sharded", group=group)
                attn.o_proj = shard_linear(attn.o_proj, "sharded-to-all", group=group)
            for layer in self._model.layers:
                if not hasattr(layer, "self_attn"):
                    continue
                layer.self_attn.n_heads //= N
                layer.self_attn.n_kv_heads //= N
        except BaseException:
            object.__setattr__(self, "_shard_failed", True)
            raise
        logger.info(
            "Sharded %d attention layers (MLP handled by Flash SSD)",
            attn_layer_count,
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
        """Proxy attributes to the wrapped model."""
        if name.startswith("_") or name in (
            "window_manager",
            "training",
        ):
            raise AttributeError(name)
        model = object.__getattribute__(self, "_model")
        return getattr(model, name)

    def parameters(self):
        """Return combined parameters of inner model and wrapper submodules.

        ``_model`` is stored in ``__dict__`` (bypassing ``nn.Module``'s dict),
        so the base ``nn.Module.parameters()`` cannot reach it.  Merge the
        base class result (which covers ``window_manager`` and any future
        submodules registered via normal assignment) with the inner model's
        parameters so that ``mx.eval(wrapper.parameters())`` materializes
        all weights — including sharded attention projections.
        """
        params = dict(super().parameters())
        params["_model"] = self._model.parameters()
        return params

    def freeze(self, *args, **kwargs):
        """Freeze parameters — delegates to inner model since it is invisible to nn.Module."""
        super().freeze(*args, **kwargs)
        self._model.freeze(*args, **kwargs)

    def trainable(self):
        """Return combined trainable parameters (same blind spot as parameters)."""
        params = dict(super().trainable())
        params["_model"] = self._model.trainable()
        return params

    def update(self, parameters):
        """Route parameter updates to inner model (invisible to nn.Module)."""
        model_params = parameters.get("_model", None)
        if model_params is not None:
            self._model.update(model_params)
        super().update({k: v for k, v in parameters.items() if k != "_model"})

    @property
    def layers(self):
        return self._model.layers

    @property
    def args(self):
        return self._model.args
