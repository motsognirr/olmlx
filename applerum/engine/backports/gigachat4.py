# Copyright © 2025-2026 Apple Inc. (the mlx-lm parts, MIT License)
#
# GigaChat 4 (``model_type: "gigachat4"``, ai-sage/GigaChat4-37B-A4B) for the
# mlx-lm 0.31.x line applerum pins. No mlx-lm release ships this architecture.
#
# The model is a hybrid: most layers are Gated DeltaNet (linear attention),
# every fourth is multi-head latent attention (MLA) restricted by DeepSeek's
# sparse-attention "lightning indexer". Both exist in mlx-lm already, so this
# file is assembled from ``mlx_lm/models/qwen3_next.py`` (Gated DeltaNet) and
# ``mlx_lm/models/deepseek_v32.py`` (MLA, indexer, router, weight sanitizing),
# with the GigaChat 4 differences taken from the reference implementation
# (``modeling_gigachat4.py`` in the model repo):
#
# * every norm is a ``GatedNorm`` (RMSNorm times a low-rank sigmoid gate), and
#   each sub-block is normed both before and after (``pre_post``);
# * the Gated DeltaNet output gate is ``sigmoid`` times a constant, in float32;
# * MLA scales its query and key/value latents by ``sqrt(hidden / rank)`` and
#   gates the attention output with ``sigmoid(gate_proj(x))``;
# * the indexer normalizes keys with an RMSNorm, rotates the non-interleaved
#   way, and scores in float32, 256 queries at a time;
# * SwiGLU inputs are clamped, and the logits are soft-capped with ``tanh``.
#
# Weight names follow the MLX conversions on the Hub (Xylolabs, skyzer4ever):
# stacked ``switch_mlp`` experts and ``kv_b_proj`` split into ``embed_q`` /
# ``unembed_out``, as mlx-lm's DeepSeek V3.2 does. The MTP layer and the
# DFlash2 drafter are not loaded.

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import gated_delta_update
from mlx_lm.models.mla import MultiLinear
from mlx_lm.models.rope_utils import initialize_rope
from mlx_lm.models.switch_layers import SwitchGLU

# The indexer scores this many queries at a time, which bounds the
# (heads, queries, keys) intermediate on a long prefill chunk.
_INDEXER_QUERY_BLOCK = 256
_GATED_NORM_RANK = 16


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "gigachat4"
    vocab_size: int = 128256
    hidden_size: int = 2560
    intermediate_size: int = 8192
    moe_intermediate_size: int = 768
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    n_shared_experts: int = 1
    n_routed_experts: int = 192
    num_experts_per_tok: int = 8
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    n_group: int = 1
    topk_group: int = 1
    first_k_dense_replace: int = 1
    kv_lora_rank: int = 512
    q_lora_rank: int = 1536
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 100000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    max_position_embeddings: int = 1048576
    rope_interleave: bool = True
    attention_bias: bool = False
    norm_type: str = "GatedNorm"
    layernorm_type: str = "pre_post"
    layernorm_gating_weight: float = 2.0
    gated_attention: bool = True
    use_mla_scaling_factor: bool = True
    use_shared_expert_sigmoid: bool = False
    full_attention_layers: List[int] = field(default_factory=list)
    dense_attention_layers: List[int] = field(default_factory=list)
    linear_attention_type: str = "GigaChat4GatedDeltaNet"
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_gating_type: str = "gated_rmsnorm_sigmoid"
    linear_sigmoid_gate_scale: float = 2.0
    linear_attn_o_norm_eps: Optional[float] = None
    swiglu_limit: float = 0.0
    final_logit_softcapping: Optional[float] = None
    index_n_heads: Optional[int] = None
    index_head_dim: Optional[int] = None
    index_topk: Optional[int] = None
    tie_word_embeddings: bool = False

    def __post_init__(self):
        # The reference supports more variants than any released checkpoint
        # uses. Refuse them, so a future checkpoint fails at load instead of
        # generating from the wrong computation.
        required = {
            "norm_type": "GatedNorm",
            "layernorm_type": "pre_post",
            "linear_attention_type": "GigaChat4GatedDeltaNet",
            "linear_gating_type": "gated_rmsnorm_sigmoid",
            "use_shared_expert_sigmoid": False,
            "tie_word_embeddings": False,
            "n_group": 1,
            "topk_group": 1,
        }
        for name, want in required.items():
            got = getattr(self, name)
            if got != want:
                raise ValueError(
                    f"gigachat4: {name}={got!r} is not supported (only {want!r})"
                )
        if not self.full_attention_layers:
            raise ValueError("gigachat4: full_attention_layers is required")
        if self.index_topk and not (self.index_n_heads and self.index_head_dim):
            raise ValueError(
                "gigachat4: index_n_heads and index_head_dim are required "
                "when index_topk is set"
            )


def _clamped_swiglu(gate: mx.array, up: mx.array, limit: float) -> mx.array:
    """``silu(gate) * up`` with the gate capped above and ``up`` clipped."""
    if limit > 0:
        gate = mx.minimum(gate, limit)
        up = mx.clip(up, -limit, limit)
    return nn.silu(gate) * up


class ClampedSwiGLU(nn.Module):
    """``SwitchGLU`` activation; takes ``(up, gate)`` like mlx-lm's ``SwiGLU``."""

    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return _clamped_swiglu(gate, x, self.limit)


def _sigmoid_f32(x: mx.array) -> mx.array:
    return mx.sigmoid(x.astype(mx.float32))


class GatedNorm(nn.Module):
    """RMSNorm scaled by ``gating_weight * sigmoid(down(silu(up(normed))))``."""

    def __init__(self, dims: int, eps: float, gating_weight: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps
        self.gating_weight = gating_weight
        self.gate_up_projection = nn.Linear(dims, _GATED_NORM_RANK, bias=False)
        self.gate_down_projection = nn.Linear(_GATED_NORM_RANK, dims, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = mx.fast.rms_norm(x, self.weight, self.eps)
        gate = nn.silu(self.gate_up_projection(h).astype(mx.float32)).astype(h.dtype)
        gate = _sigmoid_f32(self.gate_down_projection(gate)).astype(h.dtype)
        return h * self.gating_weight * gate


class GatedDeltaOutNorm(nn.Module):
    """Per-head RMSNorm of the Gated DeltaNet output times ``sigmoid(z)``,
    computed in float32, then times a constant."""

    def __init__(self, dims: int, eps: float, scale: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps
        self.scale = scale

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        y = mx.fast.rms_norm(
            x.astype(mx.float32), self.weight.astype(mx.float32), self.eps
        )
        y = (y * _sigmoid_f32(gate)).astype(x.dtype)
        return y * self.scale if self.scale != 1.0 else y


class MLP(nn.Module):
    def __init__(self, args: ModelArgs, intermediate_size: int):
        super().__init__()
        self.limit = float(args.swiglu_limit or 0.0)
        self.gate_proj = nn.Linear(args.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(
            _clamped_swiglu(self.gate_proj(x), self.up_proj(x), self.limit)
        )


@mx.compile
def _select_experts(gates, bias, top_k, routed_scaling_factor, norm_topk_prob):
    """Sigmoid router: pick ``top_k`` by biased score, weigh by the raw score."""
    scores = mx.sigmoid(gates)
    inds = mx.argpartition(-(scores + bias), kth=top_k - 1, axis=-1)[..., :top_k]
    inds = mx.stop_gradient(inds)
    weights = mx.take_along_axis(scores, inds, axis=-1)
    if norm_topk_prob:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return inds, weights * routed_scaling_factor


class MoEGate(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.routed_scaling_factor = args.routed_scaling_factor
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.n_routed_experts,))

    def __call__(self, x: mx.array):
        gates = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        return _select_experts(
            gates,
            self.e_score_correction_bias.astype(mx.float32),
            self.top_k,
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate = MoEGate(args)
        self.switch_mlp = SwitchGLU(
            args.hidden_size,
            args.moe_intermediate_size,
            args.n_routed_experts,
            activation=ClampedSwiGLU(float(args.swiglu_limit or 0.0)),
        )
        self.shared_experts = MLP(
            args, args.moe_intermediate_size * args.n_shared_experts
        )

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self.gate(x)
        y = self.switch_mlp(x, inds)
        y = (y.astype(mx.float32) * scores[..., None]).sum(axis=-2).astype(x.dtype)
        return y + self.shared_experts(x)


class GatedDeltaNet(nn.Module):
    """mlx-lm's Qwen3-Next ``GatedDeltaNet`` with GigaChat 4's output gate."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_v_heads = args.linear_num_value_heads
        self.num_k_heads = args.linear_num_key_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
            bias=False,
        )
        self.in_proj_qkvz = nn.Linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim * 2, bias=False
        )
        self.in_proj_ba = nn.Linear(self.hidden_size, self.num_v_heads * 2, bias=False)
        self.dt_bias = mx.ones(self.num_v_heads)
        self.A_log = mx.zeros(self.num_v_heads)
        eps = (
            args.linear_attn_o_norm_eps
            if args.linear_attn_o_norm_eps is not None
            else args.rms_norm_eps
        )
        self.norm = GatedDeltaOutNorm(
            self.head_v_dim, eps, args.linear_sigmoid_gate_scale
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, S, _ = inputs.shape
        nk, dk = self.num_k_heads, self.head_k_dim
        nv, dv = self.num_v_heads, self.head_v_dim

        qkvz = self.in_proj_qkvz(inputs).reshape(B, S, nk, -1)
        ba = self.in_proj_ba(inputs).reshape(B, S, nk, -1)
        q, k, v, z = mx.split(qkvz, [dk, 2 * dk, 2 * dk + nv // nk * dv], axis=-1)
        b, a = mx.split(ba, [nv // nk], axis=-1)
        v = v.reshape(B, S, nv, dv)
        z = z.reshape(B, S, nv, dv)
        b = b.reshape(B, S, nv)
        a = a.reshape(B, S, nv)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
            )

        mixed_qkv = mx.concatenate(
            [q.reshape(B, S, -1), k.reshape(B, S, -1), v.reshape(B, S, -1)], axis=-1
        )
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)

        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [nk, nk, nv],
                [dk, dk, dv],
            )
        ]

        state = cache[1] if cache else None
        inv_scale = dk**-0.5
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, 1e-6)
        k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)

        # The reference computes the decay (softplus(a + dt_bias)) in float32.
        out, state = gated_delta_update(
            q,
            k,
            v,
            a.astype(mx.float32),
            b,
            self.A_log,
            self.dt_bias.astype(mx.float32),
            state,
            mask,
            use_kernel=not self.training,
        )

        if cache is not None:
            cache[1] = state
            cache.advance(S)

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


class Indexer(nn.Module):
    """DeepSeek's sparse-attention indexer: for each query, the ``index_topk``
    cached positions the attention may look at. Returns ``None`` while the
    cache holds no more than ``index_topk`` positions (dense attention)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.index_topk = args.index_topk
        self.wq_b = nn.Linear(
            args.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)
        # Non-interleaved whatever ``rope_interleave`` says, and only over the
        # first ``qk_rope_head_dim`` dims of each head.
        self.rope = initialize_rope(
            dims=args.qk_rope_head_dim,
            base=args.rope_theta,
            traditional=False,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def __call__(
        self,
        x: mx.array,
        qr: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any] = None,
    ) -> Optional[mx.array]:
        b, s, _ = x.shape
        q = self.wq_b(qr).reshape(b, s, self.n_heads, self.head_dim).swapaxes(1, 2)
        k = self.k_norm(self.wk(x)).reshape(b, 1, s, self.head_dim)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            # A KVCache needs values; the indexer has none, so they are empty.
            k, _ = cache.update_and_fetch(k, mx.zeros((b, 1, s, 0), dtype=k.dtype))
        if k.shape[2] <= self.index_topk:
            return None

        # score(t, s) = sum_h w_h(t) * relu(q_h(t) . k(s)), with the relu
        # scores in float32 and the head weights scaled by n_heads^-0.5.
        head_weights = (self.weights_proj(x) * (self.n_heads**-0.5)).astype(mx.float32)
        head_weights = head_weights.swapaxes(-1, -2)[..., None]
        kt = k.swapaxes(-1, -2)
        blocks = []
        for start in range(0, s, _INDEXER_QUERY_BLOCK):
            stop = min(start + _INDEXER_QUERY_BLOCK, s)
            relu = mx.maximum(q[:, :, start:stop, :] @ kt, 0).astype(mx.float32)
            block = (relu * head_weights[:, :, start:stop, :]).sum(
                axis=1, keepdims=True
            )
            blocks.append(block * (self.head_dim**-0.5))
        scores = blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=2)
        if mask is not None:
            scores = mx.where(mask, scores, -float("inf"))
        return mx.argpartition(scores, kth=-self.index_topk, axis=-1)[
            ..., -self.index_topk :
        ]


class Attention(nn.Module):
    """mlx-lm's DeepSeek V3.2 MLA (key/value up-projections absorbed into
    ``embed_q`` / ``unembed_out``) with GigaChat 4's latent scaling, gated
    norms and sigmoid output gate."""

    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.kv_lora_rank = args.kv_lora_rank
        self.v_head_dim = args.v_head_dim
        self.q_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim

        self.scale = self.q_head_dim**-0.5
        rope_scaling = args.rope_scaling or {}
        mscale_all_dim = rope_scaling.get("mscale_all_dim", 0)
        if mscale_all_dim and rope_scaling.get("factor", 1) > 1:
            mscale = 0.1 * mscale_all_dim * math.log(rope_scaling["factor"]) + 1.0
            self.scale = self.scale * mscale * mscale

        scaled = args.use_mla_scaling_factor
        self.alpha_q = math.sqrt(args.hidden_size / args.q_lora_rank) if scaled else 1.0
        self.alpha_kv = (
            math.sqrt(args.hidden_size / args.kv_lora_rank) if scaled else 1.0
        )

        gating = args.layernorm_gating_weight
        self.q_a_proj = nn.Linear(
            args.hidden_size, args.q_lora_rank, bias=args.attention_bias
        )
        self.q_a_layernorm = GatedNorm(args.q_lora_rank, args.rms_norm_eps, gating)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, self.num_heads * self.q_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            args.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=args.attention_bias,
        )
        self.kv_a_layernorm = GatedNorm(self.kv_lora_rank, args.rms_norm_eps, gating)
        self.embed_q = MultiLinear(
            self.qk_nope_head_dim, self.kv_lora_rank, self.num_heads
        )
        self.unembed_out = MultiLinear(
            self.kv_lora_rank, self.v_head_dim, self.num_heads
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            args.hidden_size,
            bias=args.attention_bias,
        )
        self.gated_attention = args.gated_attention
        if self.gated_attention:
            self.gate_proj = nn.Linear(
                args.hidden_size, self.num_heads * self.v_head_dim, bias=False
            )

        self.use_dsa = bool(args.index_topk) and layer_idx not in (
            args.dense_attention_layers or []
        )
        if self.use_dsa:
            self.indexer = Indexer(args)
        self.rope = initialize_rope(
            dims=self.qk_rope_head_dim,
            base=args.rope_theta,
            traditional=args.rope_interleave,
            max_position_embeddings=args.max_position_embeddings,
            scaling_config=args.rope_scaling,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = x.shape

        # The indexer shares the scaled query latent.
        qr = self.q_a_layernorm(self.q_a_proj(x)) * self.alpha_q
        q = self.q_b_proj(qr)
        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = self.kv_a_layernorm(compressed_kv) * self.alpha_kv

        offset = cache[0].offset if cache is not None else 0
        q_pe = self.rope(q_pe, offset)
        k_pe = self.rope(k_pe, offset)
        kv_latent = mx.expand_dims(kv_latent, axis=1)

        if cache is not None:
            kv_latent, k_pe = cache[0].update_and_fetch(kv_latent, k_pe)
        else:
            cache = [None] * 2

        topk = self.indexer(x, qr, mask, cache=cache[1]) if self.use_dsa else None
        if topk is not None:
            topk = mx.stop_gradient(topk)
            if L == 1:
                idx = topk[:, :, 0, :, None]
                kv_latent = mx.take_along_axis(
                    kv_latent,
                    mx.broadcast_to(idx, idx.shape[:-1] + (kv_latent.shape[-1],)),
                    axis=2,
                )
                k_pe = mx.take_along_axis(
                    k_pe,
                    mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)),
                    axis=2,
                )
                if mask is not None:
                    mask = mx.take_along_axis(mask, topk, axis=-1)
            else:
                shape = list(topk.shape)
                shape[-1] = kv_latent.shape[2]
                sparse_mask = mx.put_along_axis(
                    mx.zeros(shape, dtype=mx.bool_), topk, mx.array(True), axis=-1
                )
                mask = sparse_mask & mask if mask is not None else sparse_mask
        # Keep the indexer cache in the evaluated graph while its indices are
        # unused, or its lazy writes pile up until the cache passes index_topk.
        if self.use_dsa and cache[0] is not None:
            cache[0].keys = mx.depends(cache[0].keys, (cache[1].keys, cache[1].values))

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )

        if L == 1:
            q_nope = self.embed_q(q_nope)
            k = v = kv_latent
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)

        out = scaled_dot_product_attention(
            q_nope, k, v, cache=cache, scale=self.scale, mask=pe_scores
        )
        if L == 1:
            out = self.unembed_out(out)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)

        if self.gated_attention:
            gate = _sigmoid_f32(self.gate_proj(x))
            out = (out.astype(mx.float32) * gate).astype(out.dtype)
        return self.o_proj(out)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.is_linear = layer_idx not in args.full_attention_layers
        self.self_attn = (
            GatedDeltaNet(args) if self.is_linear else Attention(args, layer_idx)
        )
        self.mlp = (
            MoE(args)
            if layer_idx >= args.first_k_dense_replace
            else MLP(args, args.intermediate_size)
        )
        eps, gating = args.rms_norm_eps, args.layernorm_gating_weight
        self.input_layernorm = GatedNorm(args.hidden_size, eps, gating)
        self.post_self_attn_layernorm = GatedNorm(args.hidden_size, eps, gating)
        self.post_attention_layernorm = GatedNorm(args.hidden_size, eps, gating)
        self.post_feedforward_layernorm = GatedNorm(args.hidden_size, eps, gating)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + self.post_self_attn_layernorm(r)
        r = self.mlp(self.post_attention_layernorm(h))
        return h + self.post_feedforward_layernorm(r)


class GigaChat4Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = GatedNorm(
            args.hidden_size, args.rms_norm_eps, args.layernorm_gating_weight
        )
        # The first layer of each kind supplies the cache the masks are built
        # from; a model with only one kind has no index for the other.
        linear = [i for i, layer in enumerate(self.layers) if layer.is_linear]
        full = [i for i, layer in enumerate(self.layers) if not layer.is_linear]
        self.ssm_idx = linear[0] if linear else None
        self.fa_idx = full[0] if full else None

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array:
        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)

        fa_mask = None
        if self.fa_idx is not None:
            fa_cache = cache[self.fa_idx]
            fa_mask = create_attention_mask(
                h, fa_cache[0] if fa_cache is not None else None, return_array=True
            )
        ssm_mask = None
        if self.ssm_idx is not None:
            ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])

        for layer, layer_cache in zip(self.layers, cache):
            h = layer(h, ssm_mask if layer.is_linear else fa_mask, layer_cache)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = GigaChat4Model(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache: Optional[Any] = None) -> mx.array:
        out = self.lm_head(self.model(inputs, cache))
        cap = self.args.final_logit_softcapping
        if cap:
            out = mx.tanh(out.astype(mx.float32) / cap) * cap
        return out

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        # Full-attention layers: the MLA latents, then the indexer's keys.
        return [
            ArraysCache(size=2) if layer.is_linear else CacheList(KVCache(), KVCache())
            for layer in self.layers
        ]

    def sanitize(self, weights):
        """Bring a checkpoint in the reference layout to this module's.

        MLX conversions are saved already sanitized and pass through
        unchanged. Mirrors mlx-lm's DeepSeek V3.2 ``sanitize``, except that a
        quantized ``kv_b_proj`` is split from its dequantized values and kept
        unquantized: that reproduces what the checkpoint computes, where
        re-quantizing the two halves would round a second time.
        """
        n_layers = self.args.num_hidden_layers
        kept = {}
        for key, value in weights.items():
            parts = key.split(".")
            is_extra_layer = (
                len(parts) > 2
                and parts[1] == "layers"
                and parts[2].isdigit()
                and int(parts[2]) >= n_layers
            )
            # The MTP layer, the DFlash2 drafter, and RoPE tables.
            if is_extra_layer or key.startswith("dflash") or "rotary_emb" in key:
                continue
            kept[key] = value
        weights = kept

        nope, n_heads = self.args.qk_nope_head_dim, self.args.num_attention_heads
        for layer in range(n_layers):
            prefix = f"model.layers.{layer}"
            for proj in ("gate_proj", "down_proj", "up_proj"):
                for suffix in ("weight", "scales", "biases"):
                    if f"{prefix}.mlp.experts.0.{proj}.{suffix}" in weights:
                        weights[f"{prefix}.mlp.switch_mlp.{proj}.{suffix}"] = mx.stack(
                            [
                                weights.pop(f"{prefix}.mlp.experts.{e}.{proj}.{suffix}")
                                for e in range(self.args.n_routed_experts)
                            ]
                        )

            attn = f"{prefix}.self_attn"
            if f"{attn}.kv_b_proj.weight" in weights:
                v = weights.pop(f"{attn}.kv_b_proj.weight")
                if f"{attn}.kv_b_proj.scales" in weights:
                    dims = self.args.kv_lora_rank
                    scales = weights.pop(f"{attn}.kv_b_proj.scales")
                    biases = weights.pop(f"{attn}.kv_b_proj.biases")
                    bits = (v.shape[-1] * 32) // dims
                    group_size = dims // scales.shape[-1]
                    v = mx.dequantize(
                        v, scales, biases, bits=bits, group_size=group_size
                    )
                v = v.reshape(n_heads, nope + self.args.v_head_dim, -1)
                weights[f"{attn}.embed_q.weight"] = mx.contiguous(
                    v[:, :nope, :].swapaxes(-1, -2)
                )
                weights[f"{attn}.unembed_out.weight"] = mx.contiguous(v[:, nope:, :])

            conv = f"{attn}.conv1d.weight"
            if conv in weights and weights[conv].shape[-1] != 1:
                weights[conv] = weights[conv].moveaxis(2, 1)
        return weights

    @property
    def quant_predicate(self):
        # The rank-16 norm gates are tiny and feed every block.
        def predicate(path, module):
            return not path.endswith(("gate_up_projection", "gate_down_projection"))

        return predicate

    @property
    def cast_predicate(self):
        def predicate(key):
            return "e_score_correction_bias" not in key

        return predicate
