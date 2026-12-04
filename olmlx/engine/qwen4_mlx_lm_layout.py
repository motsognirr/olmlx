"""Load mlx-lm-layout Qwen4 checkpoints through mlx-vlm.

Qwen4 (``qwen4_moe``, and ``qwen4_exp`` before it) is served by mlx-vlm, which
reads the layout of the original checkpoint. The plain
``mlx-community/Qwen4-35B-A3B-{3,4,6}bit`` conversions were made with mlx-lm
(ml-explore/mlx-lm#2140/#2141) and store the same weights differently. mlx-vlm
fails on them with ``[transpose] Received 5 axes for array with 2 dimensions``.

:func:`convert_to_mlx_vlm_layout` undoes the four things that port's
``sanitize`` does, so the weights reach mlx-vlm in the layout it expects:

- names: ``model.*`` / ``lm_head.*`` / ``model.vision_tower.*`` instead of
  ``language_model.model.*`` / ``language_model.lm_head.*`` / ``vision_tower.*``
- the gated RMSNorm weights hold ``1 + w``; mlx-vlm stores ``w`` and adds the
  one at run time
- each hyper connection's ``block_inject_weight`` is appended to
  ``input_mix_weight_down`` as its last rows
- the n-gram table is one table per hash head, where mlx-vlm keeps equal row
  shards; the Conv3d patch embedding is flattened to a Linear

Every step moves or re-slices rows, so a quantized checkpoint stays quantized
and nothing is re-rounded. The hook is installed in ``vlm_load.load_vlm``.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# Norms the mlx-lm port stores as ``1 + w``; ``linear_attn.norm`` is not one.
_FOLDED_NORMS = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
_QUANT_PARTS = ("weight", "scales", "biases")
_HEAD_TABLE_RE = re.compile(
    r"^(model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.)(\d+)\.weight$"
)
_VISION_PREFIX = "model.vision_tower."

_lock = threading.Lock()
_original_sanitize: Callable[..., dict[str, Any]] | None = None


def is_mlx_lm_layout(weights: dict[str, Any]) -> bool:
    """Whether ``weights`` use the mlx-lm port's names.

    The positive mark is the n-gram table kept as one table per hash head
    (``ngram_embedding.<head>.weight``), which only that port writes. The
    original and mlx-vlm layouts put the decoder under ``language_model``. A
    text-only mlx-vlm checkpoint starts at ``model.layers`` too, but keeps the
    table as ``shards`` or as a single ``ngram_embedding.weight``.
    """
    has_head_tables = False
    for key in weights:
        if "language_model." in key or ".ngram_embedding.shards." in key:
            return False
        if key.endswith("block_inject_weight.weight"):
            return False
        if _HEAD_TABLE_RE.match(key) is not None:
            has_head_tables = True
    return has_head_tables


def _split_block_inject(out: dict[str, Any], base: str, lowrank: int) -> None:
    """Move the rows past ``lowrank`` of ``base.input_mix_weight_down`` into
    ``base.block_inject_weight``. Affine quantization is per row, so the
    scales and biases split at the same row."""
    down = f"{base}.input_mix_weight_down"
    inject = f"{base}.block_inject_weight"
    for part in _QUANT_PARTS:
        value = out.get(f"{down}.{part}")
        if value is None:
            continue
        out[f"{down}.{part}"] = value[:lowrank]
        out[f"{inject}.{part}"] = value[lowrank:]


def _reshard(tables: list[Any], shard_sizes: list[int]) -> list[Any]:
    """Re-slice consecutive row tables into shards of ``shard_sizes`` rows,
    zero-padding the tail (mlx-vlm rounds the row count up)."""
    import mlx.core as mx

    shards = []
    table_index, row = 0, 0
    for size in shard_sizes:
        pieces, need = [], size
        while need and table_index < len(tables):
            table = tables[table_index]
            take = min(need, table.shape[0] - row)
            pieces.append(table[row : row + take])
            need -= take
            row += take
            if row == table.shape[0]:
                table_index, row = table_index + 1, 0
        if need:
            like = tables[0]
            pieces.append(mx.zeros((need, *like.shape[1:]), dtype=like.dtype))
        shards.append(pieces[0] if len(pieces) == 1 else mx.concatenate(pieces))
    if table_index < len(tables):
        raise ValueError(
            "n-gram tables hold more rows than the model's shards "
            f"({sum(t.shape[0] for t in tables)} > {sum(shard_sizes)})"
        )
    return shards


def _ngram_embedding(model: Any, layer: int) -> Any:
    return model.language_model.model.layers[layer].ple.ple_embedding


def convert_to_mlx_vlm_layout(model: Any, weights: dict[str, Any]) -> dict[str, Any]:
    """Rewrite mlx-lm-layout Qwen4 ``weights`` into mlx-vlm's layout.

    ``model`` is the mlx-vlm model being loaded: its config gives the low-rank
    width, the patch geometry, the shard sizes and the n-gram hash constants
    (which mlx-vlm keeps as parameters and the mlx-lm port rebuilds).
    """
    text_config = getattr(model.config, "text_config", model.config)
    lowrank = int(text_config.hc_lowrank)
    out: dict[str, Any] = {}
    head_tables: dict[str, dict[int, str]] = {}

    for key, value in weights.items():
        if key.startswith(_VISION_PREFIX):
            key = "vision_tower." + key[len(_VISION_PREFIX) :]
            if key.endswith("patch_embed.proj.weight") and value.ndim == 2:
                vision = model.config.vision_config
                shape = (
                    int(vision.in_channels),
                    int(vision.temporal_patch_size),
                    int(vision.patch_size),
                    int(vision.patch_size),
                )
                width = shape[0] * shape[1] * shape[2] * shape[3]
                if value.shape[1] != width:
                    raise ValueError(
                        f"{key}: expected a flattened {shape} patch embedding "
                        f"({width} columns), got {value.shape[1]}; a quantized "
                        "vision tower is not supported"
                    )
                value = value.reshape(value.shape[0], *shape).transpose(0, 2, 3, 4, 1)
            out[key] = value
            continue
        match = _HEAD_TABLE_RE.match(key)
        if match is not None:
            head_tables.setdefault(match[1], {})[int(match[3])] = key
        if key.endswith(_FOLDED_NORMS):
            value = value - 1.0
        out["language_model." + key] = value

    for key in [k for k in out if k.endswith(".input_mix_weight_down.weight")]:
        if out[key].shape[0] > lowrank:
            _split_block_inject(
                out, key[: -len(".input_mix_weight_down.weight")], lowrank
            )

    for prefix, heads in head_tables.items():
        layer = int(_HEAD_TABLE_RE.match(heads[0])[2])  # type: ignore[index]
        embedding = _ngram_embedding(model, layer)
        shard_sizes = list(embedding.ngram_embedding.shard_sizes)
        target = "language_model." + prefix
        for part in _QUANT_PARTS:
            keys = [f"{target}{head}.{part}" for head in range(len(heads))]
            if keys[0] not in out:
                continue
            tables = [out.pop(k) for k in keys]
            for index, shard in enumerate(_reshard(tables, shard_sizes)):
                out[f"{target}shards.{index}.{part}"] = shard
        constants = target[: -len("ngram_embedding.")]
        for name in (
            "layer_multipliers",
            "ngram_heads_vocab_sizes",
            "ngram_heads_offsets",
        ):
            out[constants + name] = getattr(embedding, name)
    return out


def install_qwen4_mlx_lm_layout_hook() -> None:
    """Make mlx-vlm's Qwen4 ``sanitize`` accept mlx-lm-layout checkpoints.

    ``qwen4_moe`` and ``qwen4_exp`` share one ``Model`` class, so one wrapper
    covers both. Any other layout passes through untouched. Idempotent.
    """
    global _original_sanitize
    try:
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model
    except Exception as exc:  # noqa: BLE001 - must not fail other VLMs' loads
        logger.debug("mlx-vlm qwen4_exp model unavailable (%s); no layout hook", exc)
        return
    with _lock:
        if _original_sanitize is not None:
            return
        original = Model.sanitize

        def sanitize(self: Any, weights: dict[str, Any]) -> dict[str, Any]:
            if is_mlx_lm_layout(weights):
                logger.info(
                    "Qwen4 checkpoint is in the mlx-lm layout; converting %d "
                    "tensors to the mlx-vlm layout at load",
                    len(weights),
                )
                weights = convert_to_mlx_vlm_layout(self, weights)
            return original(self, weights)

        Model.sanitize = sanitize  # type: ignore[method-assign]
        _original_sanitize = original
