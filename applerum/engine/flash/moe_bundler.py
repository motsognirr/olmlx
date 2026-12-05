"""Repack MoE expert weights into bundled format for flash inference.

Each expert's gate_proj, up_proj, and down_proj weight matrices are stored
contiguously in a .flashexperts file, enabling efficient per-expert SSD reads.

Supports both regular (float16) and quantized (4-bit MXFP4, etc.) models.
Quantized weights are preserved in their packed form (no dequantization).
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from applerum.engine.flash import _ssd_base
from applerum.engine.flash._ssd_base import HeaderSpec

logger = logging.getLogger(__name__)

MOE_HEADER_MAGIC = 0x464C4D45  # "FLME"
MOE_HEADER_VERSION = 1
MOE_HEADER_SIZE = 128  # bytes

# Body: num_experts(4) hidden(4) intermediate(4) is_quantized(4) bits(4)
# group_size(4) expert_byte_size(8) = 32 bytes. Prefix (magic+version) is 8;
# padding to 128 bytes is handled by the codec.
_MOE_HEADER_SPEC = HeaderSpec(
    magic=MOE_HEADER_MAGIC,
    version=MOE_HEADER_VERSION,
    size=MOE_HEADER_SIZE,
    body_format="<IIIIIIQ",
)

# Map numpy dtype to string for manifest
_DTYPE_TO_STR = {
    np.dtype("float16"): "float16",
    np.dtype("float32"): "float32",
    np.dtype("uint32"): "uint32",
    np.dtype("uint8"): "uint8",
    np.dtype("int8"): "int8",
}


def _encode_moe_header(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    is_quantized: bool,
    bits: int,
    group_size: int,
    expert_byte_size: int,
) -> bytes:
    return _ssd_base.encode_header(
        _MOE_HEADER_SPEC,
        num_experts,
        hidden_size,
        intermediate_size,
        1 if is_quantized else 0,
        bits,
        group_size,
        expert_byte_size,
    )


def parse_moe_header(data: bytes) -> dict:
    """Parse a .flashexperts header. Raises ValueError on bad magic or version."""
    (
        num_experts,
        hidden_size,
        intermediate_size,
        is_quantized_int,
        bits,
        group_size,
        expert_byte_size,
    ) = _ssd_base.parse_header(_MOE_HEADER_SPEC, data)
    return {
        "magic": MOE_HEADER_MAGIC,
        "version": MOE_HEADER_VERSION,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "is_quantized": bool(is_quantized_int),
        "bits": bits,
        "group_size": group_size,
        "expert_byte_size": expert_byte_size,
    }


@dataclass
class MoeExpertLayout:
    """Describes the on-disk layout of one MoE layer's bundled expert weights."""

    layer_idx: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    expert_byte_size: int
    file_path: Path
    offsets: np.ndarray  # uint64 byte offsets for each expert
    is_quantized: bool
    bits: int
    group_size: int
    quant_mode: str = "affine"
    manifest: list[dict] | None = None


# Cache for loaded shard files to avoid re-reading the same shard.
# Bounded to prevent unbounded memory growth with many-shard models.
MAX_SHARD_CACHE_SIZE = 3
_MAX_HEADER_BYTES = 100 * 2**20  # safetensors header sanity cap
_shard_cache: dict[str, dict] = {}


def _cache_shard(sf_path: str) -> dict:
    """Load a shard into the bounded cache, evicting oldest if full."""
    import mlx.core as mx

    if sf_path not in _shard_cache:
        data = mx.load(sf_path)
        while len(_shard_cache) >= MAX_SHARD_CACHE_SIZE:
            del _shard_cache[next(iter(_shard_cache))]
        _shard_cache[sf_path] = data
    return _shard_cache[sf_path]


def _load_tensor(model_dir: Path, name: str, index: dict | None) -> np.ndarray:
    """Load a single tensor from safetensors, handling sharded models.

    Uses mx.load() which handles all dtypes including bfloat16.
    bfloat16 tensors are converted to float16 for numpy compatibility.
    Caches loaded shards to avoid redundant I/O.
    """
    import mlx.core as mx

    if index is not None:
        weight_map = index["weight_map"]
        shard_file = weight_map.get(name)
        if shard_file is None:
            raise KeyError(f"Tensor {name!r} not found in safetensors index")
        sf_path = str(model_dir / shard_file)
    else:
        sf_path = str(model_dir / "model.safetensors")

    tensors = _cache_shard(sf_path)

    if name not in tensors:
        raise KeyError(f"Tensor {name!r} not found in {sf_path}")
    arr = tensors[name]

    # bfloat16 isn't supported by numpy — convert to float16
    if arr.dtype == mx.bfloat16:
        arr = arr.astype(mx.float16)

    mx.eval(arr)
    return np.array(arr)


def _load_safetensors_index(model_dir: Path) -> dict | None:
    """Return the shard index, synthesizing one when a sharded checkpoint lacks it.

    mlx-lm loads every ``*.safetensors`` in the directory, so some exports
    (e.g. RecursiveSI/flint-int4) ship shards without
    ``model.safetensors.index.json``. Build the ``weight_map`` from the shard
    headers — reads only the JSON header, never the tensors. A single
    ``model.safetensors`` keeps the index-less path (``None``).
    """
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        return json.loads(index_path.read_text())
    # Same file set mlx-lm loads; unrelated .safetensors (adapters, stale
    # exports) next to the model are ignored.
    shards = sorted(model_dir.glob("model*.safetensors"))
    if not shards or shards == [model_dir / "model.safetensors"]:
        return None
    weight_map: dict[str, str] = {}
    for shard in shards:
        try:
            size = shard.stat().st_size
            with open(shard, "rb") as f:
                (header_len,) = struct.unpack("<Q", f.read(8))
                # Headers are KiB of JSON; a garbage length must not turn
                # into a multi-GB allocation, even on a multi-GB shard.
                limit = min(size - 8, _MAX_HEADER_BYTES)
                if header_len > limit:
                    raise ValueError(
                        f"header length {header_len} exceeds limit {limit} "
                        "(file size or header cap)"
                    )
                header = json.loads(f.read(header_len))
                if not isinstance(header, dict):
                    raise ValueError("header is not a JSON object")
        except (OSError, struct.error, ValueError) as exc:
            raise ValueError(
                f"{shard}: not a readable safetensors shard ({exc})"
            ) from exc
        for name in header:
            if name != "__metadata__":
                weight_map[name] = shard.name
    return {"weight_map": weight_map}


def _clear_shard_cache():
    """Clear the shard cache to free memory."""
    import mlx.core as mx

    if _shard_cache:
        logger.debug("Clearing shard cache (%d files)", len(_shard_cache))
    _shard_cache.clear()
    mx.clear_cache()


def _try_load_tensor(
    model_dir: Path, name: str, index: dict | None
) -> np.ndarray | None:
    """Load a tensor, returning None if not found."""
    try:
        return _load_tensor(model_dir, name, index)
    except (KeyError, FileNotFoundError):
        return None
    except Exception as e:
        # safetensors raises SafetensorError for missing tensors
        if "does not contain tensor" in str(e):
            return None
        raise


@dataclass
class _ExpertFormat:
    """Describes the detected weight naming convention for a model's MoE experts."""

    layer_prefix: str  # e.g. "model.layers" or "backbone.layers"
    expert_prefix: str  # e.g. "mlp.switch_mlp" or "mixer.switch_mlp"
    projections: tuple[
        str, ...
    ]  # e.g. ("gate_proj", "up_proj", "down_proj") or ("fc1", "fc2")

    def full_prefix(self, layer_idx: int) -> str:
        return f"{self.layer_prefix}.{layer_idx}.{self.expert_prefix}"


def _detect_expert_format(
    model_dir: Path, sample_layer: int, index: dict | None
) -> _ExpertFormat:
    """Detect the full MoE weight naming convention.

    Auto-detects layer prefix (model.layers vs backbone.layers), MoE module
    name, expert container, and projection names (gate_proj/up_proj/down_proj
    vs fc1/fc2).
    """
    _LAYER_PREFIXES = ("model.layers", "backbone.layers", "language_model.model.layers")
    # Layer-level attribute containing the MoE sub-module
    # Gemma 4: .experts  |  Mixtral/Qwen: .mlp  |  Nemotron: .block_sparse_moe
    _MOE_MODULES = ("mlp", "block_sparse_moe", "mixer", "experts")
    # Attribute inside the MoE module holding stacked expert weights
    # Gemma 4: .switch_glu  |  Mixtral: .experts  |  Qwen: .switch_mlp
    # Note: "experts" appears in both tuples — Mixtral uses {layer}.mlp.experts
    # while Gemma 4 uses {layer}.experts.switch_glu; the overlap is intentional.
    _EXPERT_CONTAINERS = ("switch_mlp", "experts", "switch_glu")
    # First projection name to probe for each projection style
    _PROJ_PROBES = (
        ("gate_proj", ("gate_proj", "up_proj", "down_proj")),
        ("fc1", ("fc1", "fc2")),
    )

    def _probe(key_exists):
        for lp in _LAYER_PREFIXES:
            for mod in _MOE_MODULES:
                for cont in _EXPERT_CONTAINERS:
                    for probe, projs in _PROJ_PROBES:
                        name = f"{lp}.{sample_layer}.{mod}.{cont}.{probe}.weight"
                        if key_exists(name):
                            return _ExpertFormat(lp, f"{mod}.{cont}", projs)
        return None

    # Try index first (fast path — dict lookups only)
    if index:
        weight_map = index.get("weight_map", {})
        result = _probe(lambda n: n in weight_map)
        if result:
            return result

    # No index — scan single safetensors file keys
    sf_path = model_dir / "model.safetensors"
    if sf_path.exists():
        tensors = _cache_shard(str(sf_path))
        result = _probe(lambda n: n in tensors)
        if result:
            return result

    raise ValueError(
        f"Cannot find expert weights for layer {sample_layer} "
        f"(tried layer prefixes: {_LAYER_PREFIXES}, "
        f"modules: {_MOE_MODULES}, containers: {_EXPERT_CONTAINERS}, "
        f"projections: gate_proj, fc1)"
    )


def _detect_moe_layers(config: dict) -> list[int]:
    """Return list of layer indices that are MoE layers based on config."""
    # Nemotron-H: hybrid_override_pattern where 'E' = MoE layer
    pattern = config.get("hybrid_override_pattern")
    if pattern is not None:
        num_layers = config.get("num_hidden_layers") or config.get("num_layers", 0)
        if not num_layers:
            raise ValueError(
                "hybrid_override_pattern is set but num_hidden_layers is missing or 0"
            )
        if len(pattern) != num_layers:
            raise ValueError(
                f"hybrid_override_pattern length ({len(pattern)}) != "
                f"num_hidden_layers ({num_layers})"
            )
        return [i for i, c in enumerate(pattern) if c == "E"]

    # Step-3.5: explicit comma-separated MoE layer indices.
    enum = config.get("moe_layers_enum")
    if enum:
        num_layers = config.get("num_hidden_layers") or config.get("num_layers", 0)
        parsed = sorted(int(i) for i in enum.split(","))
        out_of_bounds = [i for i in parsed if i >= num_layers]
        if out_of_bounds:
            raise ValueError(
                f"moe_layers_enum contains indices {out_of_bounds} "
                f"beyond num_hidden_layers ({num_layers}); likely MTP-layer leak"
            )
        return parsed

    num_layers = config.get("num_hidden_layers") or config.get("num_layers", 0)
    first_dense = config.get("first_k_dense_replace", 0)
    # Qwen3-MoE uses decoder_sparse_step instead of moe_layer_freq
    freq_raw = config.get("moe_layer_freq")
    if freq_raw is None:
        freq_raw = config.get("decoder_sparse_step")
    if freq_raw == 0:
        raise ValueError("moe_layer_freq / decoder_sparse_step is 0 — invalid config")
    freq = freq_raw or 1
    # Qwen3-MoE: mlp_only_layers lists dense-MLP layer indices to exclude
    mlp_only = set(config.get("mlp_only_layers") or [])

    moe_layers = []
    for i in range(num_layers):
        if i in mlp_only:
            continue
        if i >= first_dense and (i - first_dense) % freq == 0:
            moe_layers.append(i)
    return moe_layers


def _collect_expert_components(
    model_dir: Path,
    prefix: str,
    index: dict | None,
) -> list[tuple[str, np.ndarray]]:
    """Collect all component arrays for one projection, in order.

    Returns list of (component_name, stacked_array) tuples.
    For quantized: [("weight", arr), ("scales", arr), ("biases", arr)]
    For non-quantized: [("weight", arr)]
    biases may be absent.
    """
    components = []
    weight = _load_tensor(model_dir, f"{prefix}.weight", index)
    components.append(("weight", weight))

    scales = _try_load_tensor(model_dir, f"{prefix}.scales", index)
    if scales is not None:
        components.append(("scales", scales))

    biases = _try_load_tensor(model_dir, f"{prefix}.biases", index)
    if biases is not None:
        components.append(("biases", biases))

    return components


def _collect_all_projections(
    model_dir: Path,
    prefix: str,
    index: dict | None,
    projections: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> tuple[list[tuple[str, str, np.ndarray]], list[dict]]:
    """Collect all components for the given projections.

    Returns:
        (all_components, manifest_entries)
        all_components: [(proj_name, comp_name, stacked_arr), ...]
        manifest_entries: [{"name": "gate_proj.weight", "shape": [...], "dtype": "uint32", "nbytes": N}, ...]
    """
    all_components = []
    manifest = []

    for proj in projections:
        components = _collect_expert_components(model_dir, f"{prefix}.{proj}", index)
        for comp_name, arr in components:
            all_components.append((proj, comp_name, arr))
            # Per-expert shape and size (first dim is num_experts)
            per_expert_shape = list(arr.shape[1:])
            dtype_str = _DTYPE_TO_STR.get(arr.dtype, str(arr.dtype))
            manifest.append(
                {
                    "name": f"{proj}.{comp_name}",
                    "shape": per_expert_shape,
                    "dtype": dtype_str,
                    "nbytes": int(arr[0].nbytes),
                }
            )

    # Also check for per-projection linear biases (e.g., gpt-oss has bias=True)
    for proj in projections:
        bias = _try_load_tensor(model_dir, f"{prefix}.{proj}.bias", index)
        if bias is not None:
            all_components.append((proj, "bias", bias))
            per_expert_shape = list(bias.shape[1:])
            dtype_str = _DTYPE_TO_STR.get(bias.dtype, str(bias.dtype))
            manifest.append(
                {
                    "name": f"{proj}.bias",
                    "shape": per_expert_shape,
                    "dtype": dtype_str,
                    "nbytes": int(bias[0].nbytes),
                }
            )

    return all_components, manifest


# MLX affine quantization supports these bit widths (see mx.quantize docs).
_VALID_QUANT_BITS = {2, 3, 4, 5, 6, 8}


def _quant_params_from_manifest(
    manifest: list[dict], hidden_size: int
) -> tuple[bool, int, int]:
    """Detect (is_quantized, bits, group_size) from a per-layer expert manifest.

    Uses the first gate/fc1 projection weight shape to infer bit-width, and the
    corresponding scales shape to infer group_size. Works for any projection that
    maps hidden_size → intermediate_size (gate_proj, up_proj, fc1).
    """
    weight_entry = next(
        (e for e in manifest if e["name"] in ("gate_proj.weight", "fc1.weight")),
        None,
    )
    if weight_entry is None or weight_entry["dtype"] != "uint32":
        return False, 0, 0
    packed_in = weight_entry["shape"][1]
    bits = round(32 * packed_in / hidden_size)
    if bits not in _VALID_QUANT_BITS:
        raise ValueError(
            f"Inferred bit-width {bits} is not a supported MLX quantization value "
            f"{_VALID_QUANT_BITS}. packed_in={packed_in}, hidden_size={hidden_size}. "
            "The checkpoint may be corrupt or use an unsupported quantization format."
        )
    scales_key = weight_entry["name"].replace(".weight", ".scales")
    scales_entry = next((e for e in manifest if e["name"] == scales_key), None)
    if scales_entry is None:
        raise ValueError(
            f"Expert manifest has quantized weights (dtype=uint32) for "
            f"'{weight_entry['name']}' but no corresponding scales entry "
            f"'{scales_key}'. The checkpoint may be corrupt."
        )
    group_size = round(hidden_size / scales_entry["shape"][1])
    return True, bits, group_size


def bundle_moe_experts(
    model_dir: Path,
    output_dir: Path,
) -> dict[int, MoeExpertLayout]:
    """Bundle MoE expert weights from safetensors into .flashexperts format.

    Reads stacked expert weights directly from safetensors (one tensor at a time)
    and writes per-expert data contiguously to .flashexperts files.

    Args:
        model_dir: Directory containing model safetensors and config.json.
        output_dir: Directory to write .flashexperts files.

    Returns:
        Dict mapping MoE layer index to MoeExpertLayout.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_shard_cache()

    # Read model config (handle wrapper models like Kimi-K2.5)
    raw_config = json.loads((model_dir / "config.json").read_text())
    config = raw_config.get("text_config", raw_config)
    hidden_size = config["hidden_size"]
    intermediate_size = config.get("moe_intermediate_size") or config.get(
        "intermediate_size"
    )
    if intermediate_size is None:
        raise ValueError(
            f"config.json at {model_dir} is missing both "
            "'moe_intermediate_size' and 'intermediate_size'"
        )
    num_experts = (
        config.get("n_routed_experts")
        or config.get("num_local_experts")
        or config.get("num_experts")
        or config.get("moe_num_experts")
    )
    if num_experts is None:
        raise ValueError(
            f"config.json at {model_dir} is missing "
            "'n_routed_experts', 'num_local_experts', 'num_experts', "
            "and 'moe_num_experts'"
        )

    # Check for safetensors index (sharded models)
    index = _load_safetensors_index(model_dir)

    # Detect quantization from config. mlx-community checkpoints with a
    # `text_config` wrapper (e.g. Qwen3.5-35B-A3B-4bit) keep `quantization`
    # at the top level, not under `text_config`, so check both.
    quant_config = config.get("quantization") or raw_config.get("quantization")

    moe_layers = _detect_moe_layers(config)
    if not moe_layers:
        raise ValueError(f"No MoE layers detected in config at {model_dir}")

    logger.info(
        "Bundling %d MoE layers (%d experts each) from %s",
        len(moe_layers),
        num_experts,
        model_dir,
    )

    layouts: dict[int, MoeExpertLayout] = {}

    try:
        # Detect expert weight naming convention
        fmt = _detect_expert_format(model_dir, moe_layers[0], index)
        expert_prefix = fmt.expert_prefix

        # Process first MoE layer to get the expert prefix format and quant_mode.
        first_prefix = fmt.full_prefix(moe_layers[0])
        _, first_manifest = _collect_all_projections(
            model_dir, first_prefix, index, fmt.projections
        )
        # quant_mode is treated as layer-invariant: OptiQ varies bits per layer but
        # always uses "affine" mode. A checkpoint mixing affine and non-affine modes
        # per layer would need a per-layer quant_mode field added here.
        quant_mode = quant_config.get("mode", "affine") if quant_config else "affine"

        for layer_idx in moe_layers:
            prefix = fmt.full_prefix(layer_idx)

            all_components, layer_manifest = _collect_all_projections(
                model_dir, prefix, index, fmt.projections
            )

            # Compute per-layer layout params from actual tensor shapes/dtypes.
            layer_expert_byte_size = sum(entry["nbytes"] for entry in layer_manifest)
            layer_is_quantized, layer_bits, layer_group_size = (
                _quant_params_from_manifest(layer_manifest, hidden_size)
            )

            # Build offset table
            offset_table_size = num_experts * 8
            data_start = MOE_HEADER_SIZE + offset_table_size
            offsets = np.array(
                [data_start + i * layer_expert_byte_size for i in range(num_experts)],
                dtype=np.uint64,
            )

            file_path = output_dir / f"layer_{layer_idx:02d}.flashexperts"
            with open(file_path, "wb") as f:
                f.write(
                    _encode_moe_header(
                        num_experts,
                        hidden_size,
                        intermediate_size,
                        layer_is_quantized,
                        layer_bits,
                        layer_group_size,
                        layer_expert_byte_size,
                    )
                )
                f.write(offsets.tobytes())

                # Batch per-expert: cuts syscalls from N*C to N while
                # holding only one expert's bytes in memory at a time.
                for expert_idx in range(num_experts):
                    expert_bytes = b"".join(
                        arr[expert_idx].tobytes()
                        for _proj, _comp, arr in all_components
                    )
                    f.write(expert_bytes)

            layouts[layer_idx] = MoeExpertLayout(
                layer_idx=layer_idx,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                expert_byte_size=layer_expert_byte_size,
                file_path=file_path,
                offsets=offsets,
                is_quantized=layer_is_quantized,
                bits=layer_bits,
                group_size=layer_group_size,
                manifest=layer_manifest,
            )

            logger.info("Bundled MoE layer %d: %d experts", layer_idx, num_experts)

            # Free memory for this layer
            del all_components
            _clear_shard_cache()
    finally:
        _clear_shard_cache()

    # Write layout JSON. Per-layer manifests are stored under each layer entry so
    # the weight store can parse heterogeneous (mixed-precision) experts correctly.
    # The top-level component_manifest is layer 0's manifest, kept so that an updated
    # reader loading an old (homogeneous) bundle still finds the global manifest.
    # NOTE: an old reader loading a new heterogeneous bundle will use layer 0's manifest
    # for every layer and silently misparse layers with different bit-widths. There is
    # no version gate — rolling back the reader on a heterogeneous bundle is unsupported.
    first_layout = layouts[moe_layers[0]]
    layout_config = {
        "num_moe_layers": len(layouts),
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "is_quantized": first_layout.is_quantized,
        "quant_mode": quant_mode,
        "expert_prefix": expert_prefix,
        "component_manifest": first_manifest,
        "layers": {
            str(idx): {
                "file": layout.file_path.name,
                "num_experts": layout.num_experts,
                "expert_byte_size": layout.expert_byte_size,
                "is_quantized": layout.is_quantized,
                "bits": layout.bits,
                "group_size": layout.group_size,
                "component_manifest": layout.manifest,
            }
            for idx, layout in layouts.items()
        },
    }
    (output_dir / "flash_moe_layout.json").write_text(
        json.dumps(layout_config, indent=2)
    )

    return layouts
