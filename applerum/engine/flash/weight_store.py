"""Flash weight store: load neuron weights from SSD with caching and parallel I/O."""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mlx.core as mx
import numpy as np

from applerum.engine.flash._ssd_base import (
    LayerLruCache,
    close_fds,
    full_pread,
    open_fds,
)
from applerum.engine.flash.bundler import (
    HEADER_SIZE,
    BundledLayerLayout,
    _DTYPE_BYTES,
    parse_header,
)
from applerum.utils import tracing as _tracing

logger = logging.getLogger(__name__)

_NP_DTYPE = {"float16": np.float16, "float32": np.float32, "bfloat16": np.uint16}

# MLX dtype for reinterpreting uint16 storage back to bfloat16
_MX_DTYPE = {"float16": mx.float16, "float32": mx.float32, "bfloat16": mx.bfloat16}


# NeuronCache[int, tuple[mx.array, mx.array, mx.array]] — kept as a named alias
# so the cache's value type is obvious at call sites.
_NeuronCache = LayerLruCache[int, tuple[mx.array, mx.array, mx.array]]


class PreallocatedNeuronBuffer:
    """Pre-allocated DRAM buffer for neuron weights (Paper Section 3.3).

    Maintains fixed-size numpy arrays per gate/up/down projection.
    Uses swap-based eviction and append-based insertion to avoid
    per-call allocation (no mx.stack).
    """

    def __init__(
        self,
        max_neurons: int,
        hidden_size: int,
        dtype=np.float16,
        mx_dtype: mx.Dtype | None = None,
    ):
        self._max = max_neurons
        self._hidden = hidden_size
        self._gate = np.zeros((max_neurons, hidden_size), dtype=dtype)
        self._up = np.zeros((max_neurons, hidden_size), dtype=dtype)
        self._down = np.zeros((max_neurons, hidden_size), dtype=dtype)
        # mx dtype for reinterpretation (e.g. uint16 storage → bfloat16)
        self._mx_dtype = mx_dtype
        self._neuron_to_slot: dict[int, int] = {}
        self._num_used = 0
        # OrderedDict for O(1) LRU: neuron_idx -> None, oldest first
        self._access_order: OrderedDict[int, None] = OrderedDict()
        self._lock = threading.RLock()

    @property
    def lock(self) -> threading.RLock:
        """Expose lock for callers that need atomic check-fetch-insert-read."""
        return self._lock

    @property
    def num_used(self) -> int:
        return self._num_used

    @property
    def capacity(self) -> int:
        """Maximum number of neurons the buffer can hold."""
        return self._max

    def contains(self, neuron_idx: int) -> bool:
        with self._lock:
            return neuron_idx in self._neuron_to_slot

    def touch(self, neuron_indices: list[int]) -> None:
        """Mark the given cached neurons most-recently-used.

        Absent neurons are ignored. Refreshing the LRU order of the neurons
        needed for the current forward *before* inserting its missing batch
        guarantees the inserts evict only unrequested neurons (#624) — safe
        whenever the distinct request count does not exceed ``capacity``.
        """
        with self._lock:
            for idx in neuron_indices:
                if idx in self._access_order:
                    self._access_order.move_to_end(idx)

    def insert(
        self,
        neuron_idx: int,
        gate_data: np.ndarray,
        up_data: np.ndarray,
        down_data: np.ndarray,
    ) -> int:
        """Insert a neuron, evicting LRU if full. Returns slot index."""
        with self._lock:
            # If already present, update in-place
            if neuron_idx in self._neuron_to_slot:
                slot = self._neuron_to_slot[neuron_idx]
                self._gate[slot] = gate_data
                self._up[slot] = up_data
                self._down[slot] = down_data
                self._access_order.move_to_end(neuron_idx)
                return slot

            if self._num_used < self._max:
                slot = self._num_used
                self._num_used += 1
            else:
                # Evict oldest (first item in OrderedDict)
                evict_idx, _ = self._access_order.popitem(last=False)
                slot = self._neuron_to_slot.pop(evict_idx)

            self._gate[slot] = gate_data
            self._up[slot] = up_data
            self._down[slot] = down_data
            self._neuron_to_slot[neuron_idx] = slot
            self._access_order[neuron_idx] = None
            return slot

    def get_matrices(
        self, neuron_indices: list[int]
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return gate_cols, up_cols, down_rows for given neurons."""
        with self._lock:
            slots = [self._neuron_to_slot[idx] for idx in neuron_indices]
            for idx in neuron_indices:
                if idx in self._access_order:
                    self._access_order.move_to_end(idx)
            # Copy numpy data while lock is held to avoid races with concurrent inserts
            gate_data = self._gate[slots].T.copy()
            up_data = self._up[slots].T.copy()
            down_data = self._down[slots].copy()

        gate = mx.array(gate_data)
        up = mx.array(up_data)
        down = mx.array(down_data)
        # Reinterpret uint16 storage as bfloat16 (or other non-native numpy dtype)
        if self._mx_dtype is not None:
            gate = gate.view(self._mx_dtype)
            up = up.view(self._mx_dtype)
            down = down.view(self._mx_dtype)
        return gate, up, down

    def get_cached_indices(
        self, neuron_indices: list[int]
    ) -> tuple[list[int], list[int]]:
        """Return (cached_indices, missing_indices)."""
        with self._lock:
            cached = [idx for idx in neuron_indices if idx in self._neuron_to_slot]
            missing = [idx for idx in neuron_indices if idx not in self._neuron_to_slot]
            return cached, missing


class FlashWeightStore:
    """Manages bundled FFN weights on SSD with parallel I/O and RAM caching."""

    def __init__(
        self,
        flash_dir: Path,
        num_io_threads: int = 32,
        cache_budget_neurons: int = 1024,
        bypass_cache: bool = False,
        use_preallocated_buffer: bool = False,
    ):
        self._flash_dir = flash_dir
        self._use_preallocated = use_preallocated_buffer
        self._executor = ThreadPoolExecutor(max_workers=num_io_threads)
        self._cache: _NeuronCache | None = None
        self._buffers: dict[int, PreallocatedNeuronBuffer] = {}
        self._fds: dict[int, int] = {}
        self._layouts = self._load_layouts()

        if use_preallocated_buffer:
            if cache_budget_neurons < 1:
                raise ValueError(
                    "flash_cache_budget_neurons must be >= 1 when "
                    "flash_preallocated_buffer is enabled; a zero-capacity "
                    f"buffer can hold no neurons (got {cache_budget_neurons})."
                )
            for layer_idx, layout in self._layouts.items():
                np_dtype = _NP_DTYPE[layout.dtype]
                # Pass mx_dtype for reinterpretation when numpy can't represent
                # the model dtype natively (e.g. bfloat16 stored as uint16)
                needs_reinterpret = np_dtype != np.float16 and np_dtype != np.float32
                self._buffers[layer_idx] = PreallocatedNeuronBuffer(
                    max_neurons=cache_budget_neurons,
                    hidden_size=layout.hidden_size,
                    dtype=np_dtype,
                    mx_dtype=_MX_DTYPE[layout.dtype] if needs_reinterpret else None,
                )
        else:
            self._cache = LayerLruCache(max_per_layer=cache_budget_neurons)

        try:
            self._fds = open_fds(
                {idx: layout.file_path for idx, layout in self._layouts.items()},
                bypass_cache=bypass_cache,
            )
        except Exception:
            self.close()
            raise

    @property
    def layer_indices(self) -> frozenset[int]:
        """Layer indices with bundled FFN weights in ``flash_layout.json``.

        A layer with an ``.mlp`` but no entry here has no bundled weights —
        wrapping it with a ``FlashMLP`` would ``KeyError`` on the first
        forward (mixed dense/MoE model, #624).
        """
        return frozenset(self._layouts.keys())

    def _load_layouts(self) -> dict[int, BundledLayerLayout]:
        config_path = self._flash_dir / "flash_layout.json"
        config = json.loads(config_path.read_text())

        layouts = {}
        for layer_str, layer_info in config["layers"].items():
            layer_idx = int(layer_str)
            file_path = self._flash_dir / layer_info["file"]

            # Read header and offset table in a single open
            with open(file_path, "rb") as f:
                header = parse_header(f.read(HEADER_SIZE))
                num_neurons = header["num_neurons"]
                offset_table_size = num_neurons * 8
                offsets = np.frombuffer(
                    f.read(offset_table_size), dtype=np.uint64
                ).copy()

            hidden_size = header["hidden_size"]
            dtype = header["dtype"]
            dtype_bytes = _DTYPE_BYTES[dtype]
            neuron_byte_size = hidden_size * dtype_bytes * 3

            layouts[layer_idx] = BundledLayerLayout(
                layer_idx=layer_idx,
                num_neurons=num_neurons,
                hidden_size=hidden_size,
                neuron_byte_size=neuron_byte_size,
                file_path=file_path,
                offsets=offsets,
                dtype=dtype,
            )

        return layouts

    def _read_neuron_raw(
        self, layer_idx: int, neuron_idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read a single neuron's bundled weights from SSD as numpy arrays."""
        layout = self._layouts[layer_idx]
        fd = self._fds[layer_idx]
        offset = int(layout.offsets[neuron_idx])
        raw = full_pread(fd, layout.neuron_byte_size, offset)

        hidden = layout.hidden_size
        np_dtype = _NP_DTYPE[layout.dtype]
        chunk = hidden * _DTYPE_BYTES[layout.dtype]

        gate_col = np.frombuffer(raw[:chunk], dtype=np_dtype).copy()
        up_col = np.frombuffer(raw[chunk : 2 * chunk], dtype=np_dtype).copy()
        down_row = np.frombuffer(raw[2 * chunk : 3 * chunk], dtype=np_dtype).copy()

        return gate_col, up_col, down_row

    def _read_neuron(
        self, layer_idx: int, neuron_idx: int
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Read a single neuron's bundled weights from SSD as mx arrays."""
        gate, up, down = self._read_neuron_raw(layer_idx, neuron_idx)
        mx_gate, mx_up, mx_down = mx.array(gate), mx.array(up), mx.array(down)
        # Reinterpret uint16 storage as bfloat16 when needed
        target_dtype = _MX_DTYPE.get(self._layouts[layer_idx].dtype)
        if target_dtype is not None and mx_gate.dtype != target_dtype:
            mx_gate = mx_gate.view(target_dtype)
            mx_up = mx_up.view(target_dtype)
            mx_down = mx_down.view(target_dtype)
        return mx_gate, mx_up, mx_down

    def load_neurons(
        self,
        layer_idx: int,
        neuron_indices: list[int],
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Load gate_proj columns, up_proj columns, down_proj rows for given neurons.

        Returns:
            gate_cols: (hidden_size, len(neuron_indices))
            up_cols:   (hidden_size, len(neuron_indices))
            down_rows: (len(neuron_indices), hidden_size)
        """
        with _tracing.span(
            "flash.weight_load",
            layer_idx=layer_idx,
            active_neurons=len(neuron_indices),
        ):
            if self._use_preallocated:
                return self._load_neurons_preallocated(layer_idx, neuron_indices)
            return self._load_neurons_cache(layer_idx, neuron_indices)

    def _load_neurons_preallocated(
        self, layer_idx: int, neuron_indices: list[int]
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Load neurons using the preallocated buffer path.

        Determines cached/missing under the lock to prevent TOCTOU races,
        then releases for I/O, then re-acquires to touch-insert-read.

        Before inserting the missing batch the requested neurons are touched
        to most-recently-used, so the inserts evict only *unrequested*
        neurons — this is what stops a requested-but-cached neuron from being
        evicted mid-forward and then KeyError-ing in ``get_matrices`` (#624).
        That guarantee only holds when the number of distinct requested
        neurons does not exceed the buffer capacity, so reject that up front
        with a clear error instead of failing cryptically later.
        """
        buf = self._buffers[layer_idx]

        distinct = set(neuron_indices)
        if len(distinct) > buf.capacity:
            raise RuntimeError(
                f"Flash preallocated-buffer layer {layer_idx} needs "
                f"{len(distinct)} active neurons in one forward but the buffer "
                f"holds only {buf.capacity} (flash_cache_budget_neurons). "
                f"Increase flash_cache_budget_neurons to at least the "
                f"active-neuron count, cap active neurons "
                f"(flash_max_active_neurons), or disable "
                f"flash_preallocated_buffer."
            )

        # Determine missing under lock to prevent concurrent eviction
        with buf.lock:
            _, missing = buf.get_cached_indices(neuron_indices)

        # Fetch missing neurons via parallel I/O (outside lock)
        loaded: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if missing:
            futures = {
                idx: self._executor.submit(self._read_neuron_raw, layer_idx, idx)
                for idx in missing
            }
            for idx, future in futures.items():
                loaded[idx] = future.result()

        # Insert under lock, then check for eviction races
        with buf.lock:
            buf.touch(neuron_indices)
            for idx, (gate, up, down) in loaded.items():
                buf.insert(idx, gate, up, down)
            _, still_missing = buf.get_cached_indices(neuron_indices)
            if not still_missing:
                return buf.get_matrices(neuron_indices)

        # Re-fetch neurons evicted by a concurrent forward (rare path)
        extra = {idx: self._read_neuron_raw(layer_idx, idx) for idx in still_missing}
        with buf.lock:
            buf.touch(neuron_indices)
            for idx, (gate, up, down) in extra.items():
                buf.insert(idx, gate, up, down)
            return buf.get_matrices(neuron_indices)

    def _require_cache(self) -> _NeuronCache:
        """Return the LRU cache, raising if the store is in preallocated-buffer mode.

        Asserts are stripped under ``python -O``, so we use an explicit raise.
        """
        if self._cache is None:
            raise RuntimeError(
                "FlashWeightStore cache is None; "
                "this path must not be reached when use_preallocated_buffer=True"
            )
        return self._cache

    def _load_neurons_cache(
        self, layer_idx: int, neuron_indices: list[int]
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Load neurons via the per-layer LRU cache, fetching missing from SSD."""
        cache = self._require_cache()
        cached = cache.get_batch(layer_idx, neuron_indices)
        missing = [idx for idx in neuron_indices if idx not in cached]

        if missing:
            futures = {
                idx: self._executor.submit(self._read_neuron, layer_idx, idx)
                for idx in missing
            }
            for idx, future in futures.items():
                data = future.result()
                cached[idx] = data
                cache.put(layer_idx, idx, data)

        gate_cols = []
        up_cols = []
        down_rows = []
        for idx in neuron_indices:
            g, u, d = cached[idx]
            gate_cols.append(g)
            up_cols.append(u)
            down_rows.append(d)

        return (
            mx.stack(gate_cols, axis=1),
            mx.stack(up_cols, axis=1),
            mx.stack(down_rows, axis=0),
        )

    def get_cached_indices(
        self, layer_idx: int, neuron_indices: list[int]
    ) -> tuple[list[int], list[int]]:
        """Check which neurons are already cached without loading.

        Returns:
            (cached, missing) — two lists of neuron indices.
        """
        if self._use_preallocated:
            buf = self._buffers[layer_idx]
            with buf.lock:
                return buf.get_cached_indices(neuron_indices)
        return self._require_cache().get_cached_indices(layer_idx, neuron_indices)

    def prefetch_neurons(
        self,
        layer_idx: int,
        neuron_indices: list[int],
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        """Load neurons into cache without returning matrices.

        Used by the speculative prefetcher to warm the cache in the background.
        An external *executor* can be passed to avoid contention with the main
        I/O thread pool; if ``None``, the store's own pool is used.
        """
        pool = executor or self._executor

        if self._use_preallocated:
            buf = self._buffers[layer_idx]
            with buf.lock:
                _, missing = buf.get_cached_indices(neuron_indices)
            if not missing:
                return
            futures = {
                pool.submit(self._read_neuron_raw, layer_idx, idx): idx
                for idx in missing
            }
            results = {}
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
            with buf.lock:
                for idx, (gate, up, down) in results.items():
                    buf.insert(idx, gate, up, down)
        else:
            cache = self._require_cache()
            _, missing = cache.get_cached_indices(layer_idx, neuron_indices)
            if not missing:
                return
            futures = {
                pool.submit(self._read_neuron, layer_idx, idx): idx for idx in missing
            }
            for fut in as_completed(futures):
                cache.put(layer_idx, futures[fut], fut.result())

    def close(self) -> None:
        """Release file descriptors and shut down the I/O thread pool."""
        self._executor.shutdown(wait=True)
        close_fds(self._fds)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
