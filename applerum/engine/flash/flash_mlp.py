"""Flash-aware MLP and WindowManager for LLM in a Flash.

FlashMLP replaces the standard MLP in transformer blocks with a sparse version
that loads only predicted-active neuron weights from SSD.
"""

from __future__ import annotations

import logging
from collections import deque

import mlx.core as mx
import mlx.nn as nn

from typing import TYPE_CHECKING, cast

from applerum.engine.flash.predictor import SparsityPredictor
from applerum.engine.flash.weight_store import FlashWeightStore

if TYPE_CHECKING:
    from applerum.engine.flash.prefetch import Prefetcher

logger = logging.getLogger(__name__)


class WindowManager:
    """Sliding window of recently activated neurons per layer.

    Keeps track of neurons activated in the last k tokens to reduce
    incremental SSD reads between successive tokens.

    When memory_budget_fraction is set, dynamically shrinks the window
    if the total cached neuron count exceeds the budget (Paper Appendix C.3).
    """

    def __init__(
        self,
        num_layers: int,
        window_size: int = 5,
        memory_budget_fraction: float | None = None,
        intermediate_size: int | None = None,
    ):
        self.window_size = window_size
        self._budget_neurons: int | None = None
        if memory_budget_fraction is not None and intermediate_size is not None:
            self._budget_neurons = int(intermediate_size * memory_budget_fraction)

        # Use deque without maxlen when dynamic budgeting is enabled
        if self._budget_neurons is not None:
            self._history: dict[int, deque[set[int]]] = {
                i: deque() for i in range(num_layers)
            }
        else:
            self._history = {i: deque(maxlen=window_size) for i in range(num_layers)}
        self._cached_window: dict[int, set[int]] = {i: set() for i in range(num_layers)}
        self._dirty: dict[int, bool] = {i: False for i in range(num_layers)}

    def get_window(self, layer_idx: int) -> set[int]:
        """Return union of neuron indices from last window_size tokens."""
        if not self._dirty.get(layer_idx, False):
            return self._cached_window.get(layer_idx, set())

        history = self._history.get(layer_idx)
        if not history:
            self._cached_window[layer_idx] = set()
        else:
            result: set[int] = set()
            for indices_set in history:
                result |= indices_set
            self._cached_window[layer_idx] = result
        self._dirty[layer_idx] = False
        return self._cached_window[layer_idx]

    def update(
        self,
        layer_idx: int,
        active_indices: mx.array,
        active_list: list[int] | None = None,
    ) -> None:
        """Record newly activated neurons for this token.

        ``active_list`` lets the caller pass an already-computed
        ``active_indices.tolist()`` so this doesn't re-eval + re-convert the
        same array a second time per layer per token (#636).
        """
        if layer_idx not in self._history:
            if self._budget_neurons is not None:
                self._history[layer_idx] = deque()
            else:
                self._history[layer_idx] = deque(maxlen=self.window_size)
            self._cached_window[layer_idx] = set()
        if active_list is None:
            mx.eval(active_indices)
            active_list = cast(list[int], active_indices.tolist())
        self._history[layer_idx].append(set(active_list))
        self._dirty[layer_idx] = True

        # Enforce max window size for dynamic mode
        if self._budget_neurons is not None:
            while len(self._history[layer_idx]) > self.window_size:
                self._history[layer_idx].popleft()
                self._dirty[layer_idx] = True

        self._adjust_window_size(layer_idx)

    def _adjust_window_size(self, layer_idx: int) -> None:
        """Shrink window if neuron count exceeds memory budget."""
        if self._budget_neurons is None:
            return
        window = self.get_window(layer_idx)
        while len(window) > self._budget_neurons and len(self._history[layer_idx]) > 1:
            self._history[layer_idx].popleft()
            # Recompute union directly instead of going through get_window
            window = set()
            for indices_set in self._history[layer_idx]:
                window |= indices_set
            self._cached_window[layer_idx] = window
            self._dirty[layer_idx] = False
        if len(window) > self._budget_neurons:
            logger.warning(
                "Layer %d: window has %d neurons but budget is %d "
                "(single token exceeds budget)",
                layer_idx,
                len(window),
                self._budget_neurons,
            )

    def reset(self) -> None:
        """Clear all window state (new conversation)."""
        for layer_idx in self._history:
            self._history[layer_idx].clear()
            self._cached_window[layer_idx] = set()
            self._dirty[layer_idx] = False


class FlashMLP(nn.Module):
    """Drop-in replacement for standard MLP that loads weights on demand.

    Instead of holding gate_proj/up_proj/down_proj in GPU memory, uses a
    SparsityPredictor + FlashWeightStore to load only active neurons.
    """

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        intermediate_size: int,
        predictor: SparsityPredictor,
        weight_store: FlashWeightStore,
        window_manager: WindowManager,
        sparsity_threshold: float = 0.5,
        min_active_neurons: int = 128,
        max_active_neurons: int | None = None,
        prefetcher: Prefetcher | None = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.predictor = predictor
        self.weight_store = weight_store
        self.window_manager = window_manager
        self.sparsity_threshold = sparsity_threshold
        self.min_active_neurons = min_active_neurons
        self.max_active_neurons = max_active_neurons
        self.prefetcher = prefetcher

    def __call__(self, x: mx.array) -> mx.array:
        """Sparse FFN forward pass."""
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.hidden_size)

        # Wait for any pending prefetch for THIS layer (submitted by the
        # previous layer's call to prefetcher.submit).
        if self.prefetcher is not None:
            self.prefetcher.wait(self.layer_idx)

        # Predict active neurons
        predicted = self.predictor.predict_active(
            flat_x,
            threshold=self.sparsity_threshold,
            min_neurons=self.min_active_neurons,
            max_neurons=self.max_active_neurons,
        )
        predicted_list = predicted.tolist()  # implicitly evaluates

        # Union with window (sets, no MLX→Python→MLX roundtrip)
        window = self.window_manager.get_window(self.layer_idx)
        if window:
            combined = sorted(set(predicted_list) | window)
        else:
            combined = predicted_list

        # Update window before submit — update calls mx.eval internally,
        # and submit enqueues prediction to a background thread whose
        # mx.eval must not overlap with the main thread's mx.eval.
        self.window_manager.update(
            self.layer_idx, predicted, active_list=predicted_list
        )

        # Start prefetch for the NEXT layer before blocking on current I/O.
        # Uses flat_x (pre-MLP hidden state) as an approximate signal for
        # the next layer's activation pattern.  After this call returns,
        # the main thread must avoid mx.eval until the next wait() call
        # to prevent deadlock with the prediction thread.
        if self.prefetcher is not None:
            self.prefetcher.submit(self.layer_idx, flat_x)

        # Load weights from store (blocking — but next layer I/O is in flight)
        gate_cols, up_cols, down_rows = self.weight_store.load_neurons(
            self.layer_idx, combined
        )

        # Sparse SwiGLU forward (all lazy — no mx.eval)
        gate_out = flat_x @ gate_cols
        up_out = flat_x @ up_cols
        act = mx.sigmoid(gate_out) * gate_out * up_out
        output = act @ down_rows

        return output.reshape(orig_shape)
