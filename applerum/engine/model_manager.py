from __future__ import annotations

import asyncio
import gc
import importlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx

from applerum.config import FlashMoeConfig, experimental as global_experimental
from applerum.config import SPECTRAL_CALIBRATIONS, resolve_experimental, settings
from applerum.engine.registry import (
    _FLASH_MOE_INCOMPATIBLE_STRATEGIES,
    AdapterConfig,
    ModelRegistry,
    ResolvedFlashConfig,
    SpeculativeConfig,
)
from applerum.utils import memory as memory_utils
from applerum.utils.loop_affinity import assert_loop_thread
from applerum.engine.template_caps import TemplateCaps, detect_caps
from applerum.engine.prompt_cache import CachedPromptState, PromptCacheStore  # noqa: F401

# Speculative-decoder draft loaders live in a focused mixin module (#454).
# ``_resolve_attention_causal`` is re-exported for back-compat with tests that
# import it from here.
from applerum.engine.speculative_loaders import (
    SpeculativeLoaderMixin,
    _resolve_attention_causal as _resolve_attention_causal,
)

if TYPE_CHECKING:
    from applerum.models.store import ModelStore

from applerum.models.store import _dir_size, _strip_ollama_tag
from applerum.engine.kv_budget import resolve_context_length

# Extracted helper modules (#split-large-modules). Re-exported here so
# `from applerum.engine.model_manager import X` and facade-level monkeypatch
# targets keep working for code that still lives in this module.
from applerum.engine.model_load_utils import (  # noqa: F401
    _sanitize_model_config_in_place,
    _ensure_tokenizer_eos_in_stops,
    _materialize_module_buffers,
    _materialize_image_model,
    _load_with_model_type_fallback,
    _quantize_language_tower,
    _load_gemma4_unified_text,
    _maybe_load_gemma4_unified_text,
)
from applerum.engine.image_gen import (  # noqa: F401
    translate_mflux_errors as _translate_mflux_import_errors,
)
from applerum.engine.moe_fusion import fuse_switch_glu_layers, unfuse_switch_glu_layers
from applerum.engine.cache_capabilities import (  # noqa: F401
    _is_serializable_cache,
    _kv_quant_blocks_snapshot,
    _TRIMMABLE_CACHE_CLASSES,
    _cache_supports_trim,
    _PERSISTABLE_CACHE_CLASSES,
    _PERSISTABLE_CACHE_CLASSES_WITH_CHECKPOINT,
    _layer_layout_is_mixed_excluded,
    _cache_supports_checkpoint_persistence,
    _cache_supports_persistence,
    _VLM_CHECKPOINT_MODEL_TYPES,
    _vlm_checkpoint_capable,
    _vlm_model_type,
)
from applerum.engine.loaded_model import (  # noqa: F401
    ModelLoadTimeoutError,
    SpectralCalibrationMissingError,
    ShardCalibrationMissingError,
    ActiveRequestsError,
    ModelNotFoundError,
    structural_copy,
    LoadedModel,
    _is_cross_encoder_config,
    parse_keep_alive,
)

logger = logging.getLogger(__name__)

#: Upper bound on how long ``stop()`` waits for orphaned load threads and
#: in-flight result closes before abandoning them (Python can't interrupt
#: native threads).
_STOP_DRAIN_TIMEOUT = 5.0

#: Default max tokens collected per head during SpectralQuant calibration.
#: Duplicated from spectralquant_calibrate (which imports numpy/mlx_lm
#: eagerly) to avoid pulling those imports into lightweight CLI paths.
_SPECTRAL_DEFAULT_MAX_TOKENS_PER_HEAD = 8192
_SPECTRAL_DEFAULT_NUM_SAMPLES = 256


def _spectral_prepare_cmd(hf_path: str, method: str, bits: int) -> str:
    """The ``applerum spectral prepare`` invocation that produces ``method:bits``."""
    cmd = f"applerum spectral prepare {hf_path}"
    if bits != 4:  # 4 is calibrate_model's default avg_bits
        cmd += f" --avg-bits {bits}"
    if SPECTRAL_CALIBRATIONS[method][0] != "reconstruction":
        cmd += f" --objective {SPECTRAL_CALIBRATIONS[method][0]}"
    return cmd


# Exceptions from mlx-lm.load() that indicate the model simply isn't
# compatible with mlx-lm and should be retried with mlx-vlm.  Errors like
# ImportError, MemoryError, and RuntimeError indicate real problems that
# should propagate immediately.
_FALLBACK_EXCEPTIONS = (
    ValueError,
    KeyError,
    FileNotFoundError,
    OSError,
    json.JSONDecodeError,
)


class ModelManager(SpeculativeLoaderMixin):
    """Manages loading/unloading of MLX models with LRU eviction."""

    def __init__(
        self,
        registry: ModelRegistry,
        store: ModelStore | None = None,
        distributed_group: Any = None,
        distributed_strategy: str = "tensor",
        distributed_layer_counts: list[int] | None = None,
    ):
        self.registry = registry
        self.store = store
        self._distributed_group = distributed_group
        self._distributed_strategy = distributed_strategy
        self._distributed_layer_counts = distributed_layer_counts
        self._loaded: dict[str, LoadedModel] = {}
        self._lock = asyncio.Lock()
        self._expiry_task: asyncio.Task | None = None
        self._pending_cleanups: dict[str, asyncio.Task] = {}
        self._pending_load_tasks: dict[str, asyncio.Task] = {}
        # In-flight closes of abandoned load results (#759), keyed like
        # ``_pending_load_tasks``. A deferred cleanup moves its entry from
        # that dict to this one with no await in between, so ``stop()``
        # always sees exactly one of them and waits for the close.
        self._pending_result_closes: dict[str, asyncio.Future] = {}
        self._flush_lock = asyncio.Lock()
        self._flush_thread_lock = threading.Lock()

    def start_expiry_checker(self):
        self._expiry_task = asyncio.create_task(self._check_expiry_loop())

    async def stop(self):
        if self._expiry_task:
            self._expiry_task.cancel()
            try:
                await self._expiry_task
            except asyncio.CancelledError:
                pass
        for task in self._pending_cleanups.values():
            task.cancel()
        if self._pending_cleanups:
            await asyncio.gather(
                *self._pending_cleanups.values(), return_exceptions=True
            )
        self._pending_cleanups.clear()
        # Drain orphaned load tasks (so their exceptions are retrieved) and
        # in-flight result closes. Snapshot first: the awaits below yield, and
        # a concurrent ensure_loaded timing out would mutate the dicts.
        # The underlying threads can't be interrupted (Python limitation)
        # so use a bounded timeout to avoid blocking shutdown indefinitely.
        pending_loads = list(self._pending_load_tasks.items())
        pending_closes = list(self._pending_result_closes.values())
        if pending_loads or pending_closes:
            # ``asyncio.wait`` (not ``wait_for(gather(...))``) so a timeout
            # leaves the tasks running: cancelling a ``to_thread`` task marks
            # it done while its thread still allocates, which would both read
            # as "drained" (flushing Metal under the live thread) and discard
            # a load result that still needs closing.
            _done, not_done = await asyncio.wait(
                [task for _, task in pending_loads] + pending_closes,
                timeout=_STOP_DRAIN_TIMEOUT,
            )
            for fut in _done:
                if not fut.cancelled():
                    fut.exception()  # retrieve so it isn't logged as unhandled
            drained = not not_done
            if not drained:
                logger.warning(
                    "Timed out waiting for orphaned load thread(s) / result "
                    "close(s) to finish; they will be abandoned on process exit"
                )
            # Close what finished orphaned loads own (#759) — their deferred
            # cleanup was cancelled above before it could.
            for name, task in pending_loads:
                if not task.done() or task.cancelled() or task.exception():
                    continue
                model, *_rest, spec_decoder = task.result()
                try:
                    await asyncio.to_thread(
                        self._close_load_result, name, model, spec_decoder
                    )
                except ExceptionGroup:
                    pass  # already logged per-resource
            # Only flush when all threads finished — if the drain timed out,
            # threads are still allocating and mx.clear_cache() is unsafe.
            if drained:
                await self._flush_metal()
        self._pending_load_tasks.clear()
        self._pending_result_closes.clear()
        # Close all still-resident models before dropping them — otherwise
        # Flash prefetcher/weight-store executors (threads + per-layer fds),
        # batch schedulers, and the whisper ModelHolder strong reference leak
        # (#626). ``stop()`` is the documented lifecycle exit (used by tests and
        # any embedding of the manager); process exit only masks this in prod.
        resident = list(self._loaded.values())
        self._loaded.clear()
        if resident:
            await self._close_evictees(resident)

    def _resolve_keep_alive(self, keep_alive: int | str | None) -> float | None:
        """Parse keep_alive, falling back to the global default."""
        return parse_keep_alive(
            keep_alive if keep_alive is not None else settings.default_keep_alive
        )

    @staticmethod
    def _close_load_result(name: str, model: Any, speculative_decoder: Any) -> None:
        """Release resources owned by a load result that never got registered.

        A load abandoned after ``_load_model_and_shard`` returned (post-load
        ``MemoryError``, a timed-out/cancelled load whose thread finishes
        later) has no ``LoadedModel`` for ``_close_loaded_model`` to close,
        but the result still owns the same leak-prone resources (#759): a
        speculative decoder holding ``_GDN_PATCH_LOCK`` (its ``__del__``
        never fires — the class patch closure keeps it alive, so the next
        hybrid speculative load would block forever in ``acquire()``), and a
        Flash weight store with per-layer fds and an I/O pool. Same order and
        error contract as ``_close_loaded_model``.
        """
        errors: list[BaseException] = []
        if getattr(model, "prefetcher", None) is not None:
            try:
                model.prefetcher.close()
            except Exception as exc:
                logger.exception("Error closing prefetcher for %s", name)
                errors.append(exc)
        weight_store = getattr(model, "_weight_store", None)
        if weight_store is not None:
            try:
                weight_store.close()
            except Exception as exc:
                logger.exception("Error closing weight store for %s", name)
                errors.append(exc)
        if speculative_decoder is not None:
            try:
                speculative_decoder.close()
            except Exception as exc:
                logger.exception("Error closing speculative decoder for %s", name)
                errors.append(exc)
        if errors:
            raise ExceptionGroup(f"Errors closing abandoned load of {name}", errors)

    @staticmethod
    def _close_loaded_model(lm: "LoadedModel") -> None:
        """Release resources held by a LoadedModel.

        Used by every lifecycle exit (explicit unload, LRU eviction, keep-alive
        expiry). Without this, Flash models leak ThreadPoolExecutor workers and
        per-layer file descriptors on eviction/expiry — issue #178.

        Order matters: prefetcher tasks submit into the weight store's pool, so
        the prefetcher must shut down before the weight store. Closing the
        speculative decoder (not just dropping the reference) is required when
        it owns a ``GDNStateCapture`` for a hybrid linear-attention
        target/draft: the class-level monkey-patch holds a strong reference to
        the capture instance via its closure, so ``__del__`` never fires and
        the patch lock stays held until ``close()`` is called explicitly.

        Each close() is attempted independently and logged at point of
        failure. On any error, always raises an ``ExceptionGroup`` carrying
        every failure — even when only one resource failed — so callers see
        a stable exception type. Without this, code writing
        ``except RuntimeError:`` around the single-failure case would
        silently miss a two-failure case. Use ``except*`` (PEP 654) to
        handle individual member types.

        Python's nested-try/finally would otherwise silently discard
        earlier exceptions when a later finally also raised.
        """
        errors: list[BaseException] = []
        # Drop xgrammar compile cache entries keyed on this tokenizer's id
        # while the tokenizer is still alive. After this returns,
        # ``_close_evictees`` nulls the LoadedModel's tokenizer reference
        # and CPython may recycle the address for a future tokenizer.
        # Runs FIRST so no other close step's failure can skip it
        # (issue #464); it has no ordering dependency on the other
        # resources. The grammar cache also validates entry ownership via
        # weakrefs, so even a failure here cannot lead to a stale grammar
        # being served — this drop is the deterministic, eager path.
        # Must use ``lm.text_tokenizer`` (the HF tokenizer,
        # post-VLM-unwrap) to match what ``_install_grammar_processor``
        # keyed the cache on.
        #
        # Whisper models (issue #366) return ``tokenizer=None``; guard the
        # grammar drop so it doesn't choke on the missing tokenizer.
        #
        # Adapter entries (issue #362) SHARE the base model's tokenizer object,
        # so they must NOT drop its grammar cache — the base (and any sibling
        # adapters) still use it. The base's own close drops it once its last
        # adapter is gone (``_adapter_child_refs`` keeps the base pinned until
        # then). Skipping here mirrors the grammar-tokenizer-identity invariant.
        # Image models (#723) likewise carry no tokenizer.
        if not (lm.is_whisper or lm.is_tts or lm.is_image or lm.adapter_base):
            try:
                from applerum.engine import grammar as _grammar

                _grammar.drop_for_tokenizer(lm.text_tokenizer)
            except Exception as exc:
                logger.exception("Error dropping grammar cache for %s", lm.name)
                errors.append(exc)
        if getattr(lm.model, "prefetcher", None) is not None:
            try:
                lm.model.prefetcher.close()
            except Exception as exc:
                logger.exception("Error closing prefetcher for %s", lm.name)
                errors.append(exc)
        if lm.weight_store is not None:
            try:
                lm.weight_store.close()
                # Null only on success — if close() raised, the store may
                # be partially closed (executor mid-drain). Preserving the
                # reference lets a future cleanup path (or test) inspect
                # the failed object instead of orphaning it. Same reasoning
                # for speculative_decoder below.
                lm.weight_store = None
            except Exception as exc:
                logger.exception("Error closing weight store for %s", lm.name)
                errors.append(exc)
        if lm.speculative_decoder is not None:
            try:
                lm.speculative_decoder.close()
                lm.speculative_decoder = None
            except Exception as exc:
                logger.exception("Error closing speculative decoder for %s", lm.name)
                errors.append(exc)
        if lm.batch_scheduler is not None:
            # Idle by the active_refs contract (no in-flight sequences when
            # a model is closed); close() cancels anything queued and lets
            # the manager task exit.
            try:
                lm.batch_scheduler.close()
                lm.batch_scheduler = None
            except Exception as exc:
                logger.exception("Error closing batch scheduler for %s", lm.name)
                errors.append(exc)
        # Free GPU memory held by prompt caches.  CachedPromptState entries
        # hold per-layer KV cache buffers (deepest GPU consumer besides
        # weights).  Uses clear() which also deletes on-disk entries for this
        # model — correct for a full eviction since any previously-offloaded
        # caches are permanently stale.
        #
        # Model and tokenizer are NOT nulled here — _close_evictees handles
        # that on the event loop after the worker thread joins, so concurrent
        # inference callers holding a LoadedModel reference are not exposed to
        # the null mid-request.
        if lm.prompt_cache_store is not None:
            try:
                lm.prompt_cache_store.clear()
                # Null on success (consistent with weight_store /
                # speculative_decoder) so re-entry from the
                # _close_evictees drain skips a redundant clear().
                lm.prompt_cache_store = None
            except Exception as exc:
                logger.exception("Error clearing prompt cache for %s", lm.name)
                errors.append(exc)
        if getattr(lm, "vlm_prompt_cache_store", None) is not None:
            # Guarded like every other step: an unguarded raise here used
            # to skip the remaining cleanup AND escape as a bare exception
            # that ``unload()``'s ``except ExceptionGroup`` doesn't absorb
            # (issue #464).
            try:
                lm.vlm_prompt_cache_store.clear()
                lm.vlm_prompt_cache_store = None
            except Exception as exc:
                logger.exception("Error clearing VLM prompt cache for %s", lm.name)
                errors.append(exc)
        # ``lm.model.prefetcher`` is intentionally not nulled — it lives on
        # the FlashModelWrapper, not on the LM bookkeeping, and the wrapper
        # goes away with the LM.
        # Whisper models (issue #366) are injected into mlx_whisper's
        # module-level ModelHolder by generate_transcription so transcribe()
        # reuses the managed weights. ModelManager owns that lifetime, so on
        # close we must drop the holder's strong reference — otherwise the
        # float16 GPU weights survive eviction/expiry until the next
        # transcription overwrites them. Guard on identity so closing one
        # whisper model doesn't clear a different one still referenced.
        if lm.is_whisper:
            try:
                import importlib

                # NOTE: import the submodule via importlib — mlx_whisper's
                # __init__ rebinds the ``transcribe`` attribute to the
                # function, shadowing the submodule for ``import ... as``.
                whisper_transcribe = importlib.import_module("mlx_whisper.transcribe")
                holder = whisper_transcribe.ModelHolder
                if holder.model is lm.model:
                    holder.model = None
                    holder.model_path = None
            except Exception as exc:
                logger.exception("Error clearing whisper ModelHolder for %s", lm.name)
                errors.append(exc)
        if errors:
            raise ExceptionGroup(f"Errors closing resources for {lm.name}", errors)

    @staticmethod
    def _flush_metal_impl() -> None:
        gc.collect()
        mx.synchronize()
        mx.clear_cache()

    def _flush_metal_sync(self) -> None:
        """Thread-safe wrapper for :meth:`_flush_metal_impl`.

        Acquires ``_flush_thread_lock`` so that a thread-pool caller
        (``_load_model_and_shard``) and an event-loop caller
        (``_flush_metal`` via ``asyncio.to_thread``) cannot run
        ``mx.clear_cache()`` concurrently — the MLX allocator is not
        safe under concurrent clear from separate threads."""

        with self._flush_thread_lock:
            self._flush_metal_impl()

    def _clear_metal_cache_serialized(self) -> None:
        """``mx.clear_cache()`` under ``_flush_thread_lock``.

        For load-thread callers that only need the cache released (MoE
        gate/up fusion, once per block), without the full
        ``gc.collect`` + ``mx.synchronize`` of :meth:`_flush_metal_sync`.
        """
        with self._flush_thread_lock:
            mx.clear_cache()

    async def _flush_metal(self) -> None:
        """Async wrapper for :meth:`_flush_metal_sync`.

        Serialises via ``_flush_lock`` so that concurrent callers from the
        event loop (e.g. eviction flush + deferred cleanup flush arriving
        together) do not all drain the Metal queue in parallel.  Offloads
        the actual drain to a worker thread so the event loop stays
        responsive while the GPU command queue drains.
        """
        async with self._flush_lock:
            await asyncio.to_thread(self._flush_metal_sync)

    def _pop_lru_evictees(self) -> list[LoadedModel]:
        """Pop LRU evictees from ``_loaded`` until below max_loaded_models.

        Must be called while holding ``self._lock``. Returns the popped
        models for the caller to close via :meth:`_close_evictees` after
        the lock is released. Raises ``RuntimeError`` if all loaded
        models are in active use.

        The pop / close split exists because ``_close_loaded_model`` calls
        ``executor.shutdown(wait=True)`` on the prefetcher (16 threads)
        and weight store (32 threads). Doing that join while holding
        ``self._lock`` stalls every other ``ensure_loaded`` caller —
        including one that just wants to return an already-loaded model
        — for the full duration of the join. Issue #315.
        """
        evictees: list[LoadedModel] = []
        while len(self._loaded) >= settings.max_loaded_models:
            # A base with loaded adapters (``_adapter_child_refs > 0``) is
            # pinned: its weights are shared by those adapters (issue #362).
            evictable = {
                k: v
                for k, v in self._loaded.items()
                if v.active_refs == 0 and v._adapter_child_refs == 0
            }
            if not evictable:
                # Close the victims already popped this call before bailing —
                # they're gone from ``_loaded`` and would otherwise leak their
                # prefetcher/weight-store pools (threads + fds) + disk cache +
                # grammar-cache drops, since the caller never receives the list
                # to close (#626). A synchronous close under the lock is fine on
                # this hard-failure path (nothing can be loaded anyway).
                for victim in evictees:
                    try:
                        self._close_loaded_model(victim)
                    except Exception:
                        logger.warning(
                            "Error closing evictee %s during failed eviction",
                            victim.name,
                            exc_info=True,
                        )
                raise RuntimeError(
                    "All loaded models are in use, cannot evict to load a new model"
                )
            oldest_name = min(evictable, key=lambda k: evictable[k].loaded_at)
            logger.info("Evicting model %s", oldest_name)
            victim = self._loaded.pop(oldest_name)
            self._detach_adapter_locked(victim)
            evictees.append(victim)
        return evictees

    def _pop_one_idle_lru(self, exclude: str | None = None) -> LoadedModel | None:
        """Pop the oldest idle (``active_refs == 0``) model, or None if none.

        Unlike :meth:`_pop_lru_evictees`, this is driven by memory pressure
        rather than the ``max_loaded_models`` count, and never raises when
        every model is active — it simply returns None so the caller can
        stop evicting and proceed (a model in active use cannot be freed).

        ``exclude`` names a model that must never be popped — the pressure
        loop passes the model it is about to load so that a concurrent caller
        which loaded the same model during the lock-release window (and whose
        ``active_refs`` is still 0 until inference starts) is not closed out
        from under it, which would also make this caller load a duplicate.

        Must be called while holding ``self._lock``. The caller closes the
        returned model via :meth:`_close_evictees` after releasing the lock
        (same pop / close split as ``_pop_lru_evictees`` — issue #315).
        """
        idle = {
            k: v
            for k, v in self._loaded.items()
            if v.active_refs == 0 and v._adapter_child_refs == 0 and k != exclude
        }
        if not idle:
            return None
        oldest_name = min(idle, key=lambda k: idle[k].loaded_at)
        victim = self._loaded.pop(oldest_name)
        self._detach_adapter_locked(victim)
        return victim

    def _detach_adapter_locked(self, lm: "LoadedModel") -> None:
        """Decrement an adapter's base child-ref as the adapter leaves _loaded.

        Mirrors the increment in :meth:`_load_adapter_model`. Must run on the
        loop thread while holding ``self._lock`` (same affinity as every other
        ``_loaded`` / child-ref mutation, issue #463 / #362).
        """
        base_name = lm.adapter_base
        if not base_name:
            return
        base = self._loaded.get(base_name)
        if base is not None and base._adapter_child_refs > 0:
            base._adapter_child_refs -= 1

    # Base architectures that LoRA hot-swap does not support (issue #362). Each
    # has a structural reason: VLMs use a processor (not a bare tokenizer) and
    # route through mlx-vlm; flash models carry an SSD weight store / prefetcher
    # that a structural copy would alias unsafely; distributed models are
    # sharded; speculative decoders own a separate lifecycle/stream; KV-quant
    # caches deepcopy-share Metal-bound buffers; whisper/tts/reranker/image
    # models aren't chat LMs.
    @staticmethod
    def _reject_adapter_base(base_lm: "LoadedModel") -> None:
        reason = None
        if base_lm.is_vlm:
            reason = "vision-language models"
        elif base_lm.is_flash or base_lm.is_flash_moe:
            reason = "flash / flash-MoE models"
        elif base_lm.is_distributed:
            reason = "distributed (sharded) models"
        elif (
            base_lm.is_whisper
            or base_lm.is_tts
            or base_lm.is_reranker
            or base_lm.is_image
        ):
            reason = "whisper / tts / reranker / image models"
        elif base_lm.speculative_decoder is not None:
            reason = "speculative-decoding models"
        elif base_lm.kv_cache_quant:
            reason = "KV-cache-quantized models"
        if reason is not None:
            raise ValueError(
                f"LoRA adapters are not supported on {reason} (base '{base_lm.name}')"
            )

    @staticmethod
    def _build_adapter_model(base_model: Any, adapter_dir: str) -> Any:
        """Structural-copy *base_model* and apply the adapter at *adapter_dir*.

        Runs in a worker thread (like the base model load) — it shares the
        base's weight arrays and only allocates the small LoRA deltas. The new
        params are eagerly evaluated so no Metal-stream-bound lazy graph crosses
        back to the loop thread (the snapshot-persistence invariant).
        """
        from mlx_lm.tuner.utils import load_adapters

        adapter_model = structural_copy(base_model)
        # Adapters address switch_mlp.gate_proj / up_proj by name and load
        # with strict=False, so on a fused base their expert weights would be
        # dropped silently. Unfuse the copy only, using views (no copy).
        unfuse_switch_glu_layers(adapter_model)
        load_adapters(adapter_model, adapter_dir)
        mx.eval(adapter_model.parameters())
        return adapter_model

    async def _load_adapter_model(
        self, normalized: str, *, keep_alive: int | str | None, pin: bool
    ) -> LoadedModel:
        """Load a ``base:adapter`` entry, sharing the base's weights (issue #362).

        The base is loaded (and pinned) through the normal ``ensure_loaded``
        flow; the adapter is a structural copy of the base model with LoRA
        layers applied. The base is pinned against eviction for as long as any
        adapter is loaded via ``_adapter_child_refs``.
        """
        cfg: AdapterConfig | None = self.registry.resolve_adapter(normalized)
        if cfg is None:  # pragma: no cover - guarded by caller's is_adapter
            raise ModelNotFoundError(f"Adapter '{normalized}' not found in config")

        # Fast path: already loaded — refresh expiry and return.
        async with self._lock:
            if normalized in self._loaded:
                lm = self._loaded[normalized]
                ka = self._resolve_keep_alive(
                    keep_alive if keep_alive is not None else cfg.keep_alive
                )
                lm.expires_at = time.time() + ka if ka is not None else None
                if pin:
                    lm.acquire_ref()
                return lm

        # Load + pin the base through the normal path (recurses, but the base is
        # not an adapter so it won't re-enter here). The pin keeps the base
        # resident across our awaits (download + off-thread build); once the
        # adapter is registered, ``_adapter_child_refs`` takes over the pinning.
        base_lm = await self.ensure_loaded(cfg.base, keep_alive=keep_alive, pin=True)
        evictees: list[LoadedModel] = []
        try:
            self._reject_adapter_base(base_lm)

            adapter_dir = await asyncio.to_thread(
                self.store.ensure_adapter_downloaded, cfg.hf_path
            )
            adapter_model = await asyncio.to_thread(
                self._build_adapter_model, base_lm.model, str(adapter_dir)
            )
            # Marginal footprint = the LoRA deltas; the base weights are shared
            # (and already counted in the base's size_bytes). Reporting this in
            # /api/ps and memory accounting beats reporting 0.
            from mlx.utils import tree_flatten

            adapter_bytes = sum(
                v.nbytes
                for k, v in tree_flatten(adapter_model.parameters())
                if "lora" in k.lower()
            )

            ka = self._resolve_keep_alive(
                keep_alive if keep_alive is not None else cfg.keep_alive
            )
            expires = time.time() + ka if ka is not None else None

            async with self._lock:
                # Another coroutine may have loaded the same adapter during our
                # awaits — discard our build and return theirs.
                if normalized in self._loaded:
                    lm = self._loaded[normalized]
                    lm.expires_at = expires
                    if pin:
                        lm.acquire_ref()
                    return lm

                evictees = self._pop_lru_evictees()
                lm = LoadedModel(
                    name=normalized,
                    hf_path=cfg.hf_path,
                    model=adapter_model,
                    tokenizer=base_lm.tokenizer,
                    template_caps=base_lm.template_caps,
                    expires_at=expires,
                    size_bytes=adapter_bytes,  # LoRA deltas; base weights shared
                    weight_quant=base_lm.weight_quant,
                    default_options=dict(base_lm.default_options),
                    inference_queue_timeout=base_lm.inference_queue_timeout,
                    inference_timeout=base_lm.inference_timeout,
                    sync_mode=base_lm.sync_mode,
                    enable_thinking=base_lm.enable_thinking,
                    reasoning_effort=base_lm.reasoning_effort,
                    default_system=base_lm.default_system,
                    prompt_cache=base_lm.prompt_cache,
                    context_length=base_lm.context_length,
                    # The prompt cache is built from the model's layers, which
                    # a LoRA adapter doesn't change, so the base's sink+window
                    # eviction (#505) applies unchanged — and with it the #715
                    # over-window exemption.
                    kv_eviction=base_lm.kv_eviction,
                    # Continuous batching is not validated for the structurally
                    # modified (LoRALinear) adapter model, so adapters serve via
                    # the per-request path. Out of scope for issue #362.
                    batching=False,
                    adapter_base=base_lm.name,
                )
                # The adapter shares the base's architecture and a freshly
                # built prompt cache, so its cache capabilities are identical —
                # copy them instead of re-running the (Metal-touching) probe.
                lm.supports_cache_trim = base_lm.supports_cache_trim
                lm.supports_cache_persistence = base_lm.supports_cache_persistence
                lm.uses_checkpoint_persistence = base_lm.uses_checkpoint_persistence

                self._loaded[normalized] = lm
                # Pin the base against eviction while this adapter is loaded.
                base_in_loaded = self._loaded.get(base_lm.name)
                if base_in_loaded is not None:
                    base_in_loaded._adapter_child_refs += 1
                if pin:
                    lm.acquire_ref()
        except BaseException:
            # A failure after the evictees were popped (LoadedModel build, the
            # lock block exiting abnormally, cancellation) must still close them
            # — they're gone from _loaded and would otherwise leak their
            # prefetcher/weight-store pools + disk cache. ``ensure_loaded``'s
            # own exception handling does this; the adapter path must too (#626).
            if evictees:
                await self._close_evictees(evictees)
            raise
        finally:
            # Release the temporary base pin; the child-ref now keeps it alive.
            base_lm.release_ref()

        await self._close_evictees(evictees)
        return lm

    async def _close_evictees(self, evictees: list[LoadedModel]) -> None:
        """Close popped evictees off the event loop. MUST NOT hold ``self._lock``.

        Mirrors :meth:`_expire_stale`'s close loop: each close runs on a
        worker thread via ``asyncio.to_thread`` so the event loop keeps
        servicing other coroutines (including other ``ensure_loaded``
        callers) while the prefetcher / weight store pools drain.

        Pops from the list as we go so no live reference (including the
        loop variable) survives into the caller's ``gc.collect()`` —
        otherwise the Metal buffers attached to the LoadedModel can't be
        reclaimed. Same reason :meth:`_expire_stale` uses ``del lm`` in
        its pop loop.

        On any abnormal exit (``CancelledError`` from client disconnect,
        unexpected close failure, ``KeyboardInterrupt`` etc.) drain the
        rest of the list synchronously. The popped models are already
        gone from ``_loaded`` — nothing else will close their
        prefetcher / weight store pools (48 threads + per-layer fds
        each) if we drop them on the floor here. Sync close is fine on
        the abnormal path: we'd rather briefly stall the loop than
        permanently leak. The recursive ``_close_loaded_model`` close
        still absorbs ``ExceptionGroup`` per-model.

        Normal-path ``ExceptionGroup`` absorption matches
        ``_close_loaded_model``'s documented contract (always raises
        ExceptionGroup on any error) — same shape as the catch in
        :meth:`unload`. An unexpected non-ExceptionGroup exception goes
        through the abnormal-path drain and re-raises.
        """
        try:
            while evictees:
                evicted = evictees.pop()
                try:
                    await asyncio.to_thread(self._close_loaded_model, evicted)
                except ExceptionGroup:
                    pass  # already logged per-resource inside _close_loaded_model
                except BaseException:
                    # Abnormal exit. Put the just-popped evictee back so the
                    # finally drain catches it. ``_close_loaded_model`` is
                    # idempotent (nulls weight_store / speculative_decoder
                    # sentinels and ThreadPoolExecutor.shutdown(wait=True)
                    # accepts repeated calls), so a re-close from drain
                    # racing with the background thread is safe — just
                    # noisy in logs if both run to completion.
                    evictees.append(evicted)
                    raise
                # Null model and tokenizer HERE on the event loop (NOT in
                # the worker thread) to avoid a race: between
                # ensure_loaded() returning and the caller accessing
                # lm.model, the worker thread could set it to None and
                # crash the caller.  See the _expire_stale contract: "the
                # caller still holds a Python reference, so the model/
                # tokenizer stay alive."  No await between null and del
                # — back on the event loop after the thread join — so
                # no other coroutine can observe the nulled field.
                evicted.model = None
                evicted.tokenizer = None
                del evicted
        finally:
            # On normal exit ``evictees`` is empty and this is a no-op. On
            # any abnormal exit (CancelledError from client disconnect,
            # unexpected close failure, KeyboardInterrupt) drain the rest
            # synchronously so the 48-thread + per-layer-fd resources
            # don't leak — the popped models are already gone from
            # ``_loaded`` and nothing else will close them.
            while evictees:
                lm = evictees.pop()
                try:
                    self._close_loaded_model(lm)
                except ExceptionGroup:
                    pass  # already logged per-resource inside _close_loaded_model
                lm.model = None
                lm.tokenizer = None
                del lm

    async def ensure_loaded(
        self, name: str, keep_alive: int | str | None = None, *, pin: bool = False
    ) -> LoadedModel:
        """Ensure a model is loaded and return it.

        When *pin* is True the returned model has ``active_refs`` incremented
        by one **under the lock**, before it is handed back. This closes the
        handoff window between ``ensure_loaded`` returning and the caller's
        ``_inference_ref`` taking its reference: during that window (which spans
        awaits — inference-lock acquisition, async prompt-cache setup) a
        concurrent load's eviction could otherwise close a model this caller is
        about to use. The caller MUST release the pin exactly once (the
        inference paths adopt it via ``_inference_ref(..., adopt=True)``).
        """
        # Same loop-affinity contract as unload/_expire_stale (#463):
        # ensure_loaded inserts into _loaded and drives LRU eviction, and
        # self._lock is an asyncio.Lock, which only serializes coroutines
        # on the loop — it offers no protection against an off-loop caller.
        assert_loop_thread("ModelManager.ensure_loaded")
        normalized = self.registry.normalize_name(name)
        if normalized != name:
            logger.info("Normalized model name '%s' -> '%s'", name, normalized)

        # LoRA adapters (issue #362) load via a separate path that shares the
        # base model's weights. Handled here so the base loads through the
        # normal flow below (this method recurses for the base).
        if self.registry.is_adapter(name):
            return await self._load_adapter_model(
                normalized, keep_alive=keep_alive, pin=pin
            )

        while True:
            # If a previous load timed out and the background thread is still
            # running, wait for its deferred cleanup to finish BEFORE acquiring
            # the lock — the cleanup may take minutes (waiting for a background
            # download thread), and holding the lock would block all model ops.
            cleanup = self._pending_cleanups.get(normalized)
            if cleanup is not None:
                logger.info(
                    "Waiting for deferred cleanup of '%s' before retry",
                    normalized,
                )
                try:
                    await cleanup
                except BaseException:
                    logger.warning(
                        "Deferred cleanup for '%s' failed; proceeding with retry",
                        normalized,
                        exc_info=True,
                    )

            evictees: list[LoadedModel] = []
            async with self._lock:
                # A cleanup may have been scheduled while we were waiting
                # for the lock (another caller timed out).  Release the lock
                # and loop back to await it outside.
                if normalized in self._pending_cleanups:
                    continue

                if normalized in self._loaded:
                    lm = self._loaded[normalized]
                    # Refresh expiry
                    ka = self._resolve_keep_alive(keep_alive)
                    if ka is not None:
                        lm.expires_at = time.time() + ka
                    else:
                        lm.expires_at = None
                    if pin:
                        lm.acquire_ref()
                    return lm

                # Resolve before eviction — reject unknown models without
                # disturbing already-loaded models or their KV caches.
                model_config = self.registry.resolve(name)
                if model_config is None:
                    suggestions = self.registry.search(name, max_results=3)
                    msg = f"Model '{name}' not found."
                    if suggestions:
                        names = ", ".join(s[0] for s in suggestions)
                        msg += f" Did you mean: {names}?"
                    msg += (
                        f"\nAdd it to {settings.models_config} or use a HuggingFace path "
                        f"like 'mlx-community/Qwen2.5-3B-Instruct-4bit'"
                    )
                    raise ModelNotFoundError(msg)

                hf_path = model_config.hf_path

                # Auto-register direct HF paths so future requests find them.
                # Skip if name contains ":" (already resolved, not a plain HF path).
                if "/" in name and ":" not in name:
                    self.registry.add_mapping(name, hf_path, model_config=model_config)

                # Strip Ollama-style tag from HF path.
                hf_path = _strip_ollama_tag(hf_path)

                # Resolve per-model experimental overrides
                model_exp = resolve_experimental(
                    global_experimental, model_config.experimental
                )
                # Resolve per-model speculative settings (now top-level, not
                # under ``experimental``). Falls back to global Settings.
                spec_config = model_config.resolved_speculative()
                # Resolve per-model Flash primary-knob settings (also
                # promoted to top-level). Advanced/tuning Flash fields
                # still live under ``experimental`` and ride along on
                # ``model_exp``.
                flash_config = model_config.resolved_flash()
                kv_cache_quant = model_config.resolved_kv_cache_quant()
                kv_eviction = model_config.resolved_kv_eviction()
                weight_quant_str = model_config.resolved_weight_quant()
                moe_gate_up_fusion = model_config.resolved_moe_gate_up_fusion()
                text_only = model_config.text_only is True
                # Whisper models (issue #366) have no LLM KV cache — never
                # apply KV-cache quantization / spectral calibration to them.
                # ``_detect_model_kind`` can fall through to a blocking
                # ``hf_hub_download(config.json)`` on first load of a
                # not-yet-cached model; run it off the event loop so the whole
                # server doesn't freeze for the round trip (#614). It is
                # recomputed on the worker thread in ``_load_model`` anyway.
                #
                # Image models (#723) are declared, never sniffed: the kind
                # comes from THIS entry's ``type: "image"`` marker (resolved by
                # name, so two entries sharing an hf_path keep their own
                # ``image_quantize``) and is threaded to the loader, never
                # re-derived from hf_path. ``is True``: a MagicMock registry's
                # model_config must not route every model to the image loader.
                image_config = model_config if model_config.is_image is True else None
                if image_config is not None:
                    _model_kind = "image"
                else:
                    _model_kind = await asyncio.to_thread(
                        self._detect_model_kind, hf_path
                    )
                if _model_kind in ("whisper", "tts", "reranker", "image"):
                    kv_cache_quant = None
                    kv_eviction = None
                # KV quant and eviction are mutually exclusive (quant bounds
                # bytes-per-token, eviction bounds token count); quant wins.
                if kv_cache_quant is not None:
                    kv_eviction = None
                flash_moe_config = model_config.resolved_flash_moe()

                # Pop LRU evictees under the lock; close them outside the lock
                # below so other ``ensure_loaded`` callers — especially ones
                # asking for an already-loaded model — aren't stalled for the
                # 48-thread executor.shutdown join. Issue #315.
                evictees = self._pop_lru_evictees()

            # Close popped evictees off the event loop with the lock released.
            if evictees:
                await self._close_evictees(evictees)

            # Pre-load Metal allocator flush. Runs even with no evictees so
            # the ``mem_before`` measurement in the second lock section sees
            # a clean baseline. Skip when a deferred cleanup is pending — a
            # background thread for a different model may still be allocating
            # Metal memory, and ``mx.clear_cache()`` is not safe to call
            # concurrently with active allocations.
            #
            # The ``_pending_cleanups`` read is lock-free. Safe because asyncio
            # is cooperative: there is no ``await`` between the dict check and
            # the ``mx.clear_cache()`` call, so no other coroutine (including
            # the one that would schedule a deferred cleanup via
            # ``_schedule_deferred_cleanup``) can interleave between the two.
            if not self._pending_cleanups:
                try:
                    await self._flush_metal()
                except Exception:
                    logger.exception(
                        "Metal flush failed before load; released "
                        "memory will be drained on the next flush."
                    )

            # Pre-load memory hygiene: if Metal memory is still under
            # pressure after eviction + close + gc, evict prompt caches
            # from all remaining loaded models and do another cleanup pass.
            # Runs OUTSIDE the lock and offloads disk I/O to worker threads
            # so concurrent ensure_loaded callers — including ones asking
            # for already-loaded models — are not stalled (issue #315).
            # Without this hygiene pass, loading a model on top of residual
            # GPU allocations from a prior model pushes Metal into swap,
            # causing the sub-token-per-second thrashing documented in
            # issue #223.
            # Trigger the pressure / eviction pass against the same effective
            # budget the admission check uses (limit - headroom), not the raw
            # limit. Otherwise, with headroom configured, an idle model can
            # sit below the raw limit but above the effective budget — the
            # hygiene pass would skip eviction and the load would then be
            # rejected even though evicting that idle model first would fit.
            budget = settings.effective_load_budget_fraction
            if memory_utils.is_memory_pressure_high(budget):
                logger.warning(
                    "Metal memory under pressure before loading %s; "
                    "flushing prompt caches to free GPU memory",
                    normalized,
                )
                # Snapshot to a list before the await loop — iterating
                # a live dict view across await yields would risk
                # RuntimeError if another coroutine modifies _loaded
                # during the I/O (issue #315 lock-split contract).
                #
                # Narrow race: _expire_stale (background loop, every 30s)
                # may concurrently pop and close a model that is in our
                # snapshot.  In CPython the GIL prevents a segfault, and
                # the concurrent close makes our async_evict_all_to_disk()
                # a harmless no-op (the store is already cleared).  Worst
                # case a few cache entries are not flushed to disk, but
                # GPU memory is freed either way.
                for other_lm in list(self._loaded.values()):
                    # Capture the store reference before the await to
                    # prevent TOCTOU: _expire_stale (background task,
                    # every 30s) may concurrently close this model,
                    # setting ``other_lm.prompt_cache_store = None``
                    # during the yield.  If that happens, re-evaluating
                    # the field would raise AttributeError.
                    store = other_lm.prompt_cache_store
                    if store is not None:
                        try:
                            await store.async_evict_all_to_disk()
                        except Exception:
                            # _close_loaded_model (running in a worker
                            # thread) may have concurrently called
                            # store.clear() — the store is empty, the
                            # GPU buffers are already freed.
                            logger.debug(
                                "Concurrent close cleared prompt cache "
                                "for %s during hygiene flush; skipping",
                                other_lm.name,
                            )
                    # VLM image-prefix KV lives in vlm_prompt_cache_store as
                    # live mlx arrays (in-memory only, no disk spill), so the
                    # text-store eviction above doesn't free it. Clear it here
                    # too so the _flush_metal() below can reclaim those buffers
                    # — same #223 pre-load hygiene intent.
                    vlm_store = getattr(other_lm, "vlm_prompt_cache_store", None)
                    if vlm_store is not None:
                        vlm_store.clear()
                # Skip gc/clear when a deferred cleanup is pending:
                # mx.clear_cache() is not safe to call concurrently with
                # active Metal allocations from a background thread (see
                # the matching guard at the _ensure_loaded pre-load path).
                if not self._pending_cleanups:
                    await self._flush_metal()

                # Flushing prompt caches frees KV buffers but leaves the
                # resident models' *weights* in Metal.  When several models
                # are kept resident (max_loaded_models > 1), those weights are
                # what push Metal into swap once a new large model loads on
                # top — the sub-token/sec thrash in issue #223.  Count-based
                # eviction (_pop_lru_evictees) won't touch them because the
                # count is still under the limit.  So if pressure persists,
                # evict idle (active_refs == 0) models LRU-first until it
                # clears or nothing idle remains — the "exclusive load" the
                # issue asks for.  Models in active use are left alone (they
                # cannot be freed); the load then proceeds with a warning.
                pressure = memory_utils.is_memory_pressure_high(budget)
                while pressure:
                    async with self._lock:
                        # Never evict ``normalized`` itself: a concurrent
                        # caller may have loaded it during the lock-release
                        # window (active_refs still 0), and closing it would
                        # corrupt that caller and force a duplicate load here.
                        idle = self._pop_one_idle_lru(exclude=normalized)
                    if idle is None:
                        break
                    logger.warning(
                        "Metal pressure persists; evicting idle model %s to "
                        "make room for %s",
                        idle.name,
                        normalized,
                    )
                    await self._close_evictees([idle])
                    if not self._pending_cleanups:
                        await self._flush_metal()
                    pressure = memory_utils.is_memory_pressure_high(budget)

                if pressure:
                    logger.warning(
                        "Metal pressure persists after hygiene flush; "
                        "proceeding to load %s anyway — generation may "
                        "be slow if Metal swaps",
                        normalized,
                    )

            async with self._lock:
                # State may have changed while the lock was released for the
                # close. Re-validate before proceeding with the load.
                if normalized in self._pending_cleanups:
                    continue

                if normalized in self._loaded:
                    # Another caller loaded the same model during our close.
                    lm = self._loaded[normalized]
                    ka = self._resolve_keep_alive(keep_alive)
                    lm.expires_at = (time.time() + ka) if ka is not None else None
                    if pin:
                        lm.acquire_ref()
                    return lm

                if len(self._loaded) >= settings.max_loaded_models:
                    # Another caller filled the slot we just emptied. Loop
                    # back to the top and re-evict before retrying.
                    continue

                logger.info("Loading model %s from %s", normalized, hf_path)
                mem_before = memory_utils.get_metal_memory()

                # Initialize before try so the except handler can always
                # clean up, whether _load_model or the post-load check fails.
                model = tokenizer = _spec_decoder = None
                load_task = lm = None
                try:
                    coro = asyncio.to_thread(
                        self._load_model_and_shard,
                        hf_path,
                        model_exp,
                        spec_config,
                        flash_config,
                        flash_moe_config,
                        weight_quant_str,
                        image_config,
                        # Registry dicts are loop-affine (#463): resolve the
                        # manifest name here, not on the load worker (#760).
                        self._manifest_name_for(hf_path),
                        moe_gate_up_fusion=moe_gate_up_fusion,
                        text_only=text_only,
                    )
                    timeout = settings.model_load_timeout
                    is_distributed = False
                    # Always run the load as a shielded task, even with no
                    # timeout (the default): a cancelled ``await coro`` would
                    # orphan the worker thread with no deferred-cleanup entry,
                    # so a retry would start a second concurrent load and the
                    # orphan's result would never be closed (#759).
                    # ``wait_for(timeout=None)`` just awaits.
                    load_task = asyncio.create_task(coro)
                    try:
                        (
                            model,
                            tokenizer,
                            is_vlm,
                            caps,
                            is_distributed,
                            _spec_decoder,
                        ) = await asyncio.wait_for(
                            asyncio.shield(load_task), timeout=timeout
                        )
                    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
                        # The background thread continues running — Python
                        # cannot interrupt native threads.  Schedule GPU
                        # cleanup for when it finishes to prevent Metal
                        # memory leaks from orphaned model weights.
                        # This handles both explicit timeouts AND external
                        # cancellations (e.g. client disconnect), since
                        # asyncio.shield protects load_task from being
                        # cancelled but CancelledError still propagates
                        # to the caller.
                        self._schedule_deferred_cleanup(load_task, normalized)
                        if isinstance(exc, asyncio.TimeoutError):
                            raise ModelLoadTimeoutError(
                                f"Loading model '{normalized}' timed out after {timeout}s. "
                                f"Increase APPLERUM_MODEL_LOAD_TIMEOUT or unset it to disable."
                            )
                        raise

                    # Check if the model fits safely in memory.  On Apple Silicon
                    # the GPU shares system RAM — if total Metal memory exceeds the
                    # configured fraction of system RAM, generation will almost
                    # certainly OOM and crash the process (Metal abort, not catchable
                    # in Python).  Reject early with a clear error instead.
                    #
                    # Note: this is a post-hoc check — the model is already loaded.
                    # If loading itself triggers an OOM the process will still crash.
                    # In practice, loading succeeds; it is the KV cache allocation
                    # during generation that causes the abort.
                    mem_after = memory_utils.get_metal_memory()
                    total = memory_utils.get_system_memory_bytes()
                    # Reserve headroom below the limit for the KV cache and
                    # activations that allocate on top of the weights during
                    # decode — a model whose weights land just under the limit
                    # can still swap mid-generation (issue #223).  Default
                    # headroom 0.0 reproduces the legacy weights-only check.
                    # Same budget the pre-load eviction trigger uses (above).
                    effective_fraction = settings.effective_load_budget_fraction
                    if total > 0 and mem_after > int(total * effective_fraction):
                        limit = int(total * effective_fraction)
                        model_mb = max(0, (mem_after - mem_before)) // (1024 * 1024)
                        total_mb = total // (1024 * 1024)
                        limit_mb = limit // (1024 * 1024)
                        logger.error(
                            "Model %s uses %d MB, pushing Metal memory to %d MB "
                            "which exceeds the limit of %d MB "
                            "(%.0f%% of %d MB system RAM). Refusing to load.",
                            normalized,
                            model_mb,
                            mem_after // (1024 * 1024),
                            limit_mb,
                            effective_fraction * 100,
                            total_mb,
                        )
                        headroom_note = (
                            f" (includes a {settings.inference_headroom_fraction:.0%} "
                            f"inference headroom reserve; lower "
                            f"APPLERUM_INFERENCE_HEADROOM_FRACTION to reclaim it)"
                            if settings.inference_headroom_fraction > 0
                            else ""
                        )
                        raise MemoryError(
                            f"Model '{normalized}' requires ~{model_mb} MB but the memory limit "
                            f"is {limit_mb} MB ({effective_fraction:.0%} of "
                            f"{total_mb} MB system RAM){headroom_note}. Use a smaller/more "
                            f"quantized model, or increase APPLERUM_MEMORY_LIMIT_FRACTION "
                            f"(current: {settings.memory_limit_fraction})."
                        )

                    # Memory check passed — register the model.
                    # Use per-model keep_alive as fallback when request
                    # doesn't specify one.
                    effective_keep_alive = keep_alive
                    if (
                        effective_keep_alive is None
                        and model_config.keep_alive is not None
                    ):
                        effective_keep_alive = model_config.keep_alive
                    ka = self._resolve_keep_alive(effective_keep_alive)
                    expires = time.time() + ka if ka is not None else None

                    logger.info(
                        "Model %s caps: tools=%s, thinking=%s, thinking_tags=%s",
                        normalized,
                        caps.supports_tools,
                        caps.supports_enable_thinking,
                        caps.has_thinking_tags,
                    )

                    # Detect if flash mode was used
                    is_flash = False
                    is_flash_moe = False
                    try:
                        from applerum.engine.flash.flash_model import (
                            FlashModelWrapper,
                        )

                        is_flash = isinstance(model, FlashModelWrapper)
                    except ImportError:
                        pass
                    try:
                        from applerum.engine.flash.flash_moe_model import (
                            FlashMoeModelWrapper,
                        )

                        is_flash_moe = isinstance(model, FlashMoeModelWrapper)
                    except ImportError:
                        pass
                    # Both Flash wrappers store the underlying weight store as
                    # ``_weight_store`` so eviction / keep-alive expiry can
                    # close it. Non-Flash models leave this at None.
                    _weight_store = getattr(model, "_weight_store", None)

                    # Read on-disk size from the manifest (backfilled by
                    # _load_model), falling back to _dir_size for
                    # pre-existing manifests that may lack the field.
                    _model_size = 0
                    if self.store is not None:
                        _local_dir = self.store.model_dir(hf_path)
                        if _local_dir.exists():
                            _manifest = await asyncio.to_thread(
                                self.store.read_manifest, _local_dir
                            )
                            if _manifest is not None:
                                _model_size = _manifest.size
                            if _model_size == 0:
                                _model_size = await asyncio.to_thread(
                                    _dir_size, _local_dir
                                )

                    # _find_spectral_dir / _find_shard_dir may trigger
                    # multi-minute calibration.  Run them in a thread so they
                    # do not block the event loop.
                    _spectral_dir = await asyncio.to_thread(
                        self._find_spectral_dir, hf_path, kv_cache_quant
                    )
                    _shard_dir = await asyncio.to_thread(
                        self._find_shard_dir, hf_path, kv_cache_quant
                    )
                    # KB-sized config read, but still off the loop like the
                    # neighbouring probes.
                    _context_length = (
                        await asyncio.to_thread(
                            self._read_context_length, hf_path, tokenizer, is_vlm
                        )
                        if _model_kind not in ("whisper", "tts", "reranker", "image")
                        else None
                    )
                    lm = LoadedModel(
                        name=normalized,
                        hf_path=hf_path,
                        model=model,
                        tokenizer=tokenizer,
                        is_vlm=is_vlm,
                        is_distributed=is_distributed,
                        is_flash=is_flash,
                        is_flash_moe=is_flash_moe,
                        is_whisper=(_model_kind == "whisper"),
                        is_tts=(_model_kind == "tts"),
                        is_reranker=(_model_kind == "reranker"),
                        is_image=(_model_kind == "image"),
                        speculative_decoder=_spec_decoder,
                        weight_store=_weight_store,
                        template_caps=caps,
                        expires_at=expires,
                        size_bytes=_model_size,
                        kv_cache_quant=kv_cache_quant,
                        kv_eviction=kv_eviction,
                        weight_quant=weight_quant_str,
                        spectral_calibration_dir=_spectral_dir,
                        shard_calibration_dir=_shard_dir,
                        default_options=dict(model_config.options),
                        inference_queue_timeout=model_config.inference_queue_timeout,
                        inference_timeout=model_config.inference_timeout,
                        sync_mode=model_config.sync_mode,
                        enable_thinking=model_config.enable_thinking,
                        reasoning_effort=model_config.reasoning_effort,
                        default_system=model_config.system,
                        prompt_cache=model_config.prompt_cache,
                        context_length=_context_length,
                        batching=model_config.batching,
                        batch_completion_size=model_config.batch_completion_size,
                        batch_prefill_size=model_config.batch_prefill_size,
                        batch_prefill_step=model_config.batch_prefill_step,
                        batch_fairness_quantum=model_config.batch_fairness_quantum,
                    )
                    # Register before probe so concurrent callers see the
                    # model while the probe's async Metal flush releases the
                    # lock.  _probe_cache_capabilities sets all cache flags
                    # synchronously before its first await (the finally-block
                    # Metal flush), so no coroutine can observe an incomplete
                    # probe state between registration and the yield point.
                    self._loaded[normalized] = lm
                    # Acquire the pin BEFORE the probe's await. unload() does
                    # not take self._lock; it only checks active_refs > 0.
                    # If we left active_refs at 0 across the probe's Metal
                    # flush yield, a concurrent unload could pop and close
                    # the model before this call returns. Release the pin
                    # if the probe fails so the outer except's cleanup can
                    # pop the model normally.
                    if pin:
                        lm.acquire_ref()
                    try:
                        await self._probe_cache_capabilities(lm)
                    except BaseException:
                        if pin:
                            lm.release_ref()
                        raise
                    return lm
                except BaseException:
                    # Drop references and flush Metal allocator so the memory
                    # is actually reclaimed before we raise.  Also clean up
                    # lm if it was already constructed (exception between
                    # LoadedModel() and return).  ``lm`` may be registered
                    # in ``_loaded`` at this point (it is inserted before
                    # the async probe).  If a concurrent caller retrieved
                    # ``lm`` during the probe's async yield and started
                    # inference (``active_refs > 0``), leave it in
                    # ``_loaded`` — eviction/expiry will clean it up when
                    # refs drop to zero.  Otherwise ``pop(normalized, None)``
                    # handles both the was-only and already-registered cases.
                    # Close what the abandoned load owns (#759): a
                    # speculative decoder holds ``_GDN_PATCH_LOCK`` until
                    # ``close()`` and Flash weight stores hold fds + an I/O
                    # pool, so dropping references alone would leak them and
                    # hang the next hybrid speculative load.  Shielded so a
                    # second cancel can't abort the close mid-way (it still
                    # propagates; the close thread finishes on its own).
                    close_fn = close_args = None
                    if lm is not None:
                        if lm.active_refs == 0:
                            self._loaded.pop(normalized, None)
                            close_fn, close_args = self._close_loaded_model, (lm,)
                            del lm
                        else:
                            logger.warning(
                                "Load of '%s' cancelled after registration "
                                "with %d active request(s); model left in "
                                "_loaded for expiry/eviction to clean up.",
                                normalized,
                                lm.active_refs,
                            )
                    elif model is not None:
                        close_fn = self._close_load_result
                        close_args = (normalized, model, _spec_decoder)
                    if close_fn is not None:
                        try:
                            await asyncio.shield(
                                asyncio.to_thread(close_fn, *close_args)
                            )
                        except ExceptionGroup:
                            pass  # already logged per-resource
                        close_fn = close_args = None
                    # When _load_model fails, model/tokenizer are still None —
                    # only bother deleting if they hold actual GPU resources.
                    if model is not None:
                        del model, tokenizer
                    _spec_decoder = None
                    # Release load_task's stored result tuple so the model
                    # weights can actually be freed by gc.collect below.
                    if load_task is not None:
                        del load_task
                    # Skip immediate cache flush when a deferred cleanup is
                    # pending — the background thread is still running and
                    # mx.clear_cache() (global Metal allocator) is not safe
                    # to call concurrently with active Metal allocations.
                    # The deferred cleanup handles it after the thread
                    # finishes.  Guarded on the *global* dict (not
                    # per-model) because a background thread for *any*
                    # model allocating Metal memory makes a concurrent
                    # clear unsafe (matching _expire_stale and unload).
                    if not self._pending_cleanups:
                        await self._flush_metal()
                    raise

    def _schedule_deferred_cleanup(
        self, load_task: asyncio.Task, model_name: str
    ) -> None:
        """Schedule GPU cleanup for when a timed-out load thread finishes.

        asyncio.to_thread() threads cannot be interrupted, so after a timeout
        the thread continues running and may allocate GPU memory.  This method
        schedules a task that waits for the thread to complete, then flushes
        the Metal allocator to reclaim the memory.  The task is tracked in
        _pending_cleanups so that a retry for the same model waits for
        cleanup to finish before starting a new load.
        """

        async def _cleanup() -> None:
            cancelled = False
            try:
                # Shielded: cancelling this cleanup (stop() does) must not
                # cancel the load task too — that would discard its result
                # while the thread keeps running, leaving nothing to close.
                result = await asyncio.shield(load_task)
                # The load finished after its caller gave up: nothing will
                # register it, so close what it owns (#759 — a speculative
                # decoder would otherwise hold ``_GDN_PATCH_LOCK`` forever).
                model, *_rest, spec_decoder = result
                del result, _rest
                close_fut = asyncio.ensure_future(
                    asyncio.to_thread(
                        self._close_load_result, model_name, model, spec_decoder
                    )
                )
                del model, spec_decoder
                # Hand tracking from the load task to the close with no await
                # in between: stop() must wait for this close (even if it
                # cancels us mid-close) and must not close the result again.
                self._pending_result_closes[model_name] = close_fut

                def _untrack(fut: asyncio.Future) -> None:
                    if not fut.cancelled():
                        fut.exception()  # retrieved; already logged
                    if self._pending_result_closes.get(model_name) is fut:
                        self._pending_result_closes.pop(model_name, None)

                close_fut.add_done_callback(_untrack)
                self._pending_load_tasks.pop(model_name, None)
                try:
                    await asyncio.shield(close_fut)
                except ExceptionGroup:
                    pass  # already logged per-resource
            except asyncio.CancelledError:
                # The background thread keeps running (Python can't
                # interrupt native threads).  Don't call load_task.cancel()
                # — it can't stop the thread, and the task's result/exception
                # will be drained by stop() via _pending_load_tasks.
                cancelled = True
                raise
            except BaseException:
                pass
            finally:
                # Flush Metal allocator before removing the entry.
                # gc/clear must complete before pop — otherwise a
                # concurrent retry could start its own pre-load gc/clear
                # while ours is still running, which is unsafe for the
                # Metal allocator.  If gc/clear itself fails, still pop
                # so the model slot isn't permanently bricked.
                #
                # Skip gc/clear when cancelled — the background thread is
                # still active and mx.clear_cache() is not safe to call
                # concurrently with Metal allocations.
                try:
                    if not cancelled:
                        await self._flush_metal()
                finally:
                    self._pending_cleanups.pop(model_name, None)
                    # Only pop load_task when not cancelled — stop()
                    # needs the reference to drain orphaned threads.
                    if not cancelled:
                        self._pending_load_tasks.pop(model_name, None)
            logger.info(
                "Deferred GPU cleanup after timeout of '%s' completed", model_name
            )

        self._pending_cleanups[model_name] = asyncio.create_task(_cleanup())
        self._pending_load_tasks[model_name] = load_task

    def get_loaded(self) -> list[LoadedModel]:
        return list(self._loaded.values())

    def invalidate_prompt_cache(self, model_name: str, cache_id: str) -> None:
        """Remove a prompt cache entry for the given model and cache_id."""
        normalized = self.registry.normalize_name(model_name)
        lm = self._loaded.get(normalized)
        if lm is not None:
            lm.prompt_cache_store.remove(cache_id)

    async def unload(self, name: str) -> bool:
        """Unload a model. Returns True if unloaded, False if not loaded.

        Raises ActiveRequestsError if model has in-flight requests.

        Async because ``_close_loaded_model`` calls
        ``executor.shutdown(wait=True)`` on the prefetcher (16 threads)
        and weight store (32 threads); doing that join on the event loop
        thread stalls every concurrent coroutine for the duration of the
        join. ``asyncio.to_thread`` offloads it so other endpoints keep
        responding while a Flash model unloads. Same fix shape as the
        eviction / expiry paths. Issue #315.

        Close failures from ``_close_loaded_model`` are absorbed: the
        model is already gone from ``_loaded`` (won't accept new
        requests), so the user-visible unload semantics are satisfied
        even if some background threads leaked. The per-resource log
        lines inside ``_close_loaded_model`` record what failed.
        Surfacing the ExceptionGroup as a 500 instead would leave the
        client unable to distinguish "close failed, model is gone" from
        an unrelated 500 — and either way, the model is gone.
        """
        # The active_refs check-then-pop below is atomic only because every
        # acquire_ref()/unload() caller runs on the loop thread (#463).
        assert_loop_thread("ModelManager.unload")
        normalized = self.registry.normalize_name(name)
        lm = self._loaded.get(normalized)
        if lm is None:
            return False
        if lm.active_refs > 0:
            raise ActiveRequestsError(
                f"Model '{normalized}' has {lm.active_refs} active request(s)"
            )
        if lm._adapter_child_refs > 0:
            # A base whose weights are shared by loaded adapters cannot be torn
            # down without breaking them (issue #362). Unload the adapters first.
            raise ActiveRequestsError(
                f"Model '{normalized}' has {lm._adapter_child_refs} loaded "
                f"adapter(s); unload them first"
            )
        lm = self._loaded.pop(normalized)
        self._detach_adapter_locked(lm)
        try:
            await asyncio.to_thread(self._close_loaded_model, lm)
        except ExceptionGroup:
            pass  # already logged per-resource inside _close_loaded_model
        # Drop the local reference so the Metal buffers can be reclaimed
        # before the function returns. Matches the pattern in
        # ``_close_evictees`` and ``_expire_stale``; without it a caller
        # that polls ``get_metal_memory()`` immediately after unload may
        # see the model's allocations still resident in the pool.
        del lm
        # Return freed Metal memory to the OS.  Mirrors the flush
        # in ``_expire_stale`` and ``ensure_loaded``.  Guarded on the
        # global ``_pending_cleanups`` dict because ``mx.clear_cache()``
        # flushes the entire Metal allocator — if ANY background thread
        # is still allocating Metal memory (even for a different model),
        # the concurrent clear is unsafe.
        if not self._pending_cleanups:
            try:
                await self._flush_metal()
            except Exception:
                logger.exception(
                    "Metal flush failed for unload of '%s'; model already "
                    "unloaded, Metal memory will be reclaimed on next flush.",
                    normalized,
                )
        else:
            logger.debug(
                "Skipping Metal flush for unload of '%s': deferred cleanup "
                "still in flight (global Metal clear unsafe). The deferred "
                "cleanup task will flush when it completes.",
                normalized,
            )
        return True

    # Hybrid linear-attention VLM families that mlx-vlm serves natively, exempt
    # from the #284 reroute to mlx-lm. qwen4_exp (Qwen3.8-Flash-Next): mlx-lm
    # has no module for it, and only mlx-vlm carries its mmap PLE storage.
    # qwen4_moe (Qwen4-35B-A3B) is the same architecture and mlx-vlm Model
    # class. The pinned mlx-lm has no module for it either, and once it does
    # this entry still stands: mlx-vlm is what gives it images and the VLM
    # checkpoint path (#745), and mlx-lm-layout checkpoints are converted for
    # it at load (engine/qwen4_mlx_lm_layout.py).
    _MLX_VLM_NATIVE_HYBRIDS = frozenset({"qwen4_exp", "qwen4_moe"})

    # Config keys that indicate a vision-language model
    _VLM_CONFIG_KEYS = frozenset(
        {
            "vision_config",
            "visual",
            "vision_tower",
            "vision_model",
            "image_token_id",
            "vision_feature_layer",
            "mm_vision_tower",
            "visual_config",
            "vit_config",
        }
    )

    def _detect_model_kind(self, hf_path: str) -> str:
        """Return 'text', 'vlm', or 'unknown' by checking config.json against installed libraries."""
        # Register backported architectures so the find_spec probes below see them.
        from applerum.engine.backports import install_mlx_lm_backports

        install_mlx_lm_backports()
        # Never returns "image": image models (#723) are declared via
        # models.json and threaded through as ``image_config`` — their
        # diffusers layout has no top-level config.json, and mflux's name
        # resolver is a substring matcher that maps Qwen/Qwen3-* text models
        # to Qwen-Image, so sniffing is not an option.
        config = None
        # Check local store first
        if self.store is not None:
            local_config = self.store.model_dir(hf_path) / "config.json"
            if local_config.exists():
                try:
                    with open(local_config) as f:
                        config = json.load(f)
                except Exception:
                    pass
        # Fall back to HF hub
        if config is None:
            try:
                from huggingface_hub import hf_hub_download

                config_path = hf_hub_download(hf_path, "config.json")
                with open(config_path) as f:
                    config = json.load(f)
            except Exception:
                return "unknown"

        model_type = config.get("model_type", "").lower()

        # mlx-community ships some Gemma 4 checkpoints (e.g. gemma-4-12B-it-4bit)
        # under a non-standard 'gemma4_unified' model_type whose multimodal
        # weight layout (vision_embedder.*) loads in neither mlx-lm's
        # gemma4_text nor mlx-vlm 0.4.4's gemma4 module.  The language tower
        # (language_model.*) loads cleanly via mlx-lm's gemma4_text, so route
        # to the text path (_load_with_model_type_fallback dispatches to
        # _load_gemma4_unified_text).  Standard 'gemma4' checkpoints (e4b/31b)
        # don't carry this model_type and keep their normal VLM routing.
        # NOTE: in-memory inspection only — never rewrite config.json on disk.
        if model_type == "gemma4_unified":
            text_model_type = (
                config.get("text_config", {}).get("model_type", "").lower()
            )
            if text_model_type == "gemma4_unified_text":
                return "text"

        # Whisper STT (issue #366). Check before the empty-model_type return:
        # mlx-community whisper repos ship a non-HF config.json carrying
        # mlx_whisper.whisper.ModelDimensions fields, and load_model pops
        # "model_type", so model_type is often absent. The dims keys are the
        # robust discriminator; the model_type check covers HF-style configs.
        if model_type == "whisper" or (
            "n_mels" in config and "n_audio_state" in config
        ):
            return "whisper"

        # TTS (issue #367). Kokoro/StyleTTS configs carry no ``model_type``
        # but ship a distinctive ``istftnet`` + ``plbert`` signature. Check
        # before the empty-model_type return (Kokoro has no model_type) and
        # after Whisper (Kokoro also has ``n_mels`` but not ``n_audio_state``,
        # so the Whisper branch above already declined it).
        if "istftnet" in config and "plbert" in config:
            return "tts"

        if _is_cross_encoder_config(config):
            return "reranker"

        if not model_type:
            return "unknown"

        # Check for vision-related config keys — these indicate a VLM regardless
        # of whether the base model_type also exists in mlx-lm
        has_vision_keys = bool(self._VLM_CONFIG_KEYS & config.keys())
        if has_vision_keys:
            # Issue #284: hybrid SSM+attention VLMs (Qwen3.5, Qwen3_5_moe)
            # crash in mlx-vlm with "There is no Stream(gpu, N) in current
            # thread" on text-only inference.  These models ship with a
            # dedicated text-only module in mlx-lm — route through it.
            # Discriminator: text_config.layer_types contains
            # "linear_attention", which also signals the gated-delta
            # ArraysCache layout that triggers the persistence bug.
            #
            # Heuristic — known limitations:
            # - Over-fires: a future VLM that uses "linear_attention" but
            #   loads correctly through mlx-vlm would be silently rerouted
            #   to the text path, losing vision.
            # - Under-fires: a new hybrid SSM model that names its layers
            #   differently (e.g. "gated_delta", "mamba") wouldn't trigger
            #   this guard and would still crash through mlx-vlm.
            # Update this matcher (or replace with a model_type allowlist)
            # as new hybrid families appear.
            text_cfg = config.get("text_config")
            if (
                isinstance(text_cfg, dict)
                and model_type not in self._MLX_VLM_NATIVE_HYBRIDS
            ):
                layer_types = text_cfg.get("layer_types")
                if isinstance(layer_types, list) and "linear_attention" in layer_types:
                    # Resolve the mlx-lm module name in the try/except so the
                    # ImportError/AttributeError handler only catches errors
                    # from that resolution — not from find_spec or the
                    # raise-on-no-module path below — to keep error
                    # attribution unambiguous.
                    text_model_type = text_cfg.get("model_type", model_type)
                    try:
                        from mlx_lm.utils import MODEL_REMAPPING as LM_REMAP

                        mapped_lm = LM_REMAP.get(text_model_type, text_model_type)
                    except (ImportError, AttributeError) as exc:
                        # mlx-lm absent or restructured.  Catching
                        # AttributeError too because if MODEL_REMAPPING
                        # imports as something that isn't a dict, the
                        # ``LM_REMAP.get(...)`` call would raise
                        # AttributeError uncaught — defeating the
                        # discriminator the same way an ImportError
                        # would.  Either way: raise at load time rather
                        # than defer to a known-broken loader.
                        raise ValueError(
                            f"Model '{hf_path}' (model_type '{model_type}') "
                            f"uses hybrid linear-attention layers (issue "
                            f"#284) but mlx_lm.utils.MODEL_REMAPPING is "
                            f"unavailable or not a mapping. Loading "
                            f"through mlx-vlm would crash with a Metal "
                            f"stream error."
                        ) from exc

                    # Hybrid VLMs (Qwen3.5) carry the model architecture in
                    # text_config.model_type; the top-level model_type may be
                    # VLM-specific (e.g. "qwen3_5_vl") with no mlx-lm module,
                    # while text_config.model_type ("qwen3_5") does.  We
                    # already resolved using text_model_type above.
                    #
                    # Inverse case (Qwen3.6+): ``text_config.model_type`` is
                    # the ``_text``-suffixed name (``qwen3_5_moe_text``)
                    # with no mlx-lm module, but the top-level type
                    # (``qwen3_5_moe``) does have one. Fall back to the
                    # top-level type before raising — ``mlx_lm.load()``
                    # (which the engine actually invokes downstream)
                    # resolves via top-level model_type and handles these
                    # configs successfully.
                    mapped_top = LM_REMAP.get(model_type, model_type)
                    # Resolve module-availability once for both the
                    # fallback condition and the primary check below to
                    # avoid duplicate ``find_spec`` import-system walks.
                    mapped_lm_present = (
                        importlib.util.find_spec(f"mlx_lm.models.{mapped_lm}")
                        is not None
                    )
                    # Belt-and-suspenders: re-assert the
                    # ``linear_attention`` discriminant from the outer
                    # guard so the warning's "hybrid linear-attention"
                    # label is verifiable from this block alone. A
                    # future refactor that hoists this fallback out of
                    # the outer guard could otherwise silently route a
                    # full-attention VLM with a missing ``_text``-
                    # suffixed inner type to mlx-lm and lose vision.
                    if (
                        not mapped_lm_present
                        and mapped_top != mapped_lm
                        and importlib.util.find_spec(f"mlx_lm.models.{mapped_top}")
                        is not None
                        # Redundant with the outer ``"linear_attention" in
                        # layer_types`` guard at line 1262; kept so this
                        # block stays self-contained against future
                        # refactoring.
                        and "linear_attention" in layer_types
                    ):
                        logger.warning(
                            "Routing hybrid linear-attention VLM '%s' through "
                            "mlx-lm text path '%s' (issue #284) — text_config "
                            "model_type '%s' has no matching mlx-lm module, "
                            "falling back to top-level model_type. Vision "
                            "capability is disabled for this load.",
                            model_type,
                            mapped_top,
                            text_model_type,
                        )
                        return "text"
                    if mapped_lm_present:
                        # WARNING because vision capability is permanently
                        # lost for this model load — image inputs would
                        # produce confusing errors with no other signal.
                        # Log both the top-level VLM type and the mlx-lm
                        # text-path type that the routing decision was
                        # made on, since they typically differ for
                        # hybrid VLMs (e.g. "qwen3_5_vl" → "qwen3_5").
                        logger.warning(
                            "Routing hybrid linear-attention VLM '%s' "
                            "through mlx-lm text path '%s' (issue #284). "
                            "Vision capability is disabled for this load.",
                            model_type,
                            text_model_type,
                        )
                        return "text"
                    # Fallback: some hybrid model variants flip the convention
                    # — top-level model_type is the bare arch ("qwen3_5") and
                    # text_config.model_type is a derivative tag with no
                    # mlx-lm module ("qwen3_5_text"). mlx-lm's own loader
                    # uses the top-level model_type for module resolution
                    # (mlx_lm.utils._get_classes), so when the text path
                    # lookup misses we should try the top-level before
                    # giving up.
                    if text_model_type != model_type:
                        mapped_top = LM_REMAP.get(model_type, model_type)
                        if (
                            importlib.util.find_spec(f"mlx_lm.models.{mapped_top}")
                            is not None
                        ):
                            logger.warning(
                                "Routing hybrid linear-attention VLM '%s' "
                                "through mlx-lm text path '%s' (issue #284, "
                                "via top-level fallback because "
                                "text_config.model_type '%s' has no mlx-lm "
                                "module). Vision capability disabled.",
                                model_type,
                                mapped_top,
                                text_model_type,
                            )
                            return "text"
                    # mlx-lm has no module for this model_type.  The mlx-vlm
                    # fallback chain is the known-crashing path for these
                    # models; raise at detection time so the user sees a
                    # clear load-time error rather than a silent Metal
                    # stream crash mid-inference.
                    text_mt_present = "model_type" in text_cfg
                    raise ValueError(
                        f"Cannot load '{hf_path}': it has hybrid "
                        f"linear-attention layers (model_type "
                        f"'{model_type}', "
                        + (
                            f"text_config.model_type '{text_model_type}'"
                            if text_mt_present
                            else f"text_config.model_type missing — fell "
                            f"back to top-level '{text_model_type}'"
                        )
                        + f") but mlx-lm has no module named "
                        f"'mlx_lm.models.{mapped_lm}'.  Loading through "
                        f"mlx-vlm would crash with a Metal stream error "
                        f"(issue #284).  Upgrade mlx-lm to a version "
                        f"that ships the matching text-only module"
                        + (
                            ""
                            if text_mt_present
                            else " (or add 'model_type' to text_config "
                            "in the model's config.json if it points to "
                            "a different mlx-lm architecture)"
                        )
                        + ", or — if a future mlx-vlm release has fixed "
                        "this for the model — relax the discriminator "
                        "in applerum/engine/model_manager.py "
                        "_detect_model_kind."
                    )

            # Verify mlx-vlm can handle it
            try:
                from mlx_vlm.utils import MODEL_REMAPPING as VLM_REMAP

                mapped = VLM_REMAP.get(model_type, model_type)
                spec = importlib.util.find_spec(f"mlx_vlm.models.{mapped}")
                if spec is not None:
                    return "vlm"
            except ImportError:
                pass
            # Has vision keys but mlx-vlm can't handle it — check mlx-lm
            try:
                from mlx_lm.utils import MODEL_REMAPPING as LM_REMAP

                mapped = LM_REMAP.get(model_type, model_type)
                spec = importlib.util.find_spec(f"mlx_lm.models.{mapped}")
                if spec is not None:
                    logger.info(
                        "Config has vision keys but model_type '%s' not in mlx-vlm; "
                        "mlx-lm supports it, using text",
                        model_type,
                    )
                    return "text"
            except ImportError:
                pass
            # Neither library explicitly supports it — try both via fallback
            logger.info(
                "Config has vision keys but model_type '%s' not in mlx-vlm or mlx-lm",
                model_type,
            )
            return "unknown"

        # No vision keys — check mlx-lm
        try:
            from mlx_lm.utils import MODEL_REMAPPING as LM_REMAP

            mapped = LM_REMAP.get(model_type, model_type)
            spec = importlib.util.find_spec(f"mlx_lm.models.{mapped}")
            if spec is not None:
                return "text"
        except ImportError:
            pass

        # Fallback: check mlx-vlm even without vision keys
        try:
            from mlx_vlm.utils import MODEL_REMAPPING as VLM_REMAP

            mapped = VLM_REMAP.get(model_type, model_type)
            spec = importlib.util.find_spec(f"mlx_vlm.models.{mapped}")
            if spec is not None:
                return "vlm"
        except ImportError:
            pass

        return "unknown"

    @staticmethod
    def _load_chat_template(tokenizer: Any, load_path: str, hf_path: str = "") -> None:
        """Load chat_template from file if the tokenizer doesn't have one.

        Checks local files first (chat_template.jinja, chat_template.json),
        then tries downloading from HF hub.
        """
        if getattr(tokenizer, "chat_template", None):
            return
        model_dir = Path(load_path)
        jinja = model_dir / "chat_template.jinja"
        json_file = model_dir / "chat_template.json"
        if jinja.exists():
            tokenizer.chat_template = jinja.read_text()
        elif json_file.exists():
            try:
                data = json.loads(json_file.read_text())
                tokenizer.chat_template = data["chat_template"]
            except (json.JSONDecodeError, KeyError):
                pass
        elif hf_path:
            # Try downloading from HF hub — first from the repo itself,
            # then from the base_model listed in the model card (and its -it variant).
            try:
                from huggingface_hub import hf_hub_download, model_info

                try:
                    path = hf_hub_download(hf_path, "chat_template.jinja")
                    tokenizer.chat_template = Path(path).read_text()
                    return
                except Exception as exc:
                    logger.debug(
                        "chat_template.jinja not found in %s: %s", hf_path, exc
                    )
                # Primary repo didn't have it — check base_model from model card
                try:
                    info = model_info(hf_path)
                    base = (
                        info.card_data.base_model
                        if info.card_data and hasattr(info.card_data, "base_model")
                        else None
                    )
                    if isinstance(base, list):
                        base = base[0] if base else None
                    if base and base != hf_path:
                        candidates = [base]
                        if not base.endswith("-it"):
                            candidates.append(f"{base}-it")
                        for candidate in candidates:
                            try:
                                path = hf_hub_download(candidate, "chat_template.jinja")
                                tokenizer.chat_template = Path(path).read_text()
                                return
                            except Exception as exc:
                                logger.debug(
                                    "chat_template.jinja not found in %s: %s",
                                    candidate,
                                    exc,
                                )
                                continue
                except Exception as exc:
                    logger.warning(
                        "Failed to fetch model info for %s: %s", hf_path, exc
                    )
            except ImportError:
                pass

    def _try_lm_then_vlm(
        self, load_path: str, label: str
    ) -> tuple[Any, Any, bool, TemplateCaps]:
        """Try loading with mlx-lm first, fall back to mlx-vlm on failure."""
        try:
            import mlx_lm

            model, tokenizer = _load_with_model_type_fallback(mlx_lm, load_path)
            caps = detect_caps(tokenizer)
            return model, tokenizer, False, caps
        except _FALLBACK_EXCEPTIONS as exc:
            logger.warning("mlx-lm failed for %s (%s), trying mlx-vlm", label, exc)
            from applerum.engine.vlm_load import load_vlm

            try:
                model, processor = load_vlm(load_path)
            except FileNotFoundError as vlm_exc:
                raise ValueError(
                    f"Model '{label}' not found at '{load_path}'. "
                    f"Verify the model path is correct and the files are downloaded. "
                    f"Use 'applerum models pull {label}' or provide a valid HuggingFace path."
                ) from vlm_exc
            tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
            self._load_chat_template(tok, load_path, label)
            caps = detect_caps(tok)
            return model, processor, True, caps

    @staticmethod
    def _vlm_fallback_load(
        load_path: str, hf_path: str, *, lazy: bool
    ) -> tuple[Any, Any, Any]:
        """Load a VLM via mlx-vlm and extract the language model + tokenizer.

        Returns (language_model, tokenizer, vlm_model).
        """
        from applerum.engine.vlm_load import load_vlm

        logger.info("mlx-lm failed for %s, falling back to mlx-vlm", hf_path)
        vlm_model, processor = load_vlm(load_path, lazy=lazy)
        model = vlm_model.language_model
        tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        return model, tokenizer, vlm_model

    def _flash_dir(self, hf_path: str) -> Path | None:
        """Return the flash-prepared directory for a model, if it exists."""
        if self.store is None:
            return None
        flash_path = self.store.model_dir(hf_path) / "flash"
        if flash_path.exists() and (flash_path / "flash_layout.json").exists():
            return flash_path
        return None

    async def _probe_cache_capabilities(self, lm: LoadedModel) -> None:
        """Probe how the model's prompt cache can be safely reused, recording
        the result on ``lm.supports_cache_trim`` and ``lm.supports_cache_persistence``.

        **Caller contract**: the caller must register ``lm`` in ``_loaded``
        BEFORE calling this method (so concurrent ``ensure_loaded`` callers
        see the model). This is safe because every ``lm.*`` flag assignment
        in this method completes synchronously, before the first ``await``
        (the ``finally`` block's Metal flush).  Do not insert an ``await``
        before the ``lm.supports_cache_* = ...`` lines without updating the
        caller-side registration guard accordingly.

        Hybrid sliding-window models (Gemma 4, Qwen3-Next) include
        `RotatingKVCache` layers which become non-trimmable once the
        rotating buffer fills.  Detecting this once at load time lets the
        request path skip a doomed `trim_prompt_cache()` call (which
        would silently return 0 and force a full prefill).

        Hybrid SSM-style models (Qwen3.5, Qwen3-Next gated-delta layers) use
        ``ArraysCache`` whose stored state cannot be reused across requests
        without crashing mlx-lm during the next prefill — see issue #284.
        Such models keep within-request cache reuse but skip the cross-
        request store/load path.

        Always probes the bare mlx-lm cache — trim behaviour is determined
        by the underlying layer classes, not the quantization wrapper, and
        TurboQuant/Spectral factories would otherwise pull calibration data
        off disk on every model load only to throw the result away.
        """
        if lm.is_whisper or lm.is_tts or lm.is_reranker or lm.is_image:
            # Whisper / TTS / cross-encoder rerankers / image models have no
            # LLM-style prompt cache; nothing to probe.
            return
        try:
            from mlx_lm.models.cache import make_prompt_cache
        except ImportError:
            return  # mlx-lm prompt cache unavailable; nothing to probe

        cache_model = (
            getattr(lm.model, "language_model", lm.model) if lm.is_vlm else lm.model
        )
        probe_cache: list | None = None
        probe_succeeded = False
        # Hoisted so the logging dispatch below can read the raw allowlist
        # result (#343 vs #284 attribution).  Dispatch is gated on
        # probe_succeeded, so the False default is harmless on exception.
        persist_layout_ok = False
        try:
            probe_cache = make_prompt_cache(cache_model)
            # Stage both results before assigning so a hypothetical raise
            # in either probe doesn't leave one flag set and the other
            # falling into the except handler's defaults.  Currently both
            # probes are pure string-set lookups that can't raise, but the
            # pattern is cheap and removes the ordering dependency.
            # ``persist_layout_ok`` is a third intermediate computed here
            # and consumed in the logging dispatch outside the try, but
            # its read site is gated on ``probe_succeeded`` — if any
            # fallible logic is later inserted between the two probes,
            # an exception there leaves ``persist_layout_ok = False`` with
            # ``probe_succeeded = False`` and the dispatch is skipped.
            trim_ok = _cache_supports_trim(probe_cache)
            # Raw layout-persistence result from the allowlist, kept
            # separately from the post-#343 effective flag so the
            # logging dispatch below can distinguish the two non-
            # persistable sub-cases (#343 RotatingKVCache vs #284
            # ArraysCache) and emit the correct attribution.
            persist_layout_ok = _cache_supports_persistence(probe_cache)
            # Issue #343: non-trimmable cache layouts (RotatingKVCache,
            # ChunkedKVCache) can never realign their stored prompt +
            # generated state with the next request's tokens.  In real
            # chat flow the client-supplied assistant message retokenizes
            # differently from what the model actually emitted (whitespace,
            # EOS handling, early-stop, chat-template stop sequences), so
            # the trim check at lookup time always demands a non-zero
            # rollback that these caches can't perform — and the cached
            # entry is discarded.  Storing under those conditions is pure
            # overhead with no realistic recovery path.  Treat the same as
            # ArraysCache (#284): disable persistence at probe time and
            # short-circuit the store/load path entirely.  Trim implies
            # persist; persist without trim does not, post-#343.
            #
            # Today ``trim_ok ⇒ persist_layout_ok`` holds because
            # _TRIMMABLE_CACHE_CLASSES ⊂ _PERSISTABLE_CACHE_CLASSES, but
            # the two-term form is kept on purpose so the formula self-
            # corrects if that subset relation ever breaks (e.g. a
            # future cache class added to the trim allowlist but not the
            # persist allowlist).  Do not simplify to ``persist_ok =
            # trim_ok``: that would silently over-persist any such class
            # at the next mlx-lm release.
            persist_ok = persist_layout_ok and trim_ok
            ckpt_ok = _cache_supports_checkpoint_persistence(probe_cache)
            # Checkpoint path is preferred for non-trimmable layouts; for
            # trimmable layouts the existing flat path is simpler and
            # equivalent — keep flat.  VLMs are excluded unless their
            # language model is known to take text-only token input
            # (``_VLM_CHECKPOINT_MODEL_TYPES``, #745): their text requests
            # drive ``model.language_model`` and hand mlx-vlm the result as a
            # ``PromptCacheState`` (``_setup_vlm_via_checkpoint_path``). For
            # any other VLM a token-only forward may crash or build wrong
            # cache state, so it keeps mlx-vlm's own reuse.  KV-quant wrappers
            # (TurboQuant / SpectralQuant) are no longer excluded:
            # ``TurboQuantKVCache.__deepcopy__`` handles the ``mx.Dtype``
            # pickle hazard and eager-evals the private dequant side buffers
            # that ``flatten_cache_state`` doesn't see; ``SpectralQuantKVCache``
            # deepcopies cleanly via the default walk.  The
            # ``_kv_quant_blocks_snapshot`` hook is retained as a registration
            # point for any future kv-quant cache class that proves unsafe.
            lm.uses_checkpoint_persistence = (
                ckpt_ok
                and not trim_ok
                and (not lm.is_vlm or _vlm_checkpoint_capable(lm))
                and not _kv_quant_blocks_snapshot(lm.kv_cache_quant)
            )
            lm.supports_cache_trim = trim_ok
            lm.supports_cache_persistence = persist_ok or lm.uses_checkpoint_persistence
            probe_succeeded = True
        except Exception:
            # Best-effort probe; on failure assume trim works so the
            # request path's existing partial-trim fallback handles it.
            # Persistence has no equivalent fallback — store + reload of an
            # ArraysCache crashes the next request (issue #284) — so default
            # to False on probe failure.  Worst case we lose cross-request
            # cache reuse for a model that didn't need protection.
            # Logged at WARNING because the consequence — cross-request
            # cache reuse silently disabled for this model — would be hard
            # to diagnose from DEBUG output alone.
            logger.warning(
                "Cache probe raised an exception for %s; defaulting to "
                "trimmable, non-persistable. Cross-request prompt cache "
                "reuse is disabled for this model.",
                lm.name,
                exc_info=True,
            )
            lm.supports_cache_trim = True
            lm.supports_cache_persistence = False
            lm.uses_checkpoint_persistence = False
        finally:
            if probe_cache is not None:
                del probe_cache
                # All cache flags (supports_cache_trim,
                # supports_cache_persistence) are set synchronously above
                # — this is the method's first await.  Do not insert an
                # await before the flag assignments without also verifying
                # that concurrent ensure_loaded callers, which may observe
                # the registered LoadedModel during this yield, see
                # fully-configured flags.
                #
                # Guarded on _pending_cleanups (matching all other
                # _flush_metal sites): if a deferred cleanup is still
                # running, its own _flush_metal will drain the released
                # probe memory when it completes.
                if not self._pending_cleanups:
                    await self._flush_metal()

        # Single load-time log site for "cross-request reuse disabled."
        # Distinguishes the two disable reasons by inspecting the raw
        # layout-persistence result captured above:
        #
        #   layout-persistable + non-trimmable → #343 (RotatingKVCache,
        #       ChunkedKVCache); the layout itself could persist but the
        #       fold in _probe forces it off because stored state can't
        #       realign across requests.
        #
        #   layout non-persistable              → #284 (ArraysCache /
        #       hybrid SSM, or an unclassified cache type that's not on
        #       either allowlist).
        #
        # The two reasons are mutually exclusive given the current
        # allowlists (_TRIMMABLE_CACHE_CLASSES ⊂ _PERSISTABLE_CACHE_CLASSES),
        # so this is exactly one line per affected model with correct
        # attribution.  Probe-failure path already WARNED above and is
        # skipped here.
        if probe_succeeded and not lm.supports_cache_persistence:
            if persist_layout_ok:
                logger.info(
                    "Model %s uses a non-trimmable hybrid sliding-window "
                    "cache (RotatingKVCache/ChunkedKVCache); cross-request "
                    "prompt cache reuse is disabled (issue #343).",
                    lm.name,
                )
            else:
                logger.info(
                    "Model %s uses a non-persistable cache (hybrid SSM/"
                    "ArraysCache or unclassified); cross-request prompt "
                    "cache reuse is disabled (issue #284).",
                    lm.name,
                )
        # One-pass cleanup of any stale pre-PR on-disk entries for this
        # model.  Gated on BOTH probe_succeeded and not-persistable so we
        # only wipe disk when we KNOW the model is non-persistable.  On a
        # probe-failure path, supports_cache_persistence is False as a
        # safe default but the model may be genuinely persistable —
        # deleting its disk cache because of a transient probe failure
        # (e.g. import error during make_prompt_cache, OOM) would
        # destroy valid cached prefixes.  Stale pre-PR files on a probe-
        # failure model are handled by the existing disk-size eviction.
        if probe_succeeded and not lm.supports_cache_persistence:
            try:
                removed = lm.prompt_cache_store.clear_disk()
                if removed:
                    logger.info(
                        "Removed %d stale on-disk prompt cache file(s) for "
                        "non-persistable model %s",
                        removed,
                        lm.name,
                    )
            except Exception:
                logger.debug(
                    "clear_disk failed for %s; non-persistable cleanup "
                    "deferred to disk-size eviction",
                    lm.name,
                    exc_info=True,
                )

    def _read_context_length(
        self, hf_path: str, tokenizer: Any, is_vlm: bool
    ) -> int | None:
        """Context window for a freshly loaded text/VLM model (#715).

        Reads the model's config.json (KB-sized, already on disk after the
        load) plus the tokenizer's ``model_max_length``; any failure yields
        None, which disables the over-window check rather than guessing.
        """
        # A models.json entry may be an absolute local directory, whose
        # config.json lives there rather than under the store (same rule as
        # ``_build_speculative_decoder``'s bundled-draft probe).
        model_dir: Path | None = None
        if Path(hf_path).is_absolute():
            model_dir = Path(hf_path)
        elif self.store is not None:
            model_dir = self.store.model_dir(hf_path)
        config = None
        if model_dir is not None:
            try:
                config = json.loads((model_dir / "config.json").read_text())
            except (OSError, ValueError):
                config = None
        # mlx-vlm returns a processor; the length lives on its text tokenizer.
        tok = getattr(tokenizer, "tokenizer", tokenizer) if is_vlm else tokenizer
        try:
            resolved = resolve_context_length(config, tok)
        except Exception:
            logger.debug(
                "Could not resolve context length for %s", hf_path, exc_info=True
            )
            return None
        try:
            config_window = resolve_context_length(config)
        except Exception:
            # Diagnostic only — never let it disable the check.
            config_window = None
        if config_window is not None and resolved != config_window:
            # The larger (tokenizer) limit wins so long-context use keeps
            # working, but prompts between the two are past the config's
            # positional window — make that gap visible.
            logger.info(
                "%s: config.json declares a %d-token window but the tokenizer "
                "allows %d; rejecting prompts only at %d tokens",
                hf_path,
                config_window,
                resolved,
                resolved,
            )
        return resolved

    def _find_spectral_dir(
        self, hf_path: str, kv_cache_quant: str | None
    ) -> Path | None:
        """Return the spectral calibration directory if spectral quant is configured.

        Covers ``spectral:N`` (``<model>/spectral``) and ``spectral-qa:N``
        (``<model>/spectral_qa``, attention objective, #749); each method
        reads only its own directory so both can coexist for A/B runs.
        """
        if kv_cache_quant is None:
            return None
        method = kv_cache_quant.split(":", 1)[0]
        if method not in SPECTRAL_CALIBRATIONS or ":" not in kv_cache_quant:
            return None
        if self.store is None:
            return None

        # Parse and validate bit width before checking for calibration data.
        # Defence-in-depth: config.py's validator already gates all real
        # entrypoints; this protects direct callers (e.g. tests) that bypass
        # config loading and would otherwise hit a cryptic downstream error.
        try:
            configured_bits = int(kv_cache_quant.split(":", 1)[1])
        except (ValueError, IndexError):
            raise ValueError(
                f"Invalid SpectralQuant config {kv_cache_quant!r}; "
                f"expected {method}:2 or {method}:4"
            )
        if configured_bits not in (2, 4):
            raise ValueError(
                f"Invalid SpectralQuant bit width {kv_cache_quant!r}; expected 2 or 4"
            )

        objective, dir_name = SPECTRAL_CALIBRATIONS[method]
        recalibrate_cmd = _spectral_prepare_cmd(hf_path, method, configured_bits)
        spectral_path = self.store.model_dir(hf_path) / dir_name
        if spectral_path.exists() and (spectral_path / "spectral_config.json").exists():
            try:
                config = json.loads(
                    (spectral_path / "spectral_config.json").read_text()
                )
            except (json.JSONDecodeError, OSError) as exc:
                raise SpectralCalibrationMissingError(
                    f"SpectralQuant configured ({kv_cache_quant}) but calibration "
                    f"file at {spectral_path}/spectral_config.json is unreadable "
                    f"({exc}). Re-run '{recalibrate_cmd}'."
                )
            meta = config.get("meta", {})
            cal_bits = meta.get("avg_bits")
            if cal_bits is not None and cal_bits != configured_bits:
                raise SpectralCalibrationMissingError(
                    f"SpectralQuant configured ({kv_cache_quant}) but calibration "
                    f"data at {spectral_path} was generated with "
                    f"--avg-bits {cal_bits}. Run '{recalibrate_cmd}' "
                    f"to re-calibrate at {configured_bits}-bit, "
                    f"or set APPLERUM_KV_CACHE_QUANT={method}:{cal_bits} "
                    f"to use the existing calibration."
                )
            # Pre-#749 calibrations record no objective and are reconstruction,
            # so only plain ``spectral`` may fall back; a ``spectral_qa`` dir
            # with no recorded objective is of unknown origin.
            cal_objective = meta.get("objective", "reconstruction")
            if cal_objective != objective:
                made_with = (
                    f"was generated with --objective {cal_objective}"
                    if "objective" in meta
                    else "records no calibration objective"
                )
                raise SpectralCalibrationMissingError(
                    f"SpectralQuant configured ({kv_cache_quant}) but calibration "
                    f"data at {spectral_path} {made_with}. "
                    f"Run '{recalibrate_cmd}'."
                )
            return spectral_path

        # Auto-calibrate if enabled
        if settings.kv_cache_auto_calibrate:
            return self._auto_calibrate_spectral(hf_path, kv_cache_quant)

        other_bits = 4 if configured_bits == 2 else 2
        raise SpectralCalibrationMissingError(
            f"SpectralQuant configured ({kv_cache_quant}) but no calibration data "
            f"found at {spectral_path}. Run '{recalibrate_cmd}' "
            f"to calibrate. Calibration collects KV vectors from "
            f"~{_SPECTRAL_DEFAULT_NUM_SAMPLES} text samples (C4 by default) "
            f"and computes per-layer eigendecompositions for non-uniform "
            f"bit allocation ({_SPECTRAL_DEFAULT_MAX_TOKENS_PER_HEAD} "
            f"tokens/head). "
            f"Use --avg-bits {other_bits} for {other_bits}-bit mode, "
            f"--samples N to change sample count, "
            f"--calibration-dataset synthetic to override dataset. "
            f"Or set APPLERUM_KV_CACHE_AUTO_CALIBRATE=true to auto-calibrate."
        )

    def _auto_calibrate_spectral(self, hf_path: str, kv_cache_quant: str) -> Path:
        """Run spectral calibration automatically with default settings."""
        import logging

        from applerum.engine.spectralquant_calibrate import calibrate_model

        method, bits_str = kv_cache_quant.split(":")
        assert method in SPECTRAL_CALIBRATIONS, (
            f"_auto_calibrate_spectral called with non-spectral quant: "
            f"{kv_cache_quant!r}"
        )
        objective, dir_name = SPECTRAL_CALIBRATIONS[method]
        avg_bits = int(bits_str)
        local_dir = self.store.model_dir(hf_path)
        prepare_cmd = _spectral_prepare_cmd(hf_path, method, avg_bits)
        logger = logging.getLogger(__name__)
        logger.info(
            "Auto-calibrating %s quant (%s-bit) for %s "
            "(this may take several minutes)...",
            method,
            avg_bits,
            hf_path,
        )
        try:
            output_dir = calibrate_model(
                model_path=str(local_dir),
                output_dir=local_dir / dir_name,
                num_samples=64,
                calibration_dataset="c4",
                avg_bits=avg_bits,
                max_tokens_per_head=2048,
                objective=objective,
            )
        except Exception as exc:
            raise SpectralCalibrationMissingError(
                f"Auto-calibration failed for {hf_path}: {exc}. "
                f"Run '{prepare_cmd}' manually."
            ) from exc
        spectral_path = Path(output_dir)
        if spectral_path.exists() and (spectral_path / "spectral_config.json").exists():
            logger.info("Auto-calibration complete for %s", hf_path)
            return spectral_path
        raise SpectralCalibrationMissingError(
            f"Auto-calibration completed but spectral data not found at "
            f"{spectral_path}. Run '{prepare_cmd}' manually."
        )

    def _find_shard_dir(self, hf_path: str, kv_cache_quant: str | None) -> Path | None:
        """Return the shard calibration directory if shard quant is configured."""
        if kv_cache_quant is None or not kv_cache_quant.startswith("shard:"):
            return None
        if self.store is None:
            return None

        # Parse and validate bit width before checking for calibration data.
        # Defence-in-depth, mirroring _find_spectral_dir: config.py's
        # validator gates all real entrypoints; this protects direct callers.
        try:
            configured_bits = int(kv_cache_quant.split(":", 1)[1])
        except (ValueError, IndexError):
            raise ValueError(
                f"Invalid shard quant config {kv_cache_quant!r}; "
                f"expected shard:2, shard:4 or shard:8"
            )
        if configured_bits not in (2, 4, 8):
            raise ValueError(
                f"Invalid shard bit width {kv_cache_quant!r}; expected 2, 4 or 8"
            )

        shard_path = self.store.model_dir(hf_path) / "shard"
        if shard_path.exists() and (shard_path / "shard_config.json").exists():
            try:
                config = json.loads((shard_path / "shard_config.json").read_text())
            except (json.JSONDecodeError, OSError) as exc:
                recalibrate_cmd = f"applerum shard prepare {hf_path}"
                if configured_bits != 4:
                    recalibrate_cmd += f" --bits {configured_bits}"
                raise ShardCalibrationMissingError(
                    f"Shard quant configured ({kv_cache_quant}) but calibration "
                    f"file at {shard_path}/shard_config.json is unreadable "
                    f"({exc}). Re-run '{recalibrate_cmd}'."
                )
            cal_bits = config.get("meta", {}).get("bits")
            if cal_bits is not None and cal_bits != configured_bits:
                calibrate_cmd = (
                    f"applerum shard prepare {hf_path} --bits {configured_bits}"
                )
                raise ShardCalibrationMissingError(
                    f"Shard quant configured ({kv_cache_quant}) but calibration "
                    f"data at {shard_path} was generated with --bits {cal_bits}. "
                    f"Run '{calibrate_cmd}' to re-calibrate at "
                    f"{configured_bits}-bit, or set "
                    f"APPLERUM_KV_CACHE_QUANT=shard:{cal_bits} to use the "
                    f"existing calibration."
                )
            return shard_path

        # Auto-calibrate if enabled
        if settings.kv_cache_auto_calibrate:
            return self._auto_calibrate_shard(hf_path, kv_cache_quant)

        calibrate_cmd = f"applerum shard prepare {hf_path}"
        if configured_bits != 4:  # 4 is calibrate_model_shard's default bits
            calibrate_cmd += f" --bits {configured_bits}"
        raise ShardCalibrationMissingError(
            f"Shard quant configured ({kv_cache_quant}) but no calibration data "
            f"found at {shard_path}. Run '{calibrate_cmd}' to calibrate. "
            f"Calibration collects KV vectors from text samples (C4 by "
            f"default), fits per-head no-RoPE PCA bases for keys and "
            f"product-VQ codebooks for values. "
            f"Use --samples N to change sample count, "
            f"--calibration-dataset synthetic to override dataset. "
            f"Or set APPLERUM_KV_CACHE_AUTO_CALIBRATE=true to auto-calibrate."
        )

    def _auto_calibrate_shard(self, hf_path: str, kv_cache_quant: str) -> Path:
        """Run shard calibration automatically with default settings."""
        import logging

        from applerum.engine.shardquant_calibrate import calibrate_model_shard

        method, bits_str = kv_cache_quant.split(":")
        assert method == "shard", (
            f"_auto_calibrate_shard called with non-shard quant: {kv_cache_quant!r}"
        )
        bits = int(bits_str)
        local_dir = self.store.model_dir(hf_path)
        logger = logging.getLogger(__name__)
        logger.info(
            "Auto-calibrating shard quant (%s-bit) for %s "
            "(this may take several minutes)...",
            bits,
            hf_path,
        )
        try:
            output_dir = calibrate_model_shard(
                model_path=str(local_dir),
                num_samples=64,
                calibration_dataset="c4",
                bits=bits,
                max_tokens_per_head=2048,
            )
        except Exception as exc:
            raise ShardCalibrationMissingError(
                f"Auto-calibration failed for {hf_path}: {exc}. "
                f"Run 'applerum shard prepare {hf_path}' manually."
            ) from exc
        shard_path = Path(output_dir)
        if shard_path.exists() and (shard_path / "shard_config.json").exists():
            logger.info("Auto-calibration complete for %s", hf_path)
            return shard_path
        raise ShardCalibrationMissingError(
            f"Auto-calibration completed but shard data not found at "
            f"{shard_path}. Run 'applerum shard prepare {hf_path}' manually."
        )

    def _is_flash_enabled(self, flash_config: ResolvedFlashConfig) -> bool:
        return flash_config.enabled

    def _load_flash_model(
        self,
        hf_path: str,
        load_path: str,
        flash_dir: Path,
        *,
        model_exp: Any,
        flash_config: ResolvedFlashConfig,
    ) -> tuple[Any, Any, bool, TemplateCaps, Any]:
        """Load a model in flash mode (LLM in a Flash).

        1. Load model normally via mlx-lm
        2. Create FlashWeightStore, PredictorBank, WindowManager
        3. Wrap model with FlashModelWrapper (replaces FFN layers)
        """
        from applerum.engine.flash.flash_model import FlashConfig, FlashModelWrapper
        from applerum.engine.flash.predictor import LookaheadBank, PredictorBank
        from applerum.engine.flash.weight_store import FlashWeightStore

        logger.info("Loading model %s in flash mode from %s", hf_path, flash_dir)

        # Load the full model first (we'll free FFN weights after wrapping).
        # VL models (e.g. Qwen3.5) have vision tower weights in safetensors
        # that the text-only model class doesn't use — retry with strict=False.
        from applerum.engine.flash.prepare import load_model_with_strict_fallback

        is_vlm = False
        try:
            model, tokenizer = load_model_with_strict_fallback(load_path, lazy=False)
        except _FALLBACK_EXCEPTIONS:
            # lazy=True: avoid materializing vision encoder weights that are
            # discarded after extracting language_model; Flash loads from SSD.
            model, tokenizer, _ = self._vlm_fallback_load(load_path, hf_path, lazy=True)
            is_vlm = True
        caps = detect_caps(tokenizer)

        # Load predictor bank
        predictor_path = flash_dir / "predictors"
        predictor_bank = PredictorBank.load(predictor_path)

        # Read flash layout for dimensions
        layout_config = json.loads((flash_dir / "flash_layout.json").read_text())

        runtime_flash_config = FlashConfig(
            hidden_size=layout_config["hidden_size"],
            intermediate_size=layout_config["intermediate_size"],
            num_layers=layout_config["num_layers"],
            sparsity_threshold=flash_config.sparsity_threshold,
            min_active_neurons=flash_config.min_active_neurons,
            max_active_neurons=flash_config.max_active_neurons,
            window_size=model_exp.flash_window_size,
            io_threads=model_exp.flash_io_threads,
            cache_budget_neurons=model_exp.flash_cache_budget_neurons,
            memory_budget_fraction=flash_config.memory_budget_fraction,
            prefetch=flash_config.prefetch,
            prefetch_confidence_threshold=model_exp.flash_prefetch_confidence_threshold,
            prefetch_min_neurons=model_exp.flash_prefetch_min_neurons,
            prefetch_max_neurons=model_exp.flash_prefetch_max_neurons,
            prefetch_io_threads=model_exp.flash_prefetch_io_threads,
        )

        weight_store = FlashWeightStore(
            flash_dir,
            num_io_threads=runtime_flash_config.io_threads,
            cache_budget_neurons=runtime_flash_config.cache_budget_neurons,
            bypass_cache=model_exp.flash_bypass_os_cache,
            use_preallocated_buffer=model_exp.flash_preallocated_buffer,
        )

        # ``FlashWeightStore.__init__`` opened one fd per layer and a thread
        # pool; ``FlashModelWrapper`` adds a prefetcher pool. Any failure from
        # here on (wrapper build, draft-model load, vocab mismatch) must close
        # them or every failed attempt permanently leaks num_layers fds + the
        # thread pools (#624).
        wrapped: Any = None
        draft_model: Any = None
        try:
            # Load lookahead predictors if available (for speculative prefetching)
            lookahead_bank = None
            lookahead_path = flash_dir / "lookahead_predictors"
            if flash_config.prefetch and lookahead_path.exists():
                try:
                    lookahead_bank = LookaheadBank.load(lookahead_path)
                    logger.info(
                        "Loaded lookahead predictor bank from %s", lookahead_path
                    )
                except Exception:
                    logger.warning(
                        "Failed to load lookahead predictors, falling back to "
                        "sparsity predictor",
                        exc_info=True,
                    )

            # Wrap model — this replaces FFN layers and frees original weights
            wrapped = FlashModelWrapper(
                model,
                predictor_bank,
                weight_store,
                runtime_flash_config,
                lookahead_bank,
            )

            if flash_config.flash_speculative:
                from applerum.engine.flash.speculative import SpeculativeFlashDecoder

                if not flash_config.flash_speculative_draft_model:
                    raise ValueError(
                        "flash_speculative requires flash_speculative_draft_model "
                        "to be set (APPLERUM_FLASH_SPECULATIVE_DRAFT_MODEL)"
                    )

                logger.info(
                    "Loading draft model %s for speculative decoding",
                    flash_config.flash_speculative_draft_model,
                )
                # Through the model store like every other draft (#760) — a
                # raw repo id would be fetched into the HF cache.
                draft_model, _draft_tokenizer = load_model_with_strict_fallback(
                    self._resolve_draft_path(
                        flash_config.flash_speculative_draft_model
                    ),
                    lazy=False,
                )

                # Verify vocab compatibility — a mismatch causes silent token ID errors
                target_vocab = getattr(
                    getattr(wrapped, "args", None), "vocab_size", None
                )
                draft_vocab = getattr(
                    getattr(draft_model, "args", None), "vocab_size", None
                )
                if (
                    target_vocab is not None
                    and draft_vocab is not None
                    and target_vocab != draft_vocab
                ):
                    raise ValueError(
                        f"Draft model vocab_size ({draft_vocab}) does not match "
                        f"target model vocab_size ({target_vocab}). "
                        f"Speculative decoding requires matching vocabularies."
                    )

                decoder = SpeculativeFlashDecoder(
                    draft_model=draft_model,
                    target_model=wrapped,
                    num_speculative_tokens=flash_config.flash_speculative_tokens,
                    prefetcher=wrapped.prefetcher,
                )
                return wrapped, tokenizer, is_vlm, caps, decoder

            return wrapped, tokenizer, is_vlm, caps, None
        except Exception:
            # Teardown in the same order as ``_close_loaded_model``: prefetcher
            # before the weight store (prefetch tasks submit into the store's
            # pool, so reversing the order references a closed store).
            if wrapped is not None:
                prefetcher = getattr(wrapped, "prefetcher", None)
                if prefetcher is not None:
                    try:
                        prefetcher.close()
                    except Exception:
                        logger.exception(
                            "Error closing prefetcher after failed flash load"
                        )
            try:
                weight_store.close()
            except Exception:
                logger.exception("Error closing weight store after failed flash load")
            # If the speculative branch loaded a draft model before failing
            # (e.g. the vocab-mismatch raise), drop its reference and return
            # its GPU weights to the pool promptly rather than waiting for GC.
            if draft_model is not None:
                del draft_model
                mx.clear_cache()
            raise

    def _flash_moe_dir(self, hf_path: str) -> Path | None:
        """Return the flash-MoE directory for a model, if it exists."""
        if self.store is None:
            return None
        flash_moe_path = self.store.model_dir(hf_path) / "flash_moe"
        if (
            flash_moe_path.exists()
            and (flash_moe_path / "flash_moe_layout.json").exists()
        ):
            return flash_moe_path
        return None

    def _is_flash_moe_enabled(
        self, flash_moe_config: FlashMoeConfig, hf_path: str | None = None
    ) -> bool:
        if flash_moe_config.enabled:
            return True
        # A converted Edge0 latent pack has no other way to run: its routed
        # experts exist only as records in the pack's experts.bin, which the
        # Flash-MoE path streams. Don't make the user opt in to the only mode.
        if hf_path is not None and self.store is not None:
            from applerum.engine.edge0.convert import read_edge0_config

            return read_edge0_config(self.store.model_dir(hf_path)) is not None
        return False

    def _require_edge0_bundle(self, hf_path: str, flash_moe_dir: Path | None) -> None:
        """Refuse to load a converted Edge0 pack whose ``flash_moe/`` is gone.

        Its routed experts exist only behind that bundle. Falling through to
        the ordinary loaders would load it non-strictly (the experts are
        absent from the safetensors by design) with randomly initialized
        experts, and serve garbage instead of failing.
        """
        if flash_moe_dir is not None or self.store is None:
            return
        from applerum.engine.edge0.convert import read_edge0_config

        model_dir = self.store.model_dir(hf_path)
        if read_edge0_config(model_dir) is not None:
            raise ValueError(
                f"Edge0 pack '{hf_path}' is converted but its flash_moe bundle "
                f"is missing from {model_dir}. Delete config.json there (or "
                "re-pull the model) to convert it again."
            )

    def _load_flash_moe_model(
        self,
        hf_path: str,
        load_path: str,
        flash_moe_dir: Path,
        *,
        flash_moe_config: FlashMoeConfig,
    ) -> tuple[Any, Any, bool, TemplateCaps]:
        """Load a model in Flash-MoE mode.

        1. Load model with lazy=True to avoid materializing expert weights
        2. Wrap via the shared ``wrap_flash_moe`` kernel (weight store +
           FlashMoeModelWrapper replacing SwitchGLU + eval of only the
           non-expert params)
        """
        from applerum.engine.flash.flash_moe_model import wrap_flash_moe

        import mlx_lm

        logger.info(
            "Loading model %s in Flash-MoE mode from %s", hf_path, flash_moe_dir
        )

        is_vlm = False
        try:
            model, tokenizer = _load_with_model_type_fallback(
                mlx_lm, load_path, lazy=True
            )
        except _FALLBACK_EXCEPTIONS:
            # Served with is_vlm=True via mlx_vlm.stream_generate, so mirror
            # the non-flash VLM loader: wrap the FULL VLM (stream_generate
            # reads ``model.language_model``; the wrapper finds the decoder
            # layers itself, and its non-expert eval also covers the vision
            # tower) and keep the mlx-vlm processor as the "tokenizer"
            # (stream_generate needs its ``detokenizer``).
            from applerum.engine.vlm_load import load_vlm

            logger.info("mlx-lm failed for %s, falling back to mlx-vlm", hf_path)
            model, processor = load_vlm(load_path, lazy=True)
            tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
            self._load_chat_template(tok, load_path, hf_path)
            caps = detect_caps(tok)
            tokenizer = processor
            is_vlm = True
        else:
            caps = detect_caps(tokenizer)

        # The store is not returned: unload recovers it from the wrapper's
        # `_weight_store` attribute.
        wrapped, _ = wrap_flash_moe(
            model,
            flash_moe_dir,
            io_threads=flash_moe_config.io_threads,
            cache_budget_experts=flash_moe_config.cache_budget_experts,
        )

        return wrapped, tokenizer, is_vlm, caps

    def _build_speculative_decoder(
        self,
        model: Any,
        hf_path: str,
        spec_config: SpeculativeConfig,
        *,
        tokenizer: Any = None,
        is_vlm: bool = False,
        unwrap_language_model: bool = False,
    ) -> Any:
        """Dispatch ``spec_config.strategy`` to the matching decoder loader.

        Single source of truth for the strategy → ``_load_*_decoder`` mapping,
        shared by the flash-MoE, VLM, and text branches of ``_load_model``
        (which previously each carried a near-identical if/elif chain).

        ``is_vlm`` is forwarded to the pld and classic loaders (the only two
        that accept it). ``unwrap_language_model`` selects the
        self-speculative target: the VLM path drafts off the inner
        ``model.language_model`` while the dense/flash-MoE paths draft off the
        model itself — callers that don't pass it keep the model unwrapped.
        ``tokenizer`` is consumed only by ``proxy_tuning``.

        Branches for strategies a given caller can't reach (e.g. ``eagle`` /
        ``mtp`` / ``proxy_tuning`` are rejected upstream on flash-MoE and VLM
        targets via ``_FLASH_MOE_INCOMPATIBLE_STRATEGIES``) are simply never
        exercised from that path; keeping them here costs nothing and avoids a
        silent fall-through to classic speculative.
        """
        strategy = spec_config.strategy

        # Bundled-subdir probe: when no draft is configured and the strategy
        # supports training a draft alongside the target, check whether
        # <target-local-dir>/<strategy>/ exists and looks like a valid checkpoint.
        # Precedence: explicit draft_model > curated map (#513, future) > probe.
        if strategy in {"dflash", "eagle"} and not spec_config.draft_model:
            from applerum.engine.speculative_loaders import _probe_bundled_draft_dir

            _target_local: Path | None = None
            if Path(hf_path).is_absolute():
                _target_local = Path(hf_path)
            elif self.store is not None:
                _target_local = self.store.model_dir(hf_path)
            if _target_local is not None:
                _bundled = _probe_bundled_draft_dir(_target_local, strategy)
                if _bundled is not None:
                    logger.info(
                        "Auto-detected bundled %s draft at %s", strategy, _bundled
                    )
                    spec_config = spec_config._replace(draft_model=str(_bundled))

        if strategy == "dflash":
            return self._load_dflash_decoder(model, spec_config)
        if strategy == "eagle":
            return self._load_eagle_decoder(model, spec_config)
        if strategy == "mtp":
            return self._load_mtp_decoder(model, spec_config)
        if strategy == "pld":
            return self._load_pld_decoder(model, spec_config, is_vlm=is_vlm)
        if strategy == "lookahead":
            return self._load_lookahead_decoder(model, spec_config, is_vlm=is_vlm)
        if strategy == "self_speculative":
            target = (
                getattr(model, "language_model", model)
                if unwrap_language_model
                else model
            )
            return self._load_self_speculative_decoder(target, spec_config)
        if strategy == "proxy_tuning":
            return self._load_proxy_tuning_decoder(model, tokenizer, spec_config)
        return self._load_speculative_decoder(
            model, hf_path, spec_config, is_vlm=is_vlm
        )

    def _load_model(
        self,
        hf_path: str,
        *,
        model_exp: Any = None,
        spec_config: SpeculativeConfig | None = None,
        flash_config: ResolvedFlashConfig | None = None,
        flash_moe_config: FlashMoeConfig | None = None,
        weight_quant_str: str | None = None,
        image_config: Any = None,
        manifest_name: str | None = None,
        moe_gate_up_fusion: bool | None = None,
        text_only: bool = False,
    ) -> tuple[Any, Any, bool, TemplateCaps, Any]:
        """Load a model, using config.json inspection to choose the right library.

        *image_config* is the models.json ``ModelConfig`` of a declared
        ``type: "image"`` entry (#723); when set, the repo is validated against
        mflux's supported variants, downloaded into the store like any other
        model, and loaded by the mflux image loader (no config.json
        inspection).

        *model_exp* is the resolved ExperimentalSettings for this model.
        Falls back to global defaults if not provided.

        *spec_config* is the resolved ``SpeculativeConfig`` (per-model
        overrides applied). Falls back to global ``Settings`` values
        when ``None``.

        *flash_config* is the resolved Flash primary-knob config
        (``ModelConfig.resolved_flash()``). Falls back to a fresh
        resolution from global ``Settings`` values when ``None``.

        *flash_moe_config* is the resolved ``FlashMoeConfig`` (per-model
        overrides applied). Falls back to a fresh resolution from
        global ``Settings`` values when ``None``.

        *weight_quant_str* is the resolved weight quantization string
        (e.g. ``"hqq:4"``). ``None`` means no weight quantization.

        *moe_gate_up_fusion* is the resolved per-model fusion toggle
        (``ModelConfig.resolved_moe_gate_up_fusion()``). ``None`` falls back
        to the global ``settings.moe_gate_up_fusion``.

        Returns (model, tokenizer, is_vlm, caps, speculative_decoder).
        """
        if model_exp is None:
            from applerum.config import experimental

            model_exp = experimental
        if spec_config is None:
            # Delegate to the canonical resolution path so this fallback
            # can't drift from ``ModelConfig.resolved_speculative()``.
            # ``ModelConfig`` requires an ``hf_path`` but the value is
            # not consulted by ``resolved_speculative`` — it reads only
            # from ``settings`` for an unconfigured ModelConfig.
            from applerum.engine.registry import ModelConfig

            spec_config = ModelConfig(hf_path=hf_path).resolved_speculative()
        if flash_config is None:
            from applerum.engine.registry import ModelConfig

            flash_config = ModelConfig(hf_path=hf_path).resolved_flash()
        if flash_moe_config is None:
            from applerum.engine.registry import ModelConfig

            flash_moe_config = ModelConfig(hf_path=hf_path).resolved_flash_moe()
        spec_enabled = spec_config.enabled

        # Image models (#723) go through the store like every other model.
        # Validate the declared repo against mflux's supported variants BEFORE
        # downloading, so a typo can't pull tens of GB of the wrong thing.
        if image_config is not None:
            if getattr(self, "_distributed_group", None) is not None:
                raise ValueError(
                    f"Image model '{hf_path}' is not supported in distributed mode."
                )
            with _translate_mflux_import_errors(hf_path):
                from applerum.engine import image_gen

                image_gen.resolve_image_variant(hf_path)

        # Ensure model is downloaded to the store
        load_path: str = hf_path
        if self.store is not None:
            local_dir = self.store.ensure_downloaded(hf_path)
            load_path = str(local_dir)
            # Backfill manifest.json when missing so show() and list_local()
            # don't need to derive metadata on every access.
            if local_dir.exists() and not (local_dir / "manifest.json").exists():
                from applerum.models.store import _derive_manifest

                # The Ollama short name was resolved on the loop thread
                # (``_manifest_name_for``); iterating the registry here could
                # race a loop-side mutation (#760). Direct callers without one
                # fall back to the hf_path itself.
                if manifest_name is None:
                    manifest_name = self.registry.normalize_name(hf_path)

                manifest = _derive_manifest(
                    local_dir,
                    manifest_name,
                    hf_path,
                )
                manifest.save(local_dir / "manifest.json")

        if image_config is not None:
            return self._load_model_image(hf_path, image_config, load_path)

        # Check for flash-MoE-prepared model
        if self._is_flash_moe_enabled(flash_moe_config, hf_path):
            flash_moe_dir = self._flash_moe_dir(hf_path)
            self._require_edge0_bundle(hf_path, flash_moe_dir)
            if flash_moe_dir is not None:
                if (
                    spec_enabled
                    and spec_config.strategy in _FLASH_MOE_INCOMPATIBLE_STRATEGIES
                ):
                    # Both feature-conditioned strategies route through
                    # ``_load_dflash_decoder`` / ``_load_eagle_decoder``
                    # which expect a dense target; the Flash-MoE wrapper
                    # changes the forward path enough that the hidden-
                    # state hooks and GDN-rollback assumptions don't
                    # apply. Without this guard, ``eagle`` would silently
                    # fall through to ``_load_speculative_decoder`` and
                    # run classic speculative instead — a confusing
                    # behavioural mismatch with the user's setting.
                    raise ValueError(
                        f"speculative_strategy={spec_config.strategy!r} is "
                        "not supported on Flash-MoE targets. Use "
                        "speculative_strategy='classic' or "
                        "'self_speculative', or remove the speculative "
                        "settings."
                    )
                if flash_config.flash_speculative:
                    raise ValueError(
                        "flash_speculative is not supported on Flash-MoE "
                        "targets. Remove flash_speculative from models.json "
                        "(or unset APPLERUM_FLASH_SPECULATIVE) and "
                        "use speculative instead."
                    )
                if weight_quant_str:
                    logger.warning(
                        "weight_quant=%s is set but %s is loaded via "
                        "Flash-MoE; weight quantization is not applied on "
                        "the Flash-MoE code path.",
                        weight_quant_str,
                        hf_path,
                    )
                if text_only:
                    logger.warning(
                        "text_only is set but %s is loaded via Flash-MoE; "
                        "text_only is not applied on the Flash-MoE code path.",
                        hf_path,
                    )
                model, tokenizer, is_vlm, caps = self._load_flash_moe_model(
                    hf_path, load_path, flash_moe_dir, flash_moe_config=flash_moe_config
                )
                if spec_enabled:
                    decoder = self._build_speculative_decoder(
                        model,
                        hf_path,
                        spec_config,
                        tokenizer=tokenizer,
                        is_vlm=is_vlm,
                    )
                    return model, tokenizer, is_vlm, caps, decoder
                return model, tokenizer, is_vlm, caps, None

        # Check for flash-prepared model
        if self._is_flash_enabled(flash_config):
            flash_dir = self._flash_dir(hf_path)
            if flash_dir is not None:
                # PLD has no draft model and can ride on top of a Flash
                # wrapper without conflicting with the Flash speculative
                # path — wire it through after the wrap. Other strategies
                # collide with ``flash_speculative`` and are warned/ignored
                # to preserve the prior behaviour.
                pld_requested = spec_enabled and spec_config.strategy == "pld"
                # Non-PLD strategies still get ignored on Flash regardless
                # of whether ``flash_speculative`` is also set — the user's
                # ``APPLERUM_SPECULATIVE`` choice doesn't take effect either
                # way, so the warning must fire. ``flash_speculative`` is
                # an orthogonal concern (it picks the *flash-side*
                # speculative implementation; classic/dflash/eagle are
                # never honoured on a Flash target).
                if spec_enabled and not pld_requested:
                    logger.warning(
                        "APPLERUM_SPECULATIVE is enabled but %s is loaded via "
                        "Flash, which uses APPLERUM_FLASH_SPECULATIVE "
                        "for speculative decoding; the APPLERUM_SPECULATIVE "
                        "setting will be ignored.",
                        hf_path,
                    )
                if pld_requested and flash_config.flash_speculative:
                    raise ValueError(
                        "Cannot enable both flash_speculative and "
                        "speculative_strategy='pld' on the same model. "
                        "Pick one."
                    )
                if weight_quant_str:
                    logger.warning(
                        "weight_quant=%s is set but %s is loaded via "
                        "Flash; weight quantization is not applied on "
                        "the Flash code path.",
                        weight_quant_str,
                        hf_path,
                    )
                if text_only:
                    logger.warning(
                        "text_only is set but %s is loaded via Flash; "
                        "text_only is not applied on the Flash code path.",
                        hf_path,
                    )
                model, tokenizer, is_vlm, caps, decoder = self._load_flash_model(
                    hf_path,
                    load_path,
                    flash_dir,
                    model_exp=model_exp,
                    flash_config=flash_config,
                )
                if pld_requested:
                    decoder = self._load_pld_decoder(model, spec_config, is_vlm=is_vlm)
                return model, tokenizer, is_vlm, caps, decoder

        kind = self._detect_model_kind(hf_path)
        logger.info("Detected model kind for %s: %s", hf_path, kind)

        if kind == "whisper":
            return self._load_model_whisper(load_path)

        if kind == "tts":
            return self._load_model_tts(hf_path, load_path)

        if kind == "reranker":
            # Cross-encoder reranker (#369): native MLX XLM-RoBERTa loaded from
            # safetensors; tokenizer via transformers. No chat template, no
            # speculative decoder, no KV cache.
            from transformers import AutoTokenizer

            from applerum.engine.rerank import load_cross_encoder

            model = load_cross_encoder(load_path)
            tokenizer = AutoTokenizer.from_pretrained(load_path)
            return model, tokenizer, False, TemplateCaps(), None

        if kind == "vlm" and text_only:
            # ``text_only`` (models.json): serve the language tower via mlx-lm.
            # For Gemma 4 that is what makes prompt caching work across turns:
            # mlx-vlm stores the post-generation state and can't roll its
            # wrapped sliding-window layers back to the next prompt (whose
            # template drops the thought channel), so it re-prefills every
            # turn; the text path checkpoints at message boundaries instead.
            logger.info(
                "Loading VLM checkpoint %s on the text path (text_only): "
                "image/audio input is not available",
                hf_path,
            )
        elif kind == "vlm":
            # VLM detected — load with mlx-vlm directly
            try:
                from applerum.engine.vlm_load import load_vlm

                model, processor = load_vlm(load_path)
                tok = (
                    processor.tokenizer
                    if hasattr(processor, "tokenizer")
                    else processor
                )
                self._load_chat_template(tok, load_path, hf_path)
                caps = detect_caps(tok)

                # Apply HQQ weight quantization if configured
                self._maybe_quantize_model(model, True, weight_quant_str, hf_path)

                if (
                    spec_enabled
                    and spec_config.strategy in _FLASH_MOE_INCOMPATIBLE_STRATEGIES
                    and spec_config.strategy != "dflash"
                ):
                    # dflash has native VLM support via is_vlm=True in
                    # _load_dflash_decoder (hooks into language_model.layers);
                    # image requests already skip speculative at request time.
                    raise ValueError(
                        f"speculative_strategy={spec_config.strategy!r} is not "
                        "supported on VLM targets. Use "
                        "speculative_strategy='classic', 'dflash', or "
                        "'self_speculative', or remove the speculative "
                        "settings."
                    )
                if flash_config.flash_speculative:
                    raise ValueError(
                        "flash_speculative is not supported on VLM targets; "
                        "remove flash_speculative from models.json (or unset "
                        "APPLERUM_FLASH_SPECULATIVE) and use "
                        "speculative instead"
                    )
                if spec_enabled:
                    decoder = self._build_speculative_decoder(
                        model,
                        hf_path,
                        spec_config,
                        tokenizer=processor,
                        is_vlm=True,
                        unwrap_language_model=True,
                    )
                    return model, processor, True, caps, decoder
                return model, processor, True, caps, None
            except OSError as exc:
                # AutoProcessor may fail (e.g. missing preprocessor_config.json
                # in quantized repos). Fall through to lm-then-vlm fallback.
                logger.warning(
                    "mlx-vlm.load failed for %s (%s), trying fallback", hf_path, exc
                )

        # Text or unknown — try mlx-lm first, fall back to mlx-vlm
        model, tokenizer, is_vlm, caps = self._try_lm_then_vlm(load_path, hf_path)
        if text_only and is_vlm:
            logger.warning(
                "text_only is set for %s but mlx-lm could not load it (for "
                "example Gemma 4 e2b/e4b's KV-shared layers); serving it via "
                "mlx-vlm instead",
                hf_path,
            )

        # Apply HQQ weight quantization if configured.
        # The text path (including hybrid VLMs routed through mlx-lm)
        # loads a plain text model — pass is_vlm=False so we quantize
        # the model directly without looking for .language_model.
        self._maybe_quantize_model(model, False, weight_quant_str, hf_path)

        # Stack MoE expert gate/up into one matmul (bit-identical). After HQQ,
        # so it sees the final layers; never for distributed models, whose
        # model.shard() addresses switch_mlp.gate_proj / up_proj by name, nor
        # for an mlx-vlm fallback. Identity checks: a MagicMock ``settings`` in
        # tests must not switch it on.
        if moe_gate_up_fusion is None:
            moe_gate_up_fusion = settings.moe_gate_up_fusion is True
        if (
            moe_gate_up_fusion is True
            and self._distributed_group is None
            and not is_vlm
        ):
            try:
                fused = fuse_switch_glu_layers(
                    model, clear_cache=self._clear_metal_cache_serialized
                )
            except Exception as exc:
                # An optional speed-up must not cost a model that loads
                # unfused. Blocks are independent, so a partly fused model
                # is still correct.
                logger.warning(
                    "MoE gate/up fusion failed for %s; serving the remaining "
                    "blocks unfused: %s",
                    hf_path,
                    exc,
                )
            else:
                if fused:
                    logger.info(
                        "Fused expert gate/up projections in %d MoE blocks of %s",
                        fused,
                        hf_path,
                    )

        if spec_enabled and flash_config.flash_speculative:
            raise ValueError(
                "Only one speculative decoder can be active at a time; "
                "got both 'speculative' and 'flash_speculative'."
            )

        if spec_enabled:
            decoder = self._build_speculative_decoder(
                model, hf_path, spec_config, tokenizer=tokenizer
            )
            return model, tokenizer, is_vlm, caps, decoder

        return model, tokenizer, is_vlm, caps, None

    @staticmethod
    def _load_model_whisper(load_path: str):
        """Load a Whisper STT model via mlx-whisper (issue #366).

        Returns the 5-tuple shape ``_load_model`` uses
        ``(model, tokenizer, is_vlm, caps, speculative_decoder)``. Whisper has
        no tokenizer / chat template / speculative decoder — the transcription
        path drives ``mlx_whisper.transcribe()`` directly.

        ``mlx_whisper.load_models.load_model`` runs ``mx.eval(model.parameters())``,
        but ``AudioEncoder._positional_embedding`` and ``TextDecoder._mask`` are
        lazy arrays stored under underscore keys, so ``parameters()`` skips them
        (the same gap behind the scaled-RoPE ``_freqs`` crash — see
        ``_materialize_module_buffers``). Left lazy they stay bound to the load
        thread's Metal stream, and the first transcription forward — which runs
        on a *different* ``asyncio.to_thread`` pool thread once prior traffic has
        rotated the executor — aborts the process with
        ``libc++abi ... There is no Stream(gpu, N) in current thread`` (#651).
        Materialize them here, on the load thread.
        """
        import mlx.core as mx
        import mlx_whisper.load_models as whisper_loader

        model = whisper_loader.load_model(load_path, dtype=mx.float16)
        _materialize_module_buffers(model)
        return model, None, False, TemplateCaps(), None

    def _load_model_image(self, hf_path: str, image_config: Any, load_path: str):
        """Load an mflux text-to-image model (issue #723) from *load_path*.

        *load_path* is the store directory ``_load_model`` downloaded the repo
        into; mflux reads the diffusers layout from it and never downloads.
        Returns the 5-tuple shape ``_load_model`` uses
        ``(model, tokenizer, is_vlm, caps, speculative_decoder)``. Image models
        have no tokenizer / chat template / speculative decoder — the image
        path drives ``model.generate_image`` directly.
        """
        from applerum.engine import image_gen

        quantize = image_config.image_quantize if image_config is not None else None
        with _translate_mflux_import_errors(hf_path):
            model = image_gen.load_image_model(hf_path, quantize, load_path)
        _materialize_image_model(model)
        return model, None, False, TemplateCaps(), None

    def _load_model_tts(self, hf_path: str, load_path: str):
        """Load a TTS model (Kokoro) via mlx-audio (issue #367).

        Returns the 5-tuple shape ``_load_model`` uses
        ``(model, tokenizer, is_vlm, caps, speculative_decoder)``. TTS has no
        tokenizer / chat template / speculative decoder — the speech path
        drives ``model.generate`` directly.
        """
        from pathlib import Path

        try:
            import mlx_audio.tts.utils as tts_utils  # type: ignore[import-not-found]
        except ImportError as exc:
            # ValueError -> HTTP 400 on /v1/audio/speech (the router's
            # primed-first-chunk error path), instead of an opaque 500.
            raise ValueError(
                f"Model '{hf_path}' is a TTS model, but the TTS dependencies "
                "are not installed. Install with: uv sync --extra audio "
                "(issue #469)."
            ) from exc

        model = tts_utils.load_model(Path(load_path))
        # Kokoro carries no lazy underscore buffers, but the loader is generic
        # over all mlx-audio TTS models — several (fish, spark, indextts, ...)
        # stash lazy ``_cos``/``_sin``/``_pe``/``_inv_freq`` buffers under
        # underscore keys that ``mx.eval(model.parameters())`` skips. Materialize
        # them on the load thread so a cross-thread speech forward can't abort
        # the process (same class as the whisper #651 crash).
        _materialize_module_buffers(model)
        return model, None, False, TemplateCaps(), None

    @staticmethod
    def _maybe_quantize_model(
        model: Any,
        is_vlm: bool,
        weight_quant_str: str | None,
        hf_path: str,
    ) -> None:
        """Apply HQQ weight quantization to the model if configured.

        For VLM models, quantizes the language model portion only.
        The vision component is left untouched.
        """
        if not weight_quant_str:
            return
        from applerum.engine.hqq.quantize import HQQConfig, quantize_model

        cfg = HQQConfig.from_string(weight_quant_str)
        if cfg is None:
            return

        if is_vlm:
            if hasattr(model, "language_model"):
                target = model.language_model
            else:
                logger.warning(
                    "weight_quant=%s configured for VLM %s but model has no "
                    "language_model attribute; quantizing the full model",
                    weight_quant_str,
                    hf_path,
                )
                target = model
        else:
            target = model

        logger.info(
            "Applying HQQ weight quantization (%d-bit, group_size=%d) to %s",
            cfg.bits,
            cfg.group_size,
            hf_path,
        )
        # quantize_model evals each HQQLinear's (underscore-keyed, so
        # parameters()-invisible) buffers as it builds them (#757).
        quantize_model(target, cfg)
        mx.eval(target.parameters())

    def _manifest_name_for(self, hf_path: str) -> str:
        """The registry short name serving *hf_path*, for a backfilled
        manifest; falls back to the hf_path itself. Loop thread only."""
        for short_name, mc in self.registry.list_models().items():
            if mc.hf_path == hf_path:
                return short_name
        return self.registry.normalize_name(hf_path)

    def _load_model_and_shard(
        self,
        hf_path: str,
        model_exp: Any = None,
        spec_config: SpeculativeConfig | None = None,
        flash_config: ResolvedFlashConfig | None = None,
        flash_moe_config: FlashMoeConfig | None = None,
        weight_quant_str: str | None = None,
        image_config: Any = None,
        manifest_name: str | None = None,
        moe_gate_up_fusion: bool | None = None,
        text_only: bool = False,
    ) -> tuple[Any, Any, bool, TemplateCaps, bool, Any]:
        """Load a model and optionally shard it for distributed inference.

        *model_exp* is the resolved ExperimentalSettings for this model
        (global defaults merged with per-model overrides).

        *spec_config* is the resolved speculative config tuple
        ``(enabled, draft_model, num_tokens)``.

        *flash_config* is the resolved Flash primary-knob config.

        *weight_quant_str* is the resolved weight quantization string
        (e.g. ``"hqq:4"``). ``None`` means no weight quantization.

        Returns (model, tokenizer, is_vlm, caps, is_distributed, speculative_decoder).
        """
        model, tokenizer, is_vlm, caps, speculative_decoder = self._load_model(
            hf_path,
            model_exp=model_exp,
            spec_config=spec_config,
            flash_config=flash_config,
            flash_moe_config=flash_moe_config,
            weight_quant_str=weight_quant_str,
            image_config=image_config,
            manifest_name=manifest_name,
            moe_gate_up_fusion=moe_gate_up_fusion,
            text_only=text_only,
        )
        is_distributed = False

        if self._distributed_group is not None:
            if is_vlm:
                del model, tokenizer
                self._flush_metal_sync()
                raise ValueError(
                    f"VLM models are not supported in distributed mode. "
                    f"Model {hf_path} is a vision-language model which cannot "
                    f"be sharded correctly across workers."
                )

            if self._distributed_strategy == "pipeline":
                from applerum.engine.pipeline import apply_pipeline

                try:
                    apply_pipeline(
                        model,
                        self._distributed_group,
                        layer_counts=self._distributed_layer_counts,
                    )
                except ValueError:
                    del model, tokenizer
                    self._flush_metal_sync()
                    raise
                # Materialize parameters — pipeline nullified unowned layers
                # so only owned weights are evaluated (no cross-rank ops).
                mx.eval(model.parameters())
                is_distributed = True
                logger.info(
                    "Model %s pipeline-sharded for distributed inference", hf_path
                )
            elif self._distributed_strategy == "tensor":
                if not hasattr(model, "shard"):
                    del model, tokenizer
                    self._flush_metal_sync()
                    raise ValueError(
                        f"Model {hf_path} does not support distributed inference "
                        f"(no shard() method). Supported architectures include: "
                        f"llama, qwen2, qwen3, deepseek_v2, deepseek_v3, etc."
                    )
                model.shard(self._distributed_group)
                # Materialize all lazy weight slices BEFORE any forward pass.
                # model.shard() creates lazy array slices; if they're first
                # evaluated during inference (with all_sum), the combined Metal
                # command buffer can exceed the ~10s GPU timeout for large
                # models (32B+).  Evaluating here is purely local (no all_sum).
                mx.eval(model.parameters())
                is_distributed = True
                logger.info("Model %s sharded for distributed inference", hf_path)
            else:
                del model, tokenizer
                self._flush_metal_sync()
                raise AssertionError(
                    "unreachable: distributed_strategy is Literal['tensor']; "
                    "pydantic rejects any other value at config parse"
                )

        return model, tokenizer, is_vlm, caps, is_distributed, speculative_decoder

    async def _expire_stale(self):
        """Unload models whose keep-alive has expired (active_refs == 0)."""
        # Same check-then-pop hazard as unload(): only safe on the loop (#463).
        assert_loop_thread("ModelManager._expire_stale")
        now = time.time()
        # Pop expired entries under the lock, then close them after releasing
        # it. _close_loaded_model calls executor.shutdown(wait=True) which
        # blocks the event loop until the pool drains; holding self._lock
        # during that would stall every concurrent ensure_loaded() caller.
        # Models with active_refs > 0 are skipped — they are currently
        # serving requests. Even if a model slips through with
        # active_refs == 0 between ensure_loaded() and _inference_ref(),
        # the caller still holds a Python reference, so the model/
        # tokenizer stay alive; only the _loaded dict entry is removed.
        async with self._lock:
            expired_lms: list[LoadedModel] = []
            for name, lm in list(self._loaded.items()):
                if (
                    lm.expires_at is not None
                    and lm.expires_at <= now
                    and lm.active_refs == 0
                    # A base pinned by loaded adapters must outlive them (#362).
                    and lm._adapter_child_refs == 0
                ):
                    logger.info("Unloading expired model %s", name)
                    # Detach before popping and reuse the loop variable: a new
                    # local here would outlive the loop and keep the model alive
                    # past the gc.collect() below (TestExpiryChecker guards this).
                    self._detach_adapter_locked(lm)
                    expired_lms.append(self._loaded.pop(name))

        # Close outside the lock AND off the event loop thread.
        # ``_close_loaded_model`` calls ``executor.shutdown(wait=True)`` on
        # the prefetcher (16 threads) and weight store (32 threads); that
        # join is synchronous, so running it on the event loop would stall
        # every concurrent coroutine until the pools drained. ``to_thread``
        # offloads the join. Per-model isolation: one failing close() must
        # not skip the remaining expired models — _close_loaded_model
        # already logs per-resource, so callers absorb silently.
        # Pop from the list so no live reference (including the loop
        # variable) survives into the gc.collect() below — otherwise the
        # Metal buffers attached to the LoadedModel can't be reclaimed and
        # mx.clear_cache() runs against nothing. Same reason
        # _evict_lru_if_needed calls ``del evicted``.
        flush = bool(expired_lms) and not self._pending_cleanups
        while expired_lms:
            lm = expired_lms.pop()
            try:
                await asyncio.to_thread(self._close_loaded_model, lm)
            except ExceptionGroup:
                pass  # already logged per-resource inside _close_loaded_model
            del lm

        # Flush Metal allocator cache so freed buffers don't inflate the
        # next ensure_loaded() memory check. Mirrors _evict_lru_if_needed.
        # Skip when any deferred cleanup is pending — a background thread
        # for a different model may still be allocating Metal memory.
        if flush:
            await self._flush_metal()

    async def _check_expiry_loop(self):
        while True:
            await asyncio.sleep(30)
            # Guard the while True: any unhandled exception here would
            # permanently kill the background expiry task and leak models
            # indefinitely. Per-model errors are already absorbed inside
            # ``_expire_stale``; this catch is a belt-and-braces for the
            # surrounding async machinery (CancelledError still propagates).
            try:
                await self._expire_stale()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Expiry check failed")
