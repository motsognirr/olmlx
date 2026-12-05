import asyncio
import json
import logging
import re
import shutil
import threading
from collections.abc import AsyncGenerator
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from applerum.config import settings
from applerum.engine.awq_gptq_converter import (
    convert_to_mlx,
    converting_marker,
    detect_format,
)
from applerum.engine.registry import KnownDraft, ModelConfig, ModelRegistry
from applerum.models.manifest import ModelManifest

logger = logging.getLogger(__name__)


def _safe_dir_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", name)


def _strip_ollama_tag(hf_path: str) -> str:
    """Strip Ollama-style tag from HF path.

    Transforms "owner/repo:tag" → "owner/repo". Tags with "/" in them fail
    HF validation because they exceed reasonable length and contain special chars.
    Returns the original path if no single-slash tag is present.
    """
    if ":" not in hf_path:
        return hf_path
    base, _, tag = hf_path.partition(":")
    if "/" in base and base.count("/") == 1:
        return base
    return hf_path


def _estimate_param_count(cfg: dict) -> int | None:
    """Estimate a model's total parameter count from its ``config.json``.

    The previous heuristic (``hidden**2 * num_layers * 4``) omitted the
    embedding/LM-head matrix (huge for ~152k-vocab tokenizers) and assumed a
    fixed MLP width, undercounting real models by 4-6x (issue #642). This sums
    the actual weight matrices instead:

    * embeddings (``vocab * hidden``), counted twice when the LM head is untied,
    * per-layer GQA attention (q/k/v/o projections, KV width scaled by the
      key-value head ratio),
    * per-layer MLP — the routed experts for MoE configs (which dominate the
      total, e.g. Qwen3-235B-A22B), else a gated (SwiGLU) dense MLP.

    Newer VLM/hybrid configs nest the LM dims under ``text_config``; values are
    read from the top level first, then ``text_config``. Returns ``None`` when
    the two load-bearing dims (``hidden_size``/``num_hidden_layers``) are
    missing. The estimate targets the right order of magnitude (real Ollama
    reports total params for GGUF), not exactness — GDN/linear-attention layers
    and non-gated MLPs introduce small errors that experts/embeddings dwarf.
    """
    text_cfg = cfg.get("text_config")
    text_cfg = text_cfg if isinstance(text_cfg, dict) else {}

    def get(key, default=None):
        val = cfg.get(key)
        if val is None:
            val = text_cfg.get(key)
        return default if val is None else val

    hidden = get("hidden_size", 0)
    layers = get("num_hidden_layers", 0)
    if not hidden or not layers:
        return None

    vocab = get("vocab_size", 0)
    n_heads = get("num_attention_heads", 0) or 0
    n_kv_heads = get("num_key_value_heads", n_heads) or n_heads
    head_dim = get("head_dim") or (hidden // n_heads if n_heads else 0)

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    attn = hidden * q_dim + 2 * hidden * kv_dim + q_dim * hidden

    n_experts = get("num_experts") or get("n_routed_experts") or 0
    # Inkling 2 gives its expert width as plain ``intermediate_size``.
    moe_inter = get("moe_intermediate_size") or (
        get("intermediate_size", 0) if n_experts else 0
    )
    if n_experts and moe_inter:
        # Gated experts (gate + up + down) plus the router gate.
        mlp = n_experts * 3 * hidden * moe_inter + hidden * n_experts
        shared_inter = get("shared_expert_intermediate_size") or 0
        if shared_inter:
            # ``get(..., 1)`` (not ``... or 1``) so an explicit
            # ``n_shared_experts: 0`` is honored rather than treated as
            # missing and forced to one shared expert.
            n_shared = get("n_shared_experts", 1)
            mlp += n_shared * 3 * hidden * shared_inter
    else:
        inter = get("intermediate_size", 0) or 0
        mlp = 3 * hidden * inter  # gated (SwiGLU) dense MLP

    tie = get("tie_word_embeddings", True)
    embeddings = vocab * hidden * (1 if tie else 2)
    return embeddings + layers * (attn + mlp)


#: Top-level files that mark a complete model directory. Transformers / MLX
#: checkpoints carry ``config.json``; diffusers pipelines (mflux image models,
#: #723) carry ``model_index.json`` instead, with per-component configs under
#: ``transformer/``, ``vae/``, ``text_encoder/`` ...
_MODEL_MARKER_FILES: tuple[str, ...] = ("config.json", "model_index.json")


def _has_model_marker(model_dir: Path) -> bool:
    """True when *model_dir* holds a model's top-level marker file."""
    return any((model_dir / name).exists() for name in _MODEL_MARKER_FILES)


def _edge0_needs_conversion(model_dir: Path) -> bool:
    """True for an Edge0 latent pack with no (current) in-place conversion.

    Edge0 packs ship raw expert/trunk files instead of an MLX checkpoint;
    ``applerum.engine.edge0.convert`` writes the ``config.json``, trunk
    safetensors and Flash-MoE files next to them.
    """
    from applerum.engine.edge0.convert import is_converted
    from applerum.engine.edge0.pack import is_edge0_pack

    return is_edge0_pack(model_dir) and not is_converted(
        model_dir, projection_bits=settings.edge0_projection_bits
    )


def _convert_edge0_pack_if_needed(model_dir: Path) -> None:
    if _edge0_needs_conversion(model_dir):
        from applerum.engine.edge0 import convert

        logger.info("Converting Edge0 pack in %s for MLX", model_dir)
        convert.convert_pack(model_dir, projection_bits=settings.edge0_projection_bits)


#: Version of the metadata derivation in :func:`_extract_metadata` /
#: :func:`_estimate_param_count`, stamped into every written manifest. BUMP
#: THIS whenever the family / parameter_size / quantization_level derivation
#: changes, or existing manifest.json files keep the old values forever (#702).
_ESTIMATOR_VERSION = 2


def _extract_metadata(model_dir: Path, cfg: dict | None = None) -> dict:
    """Extract model metadata from config.json if available.

    *cfg* is an already-parsed ``config.json`` (skips re-reading it).
    """
    config_path = model_dir / "config.json"
    meta = {"family": "", "parameter_size": "", "quantization_level": ""}
    if (
        cfg is None
        and not config_path.exists()
        and (model_dir / "model_index.json").exists()
    ):
        meta["family"] = "image"  # diffusers pipeline (#723)
        return meta
    if cfg is not None or config_path.exists():
        try:
            if cfg is None:
                with open(config_path) as f:
                    cfg = json.load(f)
            meta["family"] = cfg.get("model_type", "")
            params = _estimate_param_count(cfg)
            if params:
                if params >= 1e9:
                    meta["parameter_size"] = f"{params / 1e9:.1f}B"
                else:
                    meta["parameter_size"] = f"{params / 1e6:.0f}M"
        except Exception:
            pass
    # Check for quantization — GPTQ models use a separate file
    quant_config = model_dir / "quantize_config.json"
    if quant_config.exists():
        try:
            with open(quant_config) as f:
                qcfg = json.load(f)
            meta["quantization_level"] = qcfg.get("bits", "")
            if meta["quantization_level"]:
                meta["quantization_level"] = f"{meta['quantization_level']}-bit"
        except Exception:
            pass
    # Also check config.json for MLX quantization info (reuse already-loaded cfg)
    q = cfg.get("quantization") if isinstance(cfg, dict) else None
    if isinstance(q, dict):
        bits = q.get("bits", "")
        if bits:
            meta["quantization_level"] = f"{bits}-bit"
    return meta


def _converted_path(models_dir: Path, hf_path: str) -> Path:
    """Return the canonical directory for the MLX-converted form of *hf_path*.

    The ``@`` separator can never appear in a raw download directory name
    (``_safe_dir_name`` maps it to ``_``), so this path cannot collide with the
    download directory of any real HF repo — including one literally named
    ``owner/model@mlx`` or ``owner/model-mlx-converted``.
    """
    return models_dir / (_safe_dir_name(hf_path) + "@mlx")


def _is_valid_mlx_dir(path: Path) -> bool:
    """True when *path* is a complete, ready-to-load MLX model directory."""
    return (
        path.exists()
        and (path / "config.json").exists()
        and not converting_marker(path).exists()
    )


def _dir_size(path: Path) -> int:
    # Count each inode once: hard-linked views (e.g. the qwen4_exp
    # external-PLE view) share the checkpoint's bytes on disk.
    total = 0
    seen: set[tuple[int, int]] = set()
    for f in path.rglob("*"):
        if f.is_file():
            st = f.stat()
            # st_ino == 0: the filesystem has no real inodes (some FUSE /
            # network mounts) — count every file rather than collapsing them.
            if st.st_ino:
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += st.st_size
    return total


def _derive_manifest(local_dir: Path, name: str, hf_path: str) -> ModelManifest:
    """Dynamically build a ModelManifest from on-disk files.

    Reads ``config.json`` and ``quantize_config.json`` for metadata,
    computes directory size, and generates a digest.  Used as a fallback
    when ``manifest.json`` is missing (e.g. models downloaded via mlx-lm
    rather than ``/api/pull``).

    When *local_dir* does not exist on disk, returns a manifest with
    size=0 and an empty modified_at.
    """
    meta = _extract_metadata(local_dir)
    size = _dir_size(local_dir) if local_dir.exists() else 0
    modified_at = ""
    if local_dir.exists():
        try:
            modified_at = datetime.fromtimestamp(
                local_dir.stat().st_mtime, tz=timezone.utc
            ).isoformat()
        except OSError:
            pass
    return ModelManifest(
        name=name,
        hf_path=hf_path,
        size=size,
        modified_at=modified_at,
        digest=ModelManifest.compute_digest(name),
        format="mlx",
        family=meta["family"],
        parameter_size=meta["parameter_size"],
        quantization_level=meta["quantization_level"],
        estimator_version=_ESTIMATOR_VERSION,
    )


def _refresh_if_stale(
    manifest: ModelManifest, model_dir: Path, manifest_path: Path
) -> ModelManifest:
    """Re-derive the estimator-owned fields of a manifest written by an older
    :data:`_ESTIMATOR_VERSION` (#702).

    Only ``family`` / ``parameter_size`` / ``quantization_level`` are
    recomputed — a ``config.json`` read — so this stays cheap on the
    ``/api/tags`` polling path; ``size`` / ``digest`` / ``modified_at`` are kept
    (recomputing ``size`` would walk the whole directory). A directory with no
    model marker to derive from is left as-is rather than blanked, as is one
    whose ``config.json`` does not parse to a mapping (it may be mid-rewrite)
    — without a
    version stamp, so a later read retries. A field the estimator cannot
    derive (empty result) keeps its stored value. Persisting the refresh is
    best-effort: a failed save still returns the fresh values.
    """
    if manifest.estimator_version >= _ESTIMATOR_VERSION:
        return manifest
    if not _has_model_marker(model_dir):
        return manifest
    config_path = model_dir / "config.json"
    cfg = None
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text())
        except Exception:
            return manifest
        if not isinstance(cfg, dict):
            return manifest
    # _extract_metadata swallows its own errors today; the guard keeps a
    # future regression there from failing /api/tags and /api/show.
    try:
        meta = _extract_metadata(model_dir, cfg=cfg)
    except Exception:
        logger.debug("Failed to re-derive manifest metadata: %s", model_dir)
        return manifest
    refreshed = replace(
        manifest,
        family=meta["family"] or manifest.family,
        parameter_size=meta["parameter_size"] or manifest.parameter_size,
        quantization_level=meta["quantization_level"] or manifest.quantization_level,
        estimator_version=_ESTIMATOR_VERSION,
    )
    try:
        refreshed.save(manifest_path)
    except Exception:
        logger.debug("Failed to save refreshed manifest: %s", manifest_path)
    return refreshed


class ModelStore:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self.models_dir = settings.models_dir
        self._download_locks: dict[str, threading.Lock] = {}
        self._locks_lock = threading.Lock()
        self._pull_locks: dict[str, asyncio.Lock] = {}

    def local_path(self, hf_path: str) -> Path:
        """Return the local directory for a HF repo ID."""
        return self.models_dir / _safe_dir_name(hf_path)

    def model_dir(self, hf_path: str) -> Path:
        """The directory a model is actually served from.

        The MLX-converted directory when an AWQ/GPTQ pull produced one (its
        raw download may have been removed — ``awq_gptq_remove_source``), else
        the download directory. Readers of a model's files and of artifacts
        written next to them (``flash/``, ``spectral/``, ...) must use this
        rather than :meth:`local_path`, which is always the raw download
        location (#760).
        """
        converted = _converted_path(self.models_dir, hf_path)
        if _is_valid_mlx_dir(converted):
            return converted
        return self.local_path(hf_path)

    def adapter_local_path(self, hf_path: str) -> Path:
        """Return the local directory for a LoRA adapter repo ID (issue #362).

        Adapters live under a dedicated ``adapters/`` subtree so they never
        collide with a base model that happens to share the same repo id, and
        so ``list_local`` (which scans ``models_dir`` top-level) doesn't treat
        them as base models.
        """
        return self.models_dir / "adapters" / _safe_dir_name(hf_path)

    def is_adapter_downloaded(self, hf_path: str) -> bool:
        """True when the adapter's ``adapter_config.json`` is present locally."""
        local = self.adapter_local_path(hf_path)
        return (local / "adapter_config.json").exists() and not (
            local / ".downloading"
        ).exists()

    def is_downloaded(self, hf_path: str) -> bool:
        """Check if a model is already downloaded locally."""
        local = self.local_path(hf_path)
        return _has_model_marker(local) and not (local / ".downloading").exists()

    def _resolve_model_dir(self, name: str) -> tuple[Path, bool] | None:
        """Resolve a model name to its local directory.

        Returns ``(path, has_manifest)`` where *has_manifest* is ``True``
        when a ``manifest.json`` exists, ``False`` when only ``config.json``
        was found (model is downloaded but no manifest was written yet).

        Returns ``None`` when the model cannot be found at all.
        """
        resolved = self.registry.resolve(name)
        hf_path = resolved.hf_path if resolved is not None else None
        if hf_path is not None:
            hf_path = _strip_ollama_tag(hf_path)
            # An AWQ/GPTQ model may have been converted to a sibling directory
            # (and its raw download removed), so check the converted path before
            # the raw one — otherwise delete()/show() can't find it by name.
            converted = _converted_path(self.models_dir, hf_path)
            if (converted / "manifest.json").exists():
                return (converted, True)
            if _is_valid_mlx_dir(converted):
                return (converted, False)
            d = self.local_path(hf_path)
            if (d / "manifest.json").exists():
                return (d, True)
            if _has_model_marker(d):
                return (d, False)
        # Fall back to old name-based directories
        normalized = self.registry.normalize_name(name)
        for candidate in [_safe_dir_name(normalized), _safe_dir_name(name)]:
            d = self.models_dir / candidate
            if (d / "manifest.json").exists():
                return (d, True)
            if _has_model_marker(d):
                return (d, False)
        return None

    def _pull_complete(self, hf_path: str) -> bool:
        """True when no (further) pull work is needed for *hf_path*.

        Either a valid converted MLX artifact exists, or the model is already
        downloaded AND needs no conversion. A downloaded-but-unconverted
        AWQ/GPTQ model (e.g. a prior conversion failed) returns False so the
        conversion is retried rather than reported as already complete.
        """
        if _is_valid_mlx_dir(_converted_path(self.models_dir, hf_path)):
            return True
        if self.is_downloaded(hf_path):
            return detect_format(self.local_path(hf_path)) is None
        return False

    def _pull_lock(self, hf_path: str) -> asyncio.Lock:
        """Return a per-path async lock, creating one if needed."""
        return self._pull_locks.setdefault(hf_path, asyncio.Lock())

    def _download_lock(self, hf_path: str) -> threading.Lock:
        """Return a per-path lock, creating one if needed."""
        with self._locks_lock:
            if hf_path not in self._download_locks:
                self._download_locks[hf_path] = threading.Lock()
            return self._download_locks[hf_path]

    def ensure_downloaded(self, hf_path: str) -> Path:
        """Download a model if not already present. Returns the local directory.

        Checks the converted directory first: if a prior pull already
        converted this model to MLX format, return that immediately without
        triggering a new download.

        Uses a .downloading marker to track incomplete downloads.
        Partial directories are kept on failure so snapshot_download can resume.
        Thread-safe: concurrent calls for the same hf_path are serialized.
        """
        converted_dir = _converted_path(self.models_dir, hf_path)
        if _is_valid_mlx_dir(converted_dir):
            return converted_dir

        local_dir = self.local_path(hf_path)
        if self.is_downloaded(hf_path) and not _edge0_needs_conversion(local_dir):
            return local_dir

        with self._download_lock(hf_path):
            # Re-check after acquiring lock — another thread may have
            # completed the download while we waited.
            if self.is_downloaded(hf_path):
                # Only reachable for a pack converted by an older converter.
                _convert_edge0_pack_if_needed(local_dir)
                return local_dir

            from huggingface_hub import snapshot_download

            local_dir.mkdir(parents=True, exist_ok=True)
            marker = local_dir / ".downloading"
            # Let touch() propagate on failure — without the marker we can't
            # safely track download state, so failing fast is correct.
            marker.touch()
            # Don't rmtree on failure: partial dir lets snapshot_download
            # resume on retry.  The .downloading marker keeps is_downloaded()
            # safe either way.
            snapshot_download(repo_id=hf_path, local_dir=str(local_dir))
            # An Edge0 pack is not an MLX checkpoint: convert it in place.
            # This writes the config.json the marker check below looks for,
            # and a failure leaves .downloading set so the model is never
            # listed half-converted.
            _convert_edge0_pack_if_needed(local_dir)
            # huggingface_hub silently no-ops on a 404 (logs a warning and
            # returns the empty local_dir), so "didn't raise" is not proof of
            # success (#695). Verify the download actually produced model
            # files BEFORE clearing the marker — is_downloaded() must stay
            # False so the empty dir is never surfaced by list_local()/show().
            if not _has_model_marker(local_dir):
                raise FileNotFoundError(
                    f"Download of '{hf_path}' produced no model files "
                    "(no config.json / model_index.json) — the repo may not "
                    "exist or the download failed"
                )
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                # Rename so is_downloaded() isn't permanently poisoned —
                # without this, every future call would re-enter the download
                # path and hit snapshot_download (a network round-trip).
                try:
                    marker.rename(marker.with_name(".downloading.failed"))
                except OSError:
                    pass
                logger.error(
                    "Failed to remove .downloading marker %s; renamed to .downloading.failed"
                    " if possible — model may need manual cleanup",
                    marker,
                )
            return local_dir

    def ensure_adapter_downloaded(self, hf_path: str) -> Path:
        """Download a LoRA adapter if not present. Returns its local directory.

        Mirrors :meth:`ensure_downloaded` but targets the ``adapters/`` subtree
        and performs no AWQ/GPTQ conversion (adapters are small delta weights).
        Thread-safe: concurrent calls for the same adapter are serialized.
        """
        local_dir = self.adapter_local_path(hf_path)
        if self.is_adapter_downloaded(hf_path):
            return local_dir

        with self._download_lock("adapter:" + hf_path):
            if self.is_adapter_downloaded(hf_path):
                return local_dir

            from huggingface_hub import snapshot_download

            local_dir.mkdir(parents=True, exist_ok=True)
            marker = local_dir / ".downloading"
            marker.touch()
            snapshot_download(repo_id=hf_path, local_dir=str(local_dir))
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                try:
                    marker.rename(marker.with_name(".downloading.failed"))
                except OSError:
                    pass
                logger.error(
                    "Failed to remove .downloading marker %s; renamed to "
                    ".downloading.failed if possible — adapter may need manual cleanup",
                    marker,
                )
            return local_dir

    async def pull_adapter(self, name: str) -> AsyncGenerator[dict, None]:
        """Pull a registered LoRA adapter, yielding progress dicts (issue #362).

        The adapter must already be declared in the ``adapters`` section of
        ``models.json`` (so its base and HF repo are known). Downloads the
        adapter weights into the ``adapters/`` subtree.
        """
        cfg = self.registry.resolve_adapter(name)
        if cfg is None:
            raise ValueError(f"Adapter '{name}' not found in config")

        hf_path = cfg.hf_path
        if self.is_adapter_downloaded(hf_path):
            yield {"status": "pulling manifest"}
            yield {"status": "already downloaded"}
            yield {"status": "success"}
            return

        async with self._pull_lock("adapter:" + hf_path):
            if self.is_adapter_downloaded(hf_path):
                yield {"status": "pulling manifest"}
                yield {"status": "already downloaded"}
                yield {"status": "success"}
                return
            yield {"status": "pulling manifest"}
            yield {"status": f"downloading adapter {hf_path}"}
            await asyncio.to_thread(self.ensure_adapter_downloaded, hf_path)
            yield {"status": "verifying"}
            yield {"status": "success"}

    async def pull(self, name: str) -> AsyncGenerator[dict, None]:
        """Pull a model from HuggingFace, yielding progress dicts.

        If the downloaded model is detected as AWQ or GPTQ, it is
        automatically re-quantised to MLX int4 (configurable via
        APPLERUM_AWQ_GPTQ_CONVERT_BITS / APPLERUM_AWQ_GPTQ_CONVERT_GROUP_SIZE).
        The converted artifact lands in a sibling directory and the original
        is removed when APPLERUM_AWQ_GPTQ_REMOVE_SOURCE=true (default).

        ``base:adapter`` names dispatch to :meth:`pull_adapter` (issue #362).
        """
        if self.registry.is_adapter(name):
            async for event in self.pull_adapter(name):
                yield event
            return

        resolved = self.registry.resolve(name)
        if resolved is not None and resolved.is_image is True:
            # Same exact-match variant guard the load path runs, BEFORE the
            # download: a declared image entry pointing at an unsupported repo
            # must not pull tens of GB only to fail at load (#723).
            from applerum.engine import image_gen

            image_hf_path = _strip_ollama_tag(resolved.hf_path)

            def _check_variant() -> None:
                with image_gen.translate_mflux_errors(image_hf_path):
                    image_gen.resolve_image_variant(image_hf_path)

            # Off the event loop: the first call imports mflux (torch,
            # opencv, ...), seconds of blocking the whole server otherwise.
            await asyncio.to_thread(_check_variant)
        hf_path = resolved.hf_path if resolved is not None else None
        if hf_path is None:
            if "/" in name:
                hf_path = name
            else:
                raise ValueError(f"Model '{name}' not found in config")

        # Strip Ollama-style tag before passing to HF.
        hf_path = _strip_ollama_tag(hf_path)

        converted_dir = _converted_path(self.models_dir, hf_path)

        # Fast path: skip lock if the model is fully ready (downloaded with no
        # conversion needed, or already converted). A downloaded-but-unconverted
        # AWQ/GPTQ model is NOT complete — fall through so conversion is retried.
        if self._pull_complete(hf_path):
            yield {"status": "pulling manifest"}
            yield {"status": "already downloaded"}
            yield {"status": "success"}
            if "/" not in name:
                self.registry.add_mapping(name, hf_path)
            return

        async with self._pull_lock(hf_path):
            # Re-check after acquiring lock — another coroutine may have
            # completed the download (or conversion) while we waited.
            converted_dir = _converted_path(self.models_dir, hf_path)
            if self._pull_complete(hf_path):
                yield {"status": "pulling manifest"}
                yield {"status": "already downloaded"}
                yield {"status": "success"}
                if "/" not in name:
                    self.registry.add_mapping(name, hf_path)
                return

            yield {"status": "pulling manifest"}
            yield {"status": f"downloading {hf_path}"}

            # ensure_downloaded acquires its own threading.Lock for the same
            # hf_path — that lock serializes the sync download path used by
            # ModelManager._load_model().  The asyncio lock here serializes the
            # async pull path (is_downloaded check → download → manifest write).
            raw_local_dir = await asyncio.to_thread(self.ensure_downloaded, hf_path)
            local_dir = raw_local_dir

            fmt = detect_format(raw_local_dir)
            if fmt:
                yield {"status": f"converting {fmt} → mlx"}
                await asyncio.to_thread(
                    convert_to_mlx,
                    raw_local_dir,
                    converted_dir,
                    settings.awq_gptq_convert_bits,
                    settings.awq_gptq_convert_group_size,
                )
                local_dir = converted_dir
                if settings.awq_gptq_remove_source:
                    await asyncio.to_thread(shutil.rmtree, raw_local_dir)

            yield {"status": "verifying"}

            # Write manifest — after conversion, local_dir is the MLX artifact
            # and _extract_metadata reads its config.json for quant info.
            meta = _extract_metadata(local_dir)
            size = _dir_size(local_dir)
            normalized = self.registry.normalize_name(name)
            manifest = ModelManifest(
                name=normalized,
                hf_path=hf_path,
                size=size,
                modified_at=datetime.now(timezone.utc).isoformat(),
                digest=ModelManifest.compute_digest(normalized),
                format="mlx",
                family=meta["family"],
                parameter_size=meta["parameter_size"],
                quantization_level=meta["quantization_level"],
                estimator_version=_ESTIMATOR_VERSION,
            )
            manifest.save(local_dir / "manifest.json")

            # Auto-register in models.json
            if "/" not in name:
                self.registry.add_mapping(name, hf_path)

            yield {"status": "success"}

    def register_speculative_draft(
        self, name: str, hf_path: str, draft: KnownDraft
    ) -> None:
        """Persist a curated speculative draft onto the target's models.json
        entry (#514).

        Writes ``speculative=True`` plus the draft's strategy / repo / block
        size, preserving any existing per-model config on the entry. Like the
        auto-registration in :meth:`pull`, this mutates the registry and must
        run on the event-loop thread.
        """
        existing = self.registry.resolve(name)
        base = existing if existing is not None else ModelConfig(hf_path=hf_path)
        mc = replace(
            base,
            hf_path=hf_path,
            speculative=True,
            speculative_strategy=draft.strategy,
            speculative_draft_model=draft.draft_repo,
            speculative_tokens=draft.block_size,
        )
        self.registry.add_mapping(name, hf_path, model_config=mc)

    def list_local(self) -> list[ModelManifest]:
        """List all locally stored models, deriving manifests for directories that lack one."""
        models = []
        if not self.models_dir.exists():
            return models
        # Build a reverse map: safe_dir_name → (short_name, hf_path) from the
        # registry so we can match unknown model directories to their Ollama name.
        dir_to_info: dict[str, tuple[str, str]] = {}
        for short_name, cfg in self.registry.list_models().items():
            safe = _safe_dir_name(cfg.hf_path)
            if safe not in dir_to_info:
                dir_to_info[safe] = (short_name, cfg.hf_path)
        for d in self.models_dir.iterdir():
            if d.is_dir():
                manifest_path = d / "manifest.json"
                if manifest_path.exists():
                    try:
                        loaded = ModelManifest.load(manifest_path)
                    except Exception:
                        logger.warning("Failed to load manifest: %s", manifest_path)
                    else:
                        models.append(_refresh_if_stale(loaded, d, manifest_path))
                        continue
                # No valid manifest — try to derive one from the model files
                if _has_model_marker(d):
                    manifest: ModelManifest | None = None
                    try:
                        info = dir_to_info.get(d.name)
                        if info is not None:
                            short_name, hf_path = info
                        else:
                            # Unknown model — reverse the safe_dir_name heuristic
                            hf_path = (
                                d.name.replace("_", "/", 1) if "_" in d.name else d.name
                            )
                            short_name = hf_path
                        manifest = _derive_manifest(d, short_name, hf_path)
                        manifest.save(manifest_path)
                    except Exception:
                        logger.debug("Failed to derive manifest for %s", d)
                    # Include the model even if save failed (disk full, etc.)
                    if manifest is not None:
                        models.append(manifest)
        return models

    def read_manifest(self, local_dir: Path) -> ModelManifest | None:
        """Load ``<local_dir>/manifest.json``, applying the #702 stale-estimator
        refresh, or ``None`` when it is missing or unreadable. Never raises.

        The single reader for callers outside :meth:`list_local` / :meth:`show`
        (``/api/ps``, the load-time size lookup) so none of them can bypass
        :func:`_refresh_if_stale` (#741). Does disk I/O (and possibly a
        manifest rewrite): call it via ``asyncio.to_thread`` on async paths.
        """
        manifest_path = local_dir / "manifest.json"
        try:
            manifest = ModelManifest.load(manifest_path)
        except FileNotFoundError:
            return None
        except Exception:
            logger.debug("Failed to load manifest: %s", manifest_path)
            return None
        # Never raise: /api/ps (polled) and the load path previously swallowed
        # every manifest error. _refresh_if_stale guards its parsing, but a
        # filesystem error (e.g. PermissionError from a marker stat) can still
        # escape it — fall back to the stored values.
        try:
            return _refresh_if_stale(manifest, local_dir, manifest_path)
        except Exception:
            logger.debug("Failed to refresh manifest: %s", manifest_path)
            return manifest

    def show(self, name: str) -> ModelManifest | None:
        resolved = self._resolve_model_dir(name)
        if resolved is None:
            return None
        model_dir, has_manifest = resolved
        if has_manifest:
            manifest_path = model_dir / "manifest.json"
            return _refresh_if_stale(
                ModelManifest.load(manifest_path), model_dir, manifest_path
            )
        # Derive manifest on demand and backfill so subsequent calls are fast.
        normalized = self.registry.normalize_name(name)
        resolved_cfg = self.registry.resolve(name)
        hf_path = resolved_cfg.hf_path if resolved_cfg is not None else name
        manifest = _derive_manifest(model_dir, normalized, hf_path)
        manifest.save(model_dir / "manifest.json")
        return manifest

    def delete(self, name: str) -> bool:
        import shutil

        if self.registry.is_adapter(name):
            cfg = self.registry.resolve_adapter(name)
            if cfg is not None:
                adapter_dir = self.adapter_local_path(cfg.hf_path)
                if adapter_dir.exists():
                    shutil.rmtree(adapter_dir)
                    return True
            return False

        resolved = self._resolve_model_dir(name)
        if resolved is not None:
            shutil.rmtree(resolved[0])
            return True
        return False

    def has_blob(self, digest: str) -> bool:
        blobs_dir = self.models_dir / "blobs"
        return (blobs_dir / digest).exists()

    async def save_blob(self, digest: str, data: bytes):
        blobs_dir = self.models_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        blob_path = blobs_dir / digest
        await asyncio.to_thread(blob_path.write_bytes, data)
