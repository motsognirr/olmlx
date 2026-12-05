"""CLI + orchestration for the proxy-tuning data pipeline.

Usage:
    OPENAI_API_KEY=... uv run python -m applerum.proxy_tuning_pipeline.cli \
        --repo . --out data/proxy_tuning --n-per-unit 4
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from applerum.proxy_tuning_pipeline.curate import (
    cap_kind_fraction,
    dedupe_examples,
    quality_filter,
    split_train_valid,
)
from applerum.proxy_tuning_pipeline.expand import (
    DEFAULT_MODEL,
    Generator,
    OpenAIGenerator,
    expand_units_checkpointed,
    load_done_provenances,
    load_examples,
)
from applerum.proxy_tuning_pipeline.extract import extract_repo
from applerum.proxy_tuning_pipeline.schema import write_jsonl

logger = logging.getLogger(__name__)


def _parse_cap_kind(value: str) -> tuple[str, float]:
    """Parse a ``KIND=FRACTION`` CLI value into ``(kind, fraction)``."""
    try:
        kind, frac = value.split("=", 1)
        f = float(frac)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--cap-kind expects KIND=FRACTION (e.g. test=0.35), got {value!r}"
        ) from None
    if not (0.0 < f < 1.0):
        raise argparse.ArgumentTypeError(
            f"--cap-kind fraction must be in (0, 1), got {f}"
        )
    return kind, f


def _guard_checkpoint_config(
    out_dir: Path, raw_path: Path, repo_root: str | Path, n_per_unit: int
) -> None:
    """Refuse to mix a checkpoint built for a different repo/config into a run.

    Resuming ``raw.jsonl`` only makes sense for the same repo + ``n_per_unit``;
    reusing an ``--out`` across a different repo or config would silently pollute
    the dataset (aider review). Records the config in a ``raw.meta.json`` sidecar
    and refuses on mismatch. Backward-compatible: a pre-existing ``raw.jsonl``
    with no sidecar (e.g. from an in-flight run started by older code) is adopted
    with a warning so it can still be resumed.
    """
    meta_path = out_dir / "raw.meta.json"
    current = {"repo_root": str(Path(repo_root).resolve()), "n_per_unit": n_per_unit}
    if raw_path.exists() and meta_path.exists():
        prev = json.loads(meta_path.read_text())
        if prev != current:
            raise ValueError(
                f"{raw_path} was built for a different config ({prev}) than this "
                f"run ({current}). Use a fresh --out, or delete {raw_path} and "
                f"{meta_path} to start over."
            )
    elif raw_path.exists():
        logger.warning(
            "%s has no recorded config; assuming it matches this run (%s). "
            "Delete it if this is a different repo/config.",
            raw_path,
            current,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(current))


def run_pipeline(
    repo_root: str | Path,
    out_dir: str | Path,
    generator: Generator,
    n_per_unit: int,
    valid_frac: float,
    seed: int,
    limit_units: int | None = None,
    concurrency: int = 8,
    cap_kind: tuple[str, float] | None = None,
    curate_only: bool = False,
) -> dict[str, Any]:
    """Extract -> expand (checkpointed) -> curate -> write. Returns a stats dict.

    Generation is crash-safe and resumable: each unit's pairs are appended to
    ``<out_dir>/raw.jsonl`` as they complete, so an interrupted run loses nothing
    durable and re-running skips units already present. ``limit_units`` caps how
    many units are expanded (cheap smoke run); ``concurrency`` is the generator
    thread-pool size. ``cap_kind=(kind, fraction)`` downsamples an
    over-represented kind to at most ``fraction`` of the curated set.

    ``curate_only=True`` skips extraction and generation entirely and just
    re-curates the existing ``raw.jsonl`` into train/valid — for cheaply trying a
    different ``cap_kind``/``seed`` without touching (or re-extracting) the repo.
    """
    out_dir = Path(out_dir)
    raw_path = out_dir / "raw.jsonl"

    if curate_only:
        if not raw_path.exists():
            raise FileNotFoundError(
                f"--curate-only needs an existing checkpoint at {raw_path}"
            )
        n_units = len(load_done_provenances(raw_path))
    else:
        _guard_checkpoint_config(out_dir, raw_path, repo_root, n_per_unit)
        units = extract_repo(repo_root)
        logger.info("extracted %d units", len(units))
        if limit_units is not None:
            units = units[:limit_units]
            logger.info("limiting to %d units for this run", len(units))
        done = load_done_provenances(raw_path)
        if done:
            logger.info(
                "resume: %d units already in %s — skipping", len(done), raw_path
            )
        expand_units_checkpointed(
            units,
            generator,
            n_per_unit=n_per_unit,
            raw_path=raw_path,
            concurrency=concurrency,
            done=done,
        )
        n_units = len(units)

    examples = load_examples(raw_path)
    generated = len(examples)

    # Track the two drop sources separately: a large quality-drop points at the
    # generator producing short/long junk; a large dedup-drop points at the
    # generator being repetitive. They need different fixes (filters vs prompt).
    filtered = quality_filter(examples)
    deduped = dedupe_examples(filtered)
    if cap_kind is not None:
        examples = cap_kind_fraction(deduped, cap_kind[0], cap_kind[1], seed=seed)
        logger.info(
            "capped kind %r to <=%.0f%%: %d -> %d",
            cap_kind[0],
            cap_kind[1] * 100,
            len(deduped),
            len(examples),
        )
    else:
        examples = deduped
    # Deterministic order regardless of concurrent generation order, so the
    # seeded train/valid split is reproducible across runs.
    examples.sort(key=lambda e: (e.provenance, e.user))
    kept = len(examples)

    train, valid = split_train_valid(examples, valid_frac=valid_frac, seed=seed)
    write_jsonl(out_dir / "train.jsonl", (e.to_chat_row() for e in train))
    write_jsonl(out_dir / "valid.jsonl", (e.to_chat_row() for e in valid))

    stats = {
        "units": n_units,
        "generated": generated,
        "quality_dropped": generated - len(filtered),
        "dedup_dropped": len(filtered) - len(deduped),
        "cap_dropped": len(deduped) - kept,
        "kept": kept,
        "dropped": generated - kept,
        "train": len(train),
        "valid": len(valid),
    }
    logger.info("pipeline stats: %s", stats)
    if n_units and not kept:
        # Generator produced output but every pair was filtered/deduped away —
        # an empty dataset only otherwise noticed at training time.
        logger.error(
            "run_pipeline: 0 examples survived curation (generated=%d)", generated
        )
    return stats


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(
        description="Build proxy-tuning SFT data from the applerum repo."
    )
    ap.add_argument("--repo", default=".", help="repo root to mine")
    ap.add_argument(
        "--out", default="data/proxy_tuning", help="output dir for train/valid jsonl"
    )
    ap.add_argument(
        "--n-per-unit", type=int, default=4, help="pairs requested per source unit"
    )
    ap.add_argument(
        "--valid-frac", type=float, default=0.08, help="validation fraction"
    )
    ap.add_argument("--seed", type=int, default=0, help="split shuffle seed")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI generator model id")
    ap.add_argument(
        "--limit-units",
        type=int,
        default=None,
        help="cap units expanded (cheap smoke run; omit to process the whole repo)",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="generator thread-pool size (parallel API calls)",
    )
    ap.add_argument(
        "--cap-kind",
        type=_parse_cap_kind,
        default=None,
        metavar="KIND=FRACTION",
        help="downsample an over-represented kind, e.g. test=0.35",
    )
    ap.add_argument(
        "--curate-only",
        action="store_true",
        help="skip extraction/generation; re-curate the existing raw.jsonl "
        "(use to retry a different --cap-kind/--seed cheaply)",
    )
    args = ap.parse_args(argv)

    stats = run_pipeline(
        repo_root=args.repo,
        out_dir=args.out,
        generator=OpenAIGenerator(model=args.model),
        n_per_unit=args.n_per_unit,
        valid_frac=args.valid_frac,
        seed=args.seed,
        limit_units=args.limit_units,
        concurrency=args.concurrency,
        cap_kind=args.cap_kind,
        curate_only=args.curate_only,
    )
    print(f"Done. {stats}")


if __name__ == "__main__":
    main()
