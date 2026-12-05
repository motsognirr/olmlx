"""Result storage, loading, and comparison for benchmark runs."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from applerum.bench.quality import QualityResult

logger = logging.getLogger(__name__)

DEFAULT_BENCH_DIR = Path.home() / ".applerum" / "bench" / "runs"


@dataclass
class PromptResult:
    prompt_name: str
    category: str
    output_text: str
    status_code: int
    error: str | None = None
    eval_count: int = 0
    eval_duration_ns: int = 0
    prompt_eval_count: int = 0
    prompt_eval_duration_ns: int = 0
    total_duration_ns: int = 0
    # Quality grading (populated in the parent after the worker returns;
    # None for pure-throughput prompts that carry no grader).
    grader: str | None = None
    quality: QualityResult | None = None

    @property
    def tokens_per_second(self) -> float:
        if self.eval_duration_ns <= 0:
            return 0.0
        return self.eval_count / (self.eval_duration_ns / 1e9)

    @property
    def prompt_tokens_per_second(self) -> float:
        if self.prompt_eval_duration_ns <= 0:
            return 0.0
        return self.prompt_eval_count / (self.prompt_eval_duration_ns / 1e9)

    def to_dict(self) -> dict:
        return {
            "prompt_name": self.prompt_name,
            "category": self.category,
            "output_text": self.output_text,
            "status_code": self.status_code,
            "error": self.error,
            "eval_count": self.eval_count,
            "eval_duration_ns": self.eval_duration_ns,
            "prompt_eval_count": self.prompt_eval_count,
            "prompt_eval_duration_ns": self.prompt_eval_duration_ns,
            "total_duration_ns": self.total_duration_ns,
            "tokens_per_second": round(self.tokens_per_second, 2),
            "prompt_tokens_per_second": round(self.prompt_tokens_per_second, 2),
            "grader": self.grader,
            "quality": self.quality.to_dict() if self.quality else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PromptResult:
        quality = d.get("quality")
        return cls(
            prompt_name=d["prompt_name"],
            category=d["category"],
            output_text=d["output_text"],
            status_code=d["status_code"],
            error=d.get("error"),
            eval_count=d.get("eval_count", 0),
            eval_duration_ns=d.get("eval_duration_ns", 0),
            prompt_eval_count=d.get("prompt_eval_count", 0),
            prompt_eval_duration_ns=d.get("prompt_eval_duration_ns", 0),
            total_duration_ns=d.get("total_duration_ns", 0),
            grader=d.get("grader"),
            quality=QualityResult.from_dict(quality) if quality else None,
        )


@dataclass
class ScenarioResult:
    scenario_name: str
    scenario_description: str
    env_overrides: dict[str, str]
    prompt_results: list[PromptResult]
    skipped: bool = False
    skip_reason: str | None = None

    def quality_summary(self) -> tuple[int, int]:
        """Return (passed, graded_total) across this scenario's prompts.

        Only prompts whose grader returned a definite verdict
        (``quality.passed is not None``) count toward the total — ungraded,
        disabled, or grader-errored prompts are excluded so a skipped grader
        never drags the reported pass rate down.
        """
        passed = 0
        graded = 0
        for r in self.prompt_results:
            if r.quality is not None and r.quality.passed is not None:
                graded += 1
                if r.quality.passed:
                    passed += 1
        return passed, graded

    def to_dict(self) -> dict:
        return {
            "scenario_name": self.scenario_name,
            "scenario_description": self.scenario_description,
            "env_overrides": self.env_overrides,
            "prompt_results": [r.to_dict() for r in self.prompt_results],
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ScenarioResult:
        return cls(
            scenario_name=d["scenario_name"],
            scenario_description=d["scenario_description"],
            env_overrides=d.get("env_overrides", {}),
            prompt_results=[
                PromptResult.from_dict(r) for r in d.get("prompt_results", [])
            ],
            skipped=d.get("skipped", False),
            skip_reason=d.get("skip_reason"),
        )


@dataclass
class RunResult:
    model: str
    timestamp: str
    git_sha: str | None
    scenarios: list[ScenarioResult]
    max_tokens_override: int | None = None
    # Which prompt set was run (throughput / quality / all). None means the
    # run predates this field — load it as a legacy throughput run rather
    # than fail to parse.
    prompt_set: str | None = None
    # Bench-level env knobs captured at run time so an A/B (e.g. think on
    # vs off) is self-describing from the saved JSON alone. Scenario-level
    # ``env_overrides`` cover the per-scenario knobs that the runner sets;
    # this captures the operator-set, runner-wide ones.
    bench_env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "timestamp": self.timestamp,
            "git_sha": self.git_sha,
            "max_tokens_override": self.max_tokens_override,
            "prompt_set": self.prompt_set,
            "bench_env": self.bench_env,
            "scenarios": [s.to_dict() for s in self.scenarios],
        }

    @classmethod
    def from_dict(cls, d: dict) -> RunResult:
        return cls(
            model=d["model"],
            timestamp=d["timestamp"],
            git_sha=d.get("git_sha"),
            max_tokens_override=d.get("max_tokens_override"),
            prompt_set=d.get("prompt_set"),
            bench_env=dict(d.get("bench_env") or {}),
            scenarios=[ScenarioResult.from_dict(s) for s in d.get("scenarios", [])],
        )


def _git_sha() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def save_run(run: RunResult, bench_dir: Path = DEFAULT_BENCH_DIR) -> Path:
    """Save a run result to disk. Returns the run directory.

    Appends a numeric suffix if a directory for the same timestamp already
    exists, preventing silent overwrites when runs start within the same second.
    """
    run_dir = bench_dir / run.timestamp
    if run_dir.exists():
        counter = 1
        while True:
            candidate = bench_dir / f"{run.timestamp}-{counter}"
            if not candidate.exists():
                run_dir = candidate
                break
            counter += 1
    run_dir.mkdir(parents=True)
    (run_dir / "results.json").write_text(
        json.dumps(run.to_dict(), indent=2, ensure_ascii=False)
    )
    return run_dir


def load_run(run_path: Path) -> RunResult:
    """Load a run result from a directory or JSON file."""
    if run_path.is_dir():
        run_path = run_path / "results.json"
    data = json.loads(run_path.read_text())
    return RunResult.from_dict(data)


def list_runs(bench_dir: Path = DEFAULT_BENCH_DIR) -> list[dict]:
    """List all saved runs with summary info."""
    if not bench_dir.exists():
        return []
    runs = []
    for run_dir in sorted(bench_dir.iterdir()):
        results_path = run_dir / "results.json"
        if not results_path.exists():
            continue
        data = json.loads(results_path.read_text())
        scenario_names = [s["scenario_name"] for s in data.get("scenarios", [])]
        skipped = sum(1 for s in data.get("scenarios", []) if s.get("skipped"))
        runs.append(
            {
                "timestamp": data.get("timestamp", run_dir.name),
                "model": data.get("model", "unknown"),
                "git_sha": data.get("git_sha"),
                "scenarios": len(scenario_names),
                "skipped": skipped,
                "dir": str(run_dir),
            }
        )
    return runs


def compare_runs(run1: RunResult, run2: RunResult) -> str:
    """Format a comparison between two runs as a table."""
    lines: list[str] = []
    lines.append(f"Run 1: {run1.timestamp}  model={run1.model}  git={run1.git_sha}")
    lines.append(f"Run 2: {run2.timestamp}  model={run2.model}  git={run2.git_sha}")
    lines.append("")

    # Build lookup: scenario_name -> prompt_name -> PromptResult
    def _index(run: RunResult) -> dict[str, dict[str, PromptResult]]:
        idx: dict[str, dict[str, PromptResult]] = {}
        for sc in run.scenarios:
            if sc.skipped:
                continue
            idx[sc.scenario_name] = {pr.prompt_name: pr for pr in sc.prompt_results}
        return idx

    idx1 = _index(run1)
    idx2 = _index(run2)
    all_scenarios = sorted(set(idx1) | set(idx2))

    # Performance comparison table
    lines.append("## Performance (tokens/sec)")
    lines.append(
        f"{'Scenario':<20} {'Prompt':<15} {'Run1':>10} {'Run2':>10} {'Diff':>10}"
    )
    lines.append("-" * 67)

    for sc_name in all_scenarios:
        prompts1 = idx1.get(sc_name, {})
        prompts2 = idx2.get(sc_name, {})
        all_prompts = sorted(set(prompts1) | set(prompts2))
        for p_name in all_prompts:
            r1 = prompts1.get(p_name)
            r2 = prompts2.get(p_name)
            tps1 = f"{r1.tokens_per_second:.1f}" if r1 else "—"
            tps2 = f"{r2.tokens_per_second:.1f}" if r2 else "—"
            if r1 and r2 and r1.tokens_per_second > 0:
                pct = (
                    (r2.tokens_per_second - r1.tokens_per_second) / r1.tokens_per_second
                ) * 100
                diff = f"{pct:+.1f}%"
            else:
                diff = "—"
            lines.append(f"{sc_name:<20} {p_name:<15} {tps1:>10} {tps2:>10} {diff:>10}")

    # Output differences
    lines.append("")
    lines.append("## Output Differences")
    has_diffs = False
    for sc_name in all_scenarios:
        prompts1 = idx1.get(sc_name, {})
        prompts2 = idx2.get(sc_name, {})
        for p_name in sorted(set(prompts1) | set(prompts2)):
            r1 = prompts1.get(p_name)
            r2 = prompts2.get(p_name)
            if r1 and r2 and r1.output_text != r2.output_text:
                has_diffs = True
                lines.append(f"\n### {sc_name} / {p_name}")
                lines.append(f"Run 1: {r1.output_text[:200]}")
                lines.append(f"Run 2: {r2.output_text[:200]}")

    if not has_diffs:
        lines.append("No output differences found.")

    return "\n".join(lines)


def create_run_result(
    model: str,
    scenarios: list[ScenarioResult],
    max_tokens_override: int | None = None,
    prompt_set: str | None = None,
    bench_env: dict[str, str] | None = None,
) -> RunResult:
    return RunResult(
        model=model,
        timestamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        git_sha=_git_sha(),
        scenarios=scenarios,
        max_tokens_override=max_tokens_override,
        prompt_set=prompt_set,
        bench_env=dict(bench_env or {}),
    )


@dataclass(frozen=True)
class LeaderboardEntry:
    model: str
    best_tps: float
    best_scenario: str
    timestamp: str
    git_sha: str | None
    empty_scenarios: int
    total_scenarios: int
    # Internal: used only as the same-timestamp tiebreaker key in
    # build_leaderboard. Excluded from __eq__/__hash__/__repr__ so two
    # entries with identical presentable fields compare equal regardless
    # of where on disk they were loaded from.
    run_dir: Path = field(compare=False, repr=False)


def _run_dir_sort_key(name: str) -> tuple[str, int]:
    # save_run appends "-<n>" (n ≥ 1) on timestamp collisions. Split on the
    # last dash so the numeric suffix sorts numerically; bare timestamps get
    # counter 0 and rank before any suffixed siblings.
    base, _, suffix = name.rpartition("-")
    if base and suffix.isdigit():
        return (base, int(suffix))
    return (name, 0)


def _scenario_avg_tps(scenario: ScenarioResult) -> float:
    valid = [
        p.tokens_per_second
        for p in scenario.prompt_results
        if p.status_code == 200 and p.tokens_per_second > 0
    ]
    return sum(valid) / len(valid) if valid else 0.0


def build_leaderboard(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    *,
    latest_per_model: bool = True,
) -> list[LeaderboardEntry]:
    """Aggregate saved runs into ranked leaderboard entries.

    With latest_per_model=True (the default) the most recent run per model
    is kept — the leaderboard shows the current state of each model, not
    its historical peak. Pass latest_per_model=False to keep every run
    (e.g. for a full history view).

    A scenario counts as "empty" (contributes to the Empty/Total column)
    when it produced zero usable measurements — every prompt either
    returned non-200 or had zero tps. A scenario with at least one valid
    prompt still contributes to best_tps even if other prompts failed;
    per-prompt details live in results.json. Skipped scenarios are
    excluded from both empty and total counts. Runs where no non-skipped
    scenario has a usable best_tps are dropped (they'd rank meaninglessly
    at the bottom).
    """
    if not bench_dir.is_dir():
        return []
    try:
        run_dirs = list(bench_dir.iterdir())
    except OSError:
        return []
    entries: list[LeaderboardEntry] = []
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue
        try:
            has_results = (run_dir / "results.json").exists()
        except OSError:
            continue
        if not has_results:
            continue
        try:
            run = load_run(run_dir)
        except (
            json.JSONDecodeError,
            OSError,
            IndexError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
        ) as exc:
            logger.debug("Skipping %s: %r", run_dir, exc, exc_info=True)
            continue

        best_tps = 0.0
        best_scenario = ""
        empty = 0
        total = 0
        for sc in run.scenarios:
            if sc.skipped:
                continue
            total += 1
            avg = _scenario_avg_tps(sc)
            if avg <= 0:
                empty += 1
                continue
            if avg > best_tps:
                best_tps = avg
                best_scenario = sc.scenario_name

        if best_tps <= 0:
            continue

        entries.append(
            LeaderboardEntry(
                model=run.model,
                best_tps=best_tps,
                best_scenario=best_scenario,
                timestamp=run.timestamp,
                git_sha=run.git_sha,
                empty_scenarios=empty,
                total_scenarios=total,
                run_dir=run_dir,
            )
        )

    if latest_per_model:
        by_model: dict[str, LeaderboardEntry] = {}
        for e in entries:
            existing = by_model.get(e.model)
            # Pick the most recent run, breaking sub-second ties on the
            # numeric collision counter in the directory name so -10 sorts
            # after -9 (plain string order would put -10 before -2).
            if (
                existing is None
                or e.timestamp > existing.timestamp
                or (
                    e.timestamp == existing.timestamp
                    and _run_dir_sort_key(e.run_dir.name)
                    > _run_dir_sort_key(existing.run_dir.name)
                )
            ):
                by_model[e.model] = e
        entries = list(by_model.values())

    # Compound sort key: `-best_tps` descending, then model + dir ascending.
    # Using a single key (rather than two stable sorts) makes the precedence
    # explicit and resistant to accidental reordering. Recency is not used
    # as a tiebreaker — it would conflate "more recent" with "better".
    entries.sort(
        key=lambda e: (-e.best_tps, e.model, _run_dir_sort_key(e.run_dir.name))
    )
    return entries


def format_leaderboard(
    entries: list[LeaderboardEntry],
    *,
    limit: int | None = None,
) -> str:
    """Format leaderboard entries as a plain-text table.

    The Model and Scenario columns grow to fit their longest value so rows
    stay aligned even for long HF repo paths or scenario names.
    """
    rows = entries if limit is None else entries[:limit]
    if not rows:
        return ""
    rank_w = max(3, len(str(len(rows))))
    model_w = max(45, max(len(e.model) for e in rows))
    scenario_w = max(14, max(len(e.best_scenario) for e in rows))
    empty_w = max(
        11, max(len(f"{e.empty_scenarios}/{e.total_scenarios}") for e in rows)
    )
    header = (
        f"{'#':>{rank_w}} {'Model':<{model_w}} {'Best tok/s':>10} "
        f"{'Scenario':<{scenario_w}} {'Timestamp':<18} {'Git':<10} "
        f"{'Empty/Total':>{empty_w}}"
    )
    lines = [header, "-" * len(header)]
    for i, e in enumerate(rows, 1):
        lines.append(
            f"{i:>{rank_w}} {e.model:<{model_w}} {e.best_tps:>10.1f} "
            f"{e.best_scenario:<{scenario_w}} {e.timestamp:<18} "
            f"{(e.git_sha[:10] if e.git_sha else '-' * 10):<10} "
            f"{f'{e.empty_scenarios}/{e.total_scenarios}':>{empty_w}}"
        )
    return "\n".join(lines)
