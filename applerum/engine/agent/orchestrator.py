"""Goal-pursuit loop around a ``ChatSession`` (issue #446).

The orchestrator wraps the existing ``ChatSession`` ReAct loop (Approach A in
the design) and adds exactly one behavioral extension: **continuation
semantics** — a stop without the ``finish`` tool is not the end of the run; the
orchestrator injects a continuation nudge and keeps going until the model calls
``finish`` (success) or a hard guard trips (budget / stall / cancel).

Each outer iteration runs one ``ChatSession.send_message`` (which itself runs
the inner tool loop), then: accounts tokens, checkpoints the full message
history, persists events for SSE replay, and checks termination. Budgets are
enforced by the orchestrator regardless of model behavior.

The wrapped session is duck-typed — anything with a ``messages: list`` attribute
and an ``async send_message(text)`` generator works — so tests inject a fake and
the router injects a real ``ChatSession``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    from applerum.engine.agent.memory import MemoryManager
    from applerum.engine.agent.store import AgentStore

logger = logging.getLogger(__name__)

#: Injected as the user message on every iteration after the first (and on the
#: first iteration of a resumed run). The single behavioral change layered over
#: ``ChatSession`` — see the design's "continuation semantics".
CONTINUATION_NUDGE = (
    "You stopped without calling the `finish` tool. If the goal is fully "
    "complete, call `finish` with a short summary of what you accomplished. "
    "Otherwise, keep working toward the goal — take the next concrete step."
)

#: Token-bearing event types counted against the token budget. Approximate: one
#: streamed chunk ≈ one token under mlx-lm streaming.
_TOKEN_EVENT_TYPES = frozenset({"token", "thinking_token"})

#: How many buffered token events to accumulate before a batched SQLite flush
#: (#636). Small enough that live SSE tailers see near-real-time output.
_TOKEN_FLUSH_BATCH = 16


class _Session(Protocol):
    messages: list[dict]

    def send_message(self, user_text: str) -> Any: ...


@dataclass
class Budgets:
    """Hard guards enforced by the orchestrator independent of model output."""

    max_iterations: int = 50
    token_budget: int | None = None
    wallclock_timeout: float | None = None
    stall_max_no_progress: int = 3


@dataclass
class AgentContext:
    """Shared mutable state passed to agent tools and the orchestrator.

    ``cancel_event`` is the cooperative-cancel seam (checked at iteration
    boundaries, and raced against each in-flight turn). ``memory`` / ``skills`` / ``delegate_runner`` are wired by the
    later phases; Phase 1 leaves them ``None``.
    """

    run_id: str
    store: "AgentStore"
    depth: int = 0
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    memory: "MemoryManager | None" = None
    skills: Any = None
    delegate_runner: Any = None
    #: Set by the ``finish`` tool handler (bookkeeping; the orchestrator's
    #: authoritative finish signal is the ``tool_call`` event stream).
    finished: bool = False
    finish_summary: str = ""
    #: Seconds left in the run's wallclock budget (None = unlimited). Set by
    #: the orchestrator; lets a long tool call (generate_image, #725) abort
    #: instead of overrunning the budget, which is otherwise only checked at
    #: iteration boundaries.
    time_remaining: Callable[[], float | None] | None = None
    #: What this run has left of each budget, keyed like a run's ``config``
    #: (``max_iterations`` / ``token_budget`` / ``wallclock_timeout``; None =
    #: unlimited). Set by the orchestrator; a delegated child gets at most
    #: this (#758), so a delegation tree can't exceed the root's budgets.
    remaining_budget: Callable[[], dict[str, float | int | None]] | None = None
    #: ``(iterations, tokens)`` a finished child used, charged to this run.
    charge_child: Callable[[int, int], None] | None = None
    #: Serializes this run's ``delegate`` calls (#758). Sibling calls in one
    #: tool turn run concurrently, and each would otherwise be granted the
    #: same remaining budget before any child is charged back. Children
    #: generate one at a time on the inference lock anyway.
    delegate_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class Orchestrator:
    def __init__(
        self,
        *,
        session: _Session,
        context: AgentContext,
        budgets: Budgets,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.session = session
        self.context = context
        self.budgets = budgets
        self.clock = clock
        self.run_id = context.run_id
        self.store = context.store

    async def run(self, *, resume: bool = False) -> dict[str, Any]:
        run = await self.store.get_run(self.run_id)
        if run is None:
            raise ValueError(f"run {self.run_id!r} does not exist")
        goal = run["goal"]
        iterations = run["iterations"]
        tokens = run["tokens"]
        # Accumulated *active* runtime from prior sessions of this run, so the
        # wall-clock budget is cumulative across resume — consistent with
        # iterations/tokens (which also persist). Paused time is excluded: only
        # time spent actually running counts.
        prior_runtime = run["runtime_seconds"]

        if resume:
            checkpoint = await self.store.latest_checkpoint(self.run_id)
            if checkpoint is not None:
                self.session.messages = list(checkpoint["messages"])
                iterations = checkpoint["iterations"]
                tokens = checkpoint["tokens"]

        await self.store.update_run(self.run_id, status="running")
        await self.store.append_event(
            self.run_id, {"type": "run_status", "status": "running"}
        )

        start = self.clock()
        first = iterations == 0 and not resume
        last_sig: str | None = None
        no_progress = 0

        def elapsed() -> float:
            return prior_runtime + (self.clock() - start)

        wallclock = self.budgets.wallclock_timeout
        if wallclock is not None:
            self.context.time_remaining = lambda: wallclock - elapsed()

        token_budget = self.budgets.token_budget

        def remaining_budget() -> dict[str, float | int | None]:
            # Called mid-iteration (from a delegate tool call), so the
            # in-progress iteration is already spoken for.
            return {
                "max_iterations": self.budgets.max_iterations - iterations - 1,
                "token_budget": None if token_budget is None else token_budget - tokens,
                "wallclock_timeout": None
                if wallclock is None
                else wallclock - elapsed(),
            }

        def charge_child(child_iterations: int, child_tokens: int) -> None:
            # A child's wallclock already elapsed on this run's clock; its
            # iterations and tokens are charged explicitly.
            nonlocal iterations, tokens
            iterations += child_iterations
            tokens += child_tokens

        self.context.remaining_budget = remaining_budget
        self.context.charge_child = charge_child

        try:
            while True:
                runtime = elapsed()
                boundary = self._check_boundary(iterations, tokens, runtime)
                if boundary is not None:
                    return await self._finalize(
                        boundary[0],
                        iterations,
                        tokens,
                        runtime,
                        reason=boundary[1],
                    )

                # Refresh the tiered memory/skill context block in the system
                # prompt each iteration (Phase 2 hook; no-op when memory unset).
                # Re-derived from the store, so it survives context truncation.
                if self.context.memory is not None:
                    await self.context.memory.inject_context(self.session, goal)

                prompt = goal if first else CONTINUATION_NUDGE
                first = False
                # Identify this turn's new messages by object identity, not a
                # positional index: ``send_message`` may call
                # ``_check_memory_and_truncate``, which rebinds
                # ``session.messages`` to a shorter list. A stale ``before``
                # index would then slice an empty/misaligned range, making the
                # stall signature ``"[]"`` every iteration and falsely killing
                # long runs as "stall" once truncation kicks in (#622).
                before_ids = {id(m) for m in self.session.messages}
                messages_before = list(self.session.messages)

                finished = False
                summary = ""
                # Buffer high-frequency token events and flush them in batches,
                # rather than paying an ``asyncio.to_thread`` + SQLite round-trip
                # per token (which throttled generation to thread-pool rate,
                # #636). Ordered events (tool_call/result/status) flush the
                # buffer first so SSE replay preserves order, then persist
                # immediately for prompt live delivery.
                token_buffer: list[dict] = []

                async def _flush_tokens() -> None:
                    nonlocal token_buffer
                    if token_buffer:
                        await self.store.append_events(self.run_id, token_buffer)
                        token_buffer = []

                async def _run_turn() -> None:
                    nonlocal tokens, finished, summary
                    async for event in self.session.send_message(prompt):
                        etype = event.get("type")
                        if etype in _TOKEN_EVENT_TYPES:
                            token_buffer.append(event)
                            tokens += 1
                            if len(token_buffer) >= _TOKEN_FLUSH_BATCH:
                                await _flush_tokens()
                            continue
                        await _flush_tokens()
                        await self.store.append_event(self.run_id, event)
                        if etype == "tool_call" and event.get("name") == "finish":
                            finished = True
                            args = event.get("arguments")
                            if isinstance(args, dict):
                                summary = str(args.get("summary", "")).strip()

                # One turn can run up to ``agent_inner_max_turns`` tool calls
                # (a hung ``bash``, a long generation), so the cancel event and
                # the wallclock budget are raced against it instead of being
                # checked only at the boundary (#759). On either, the turn is
                # cancelled — which kills a running bash process group and
                # aborts generation — and the run ends without checkpointing
                # the partial turn (the last checkpoint stays consistent).
                interrupted = await self._race_turn(
                    _run_turn(),
                    None if wallclock is None else wallclock - elapsed(),
                )
                await _flush_tokens()
                if interrupted is not None:
                    # Checkpoint the pre-turn messages (the partial turn may
                    # end mid tool call) with the turn's tokens, so a resume
                    # keeps the token budget honest.
                    await self.store.append_checkpoint(
                        self.run_id, messages_before, iterations, tokens
                    )
                    return await self._finalize(
                        interrupted[0],
                        iterations,
                        tokens,
                        elapsed(),
                        reason=interrupted[1],
                    )

                iterations += 1
                runtime = elapsed()
                new_messages = [
                    m for m in self.session.messages if id(m) not in before_ids
                ]
                await self.store.append_checkpoint(
                    self.run_id, self.session.messages, iterations, tokens
                )
                await self.store.update_run(
                    self.run_id,
                    iterations=iterations,
                    tokens=tokens,
                    runtime_seconds=runtime,
                )

                if finished:
                    return await self._finalize(
                        "finished", iterations, tokens, runtime, result=summary
                    )

                sig = _iteration_signature(new_messages)
                if last_sig is not None and sig == last_sig:
                    no_progress += 1
                else:
                    no_progress = 0
                last_sig = sig
                if no_progress >= self.budgets.stall_max_no_progress:
                    return await self._finalize(
                        "failed", iterations, tokens, runtime, reason="stall"
                    )
        except asyncio.CancelledError:
            await self._finalize(
                "cancelled", iterations, tokens, elapsed(), reason="cancelled"
            )
            raise

    async def _race_turn(
        self, turn: Any, timeout: float | None
    ) -> tuple[str, str] | None:
        """Run *turn* until it finishes, the run is cancelled, or *timeout*
        (seconds of wallclock budget left) expires.

        Returns ``None`` when the turn completed (its exception, if any,
        propagates), else the ``(status, reason)`` to finalize with. The turn
        task is always torn down before returning, including when this
        coroutine itself is cancelled.
        """
        turn_task = asyncio.ensure_future(turn)
        cancel_task = asyncio.ensure_future(self.context.cancel_event.wait())
        try:
            await asyncio.wait(
                {turn_task, cancel_task},
                timeout=None if timeout is None else max(timeout, 0.0),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if turn_task.done():
                turn_task.result()
                return None
            if cancel_task.done():
                return ("cancelled", "cancelled")
            return ("failed", "wallclock_timeout")
        finally:
            for task in (turn_task, cancel_task):
                if not task.done():
                    task.cancel()
            # Wait for the turn to unwind (bash kill, generation abort) so
            # nothing from it runs after the run is finalized.
            await asyncio.gather(turn_task, cancel_task, return_exceptions=True)

    def _check_boundary(
        self, iterations: int, tokens: int, runtime: float
    ) -> tuple[str, str] | None:
        """Return ``(status, reason)`` if a guard trips at this boundary, else None.

        ``runtime`` is the cumulative active wall-clock (prior sessions + this
        one), so the timeout survives resume rather than resetting per session.
        """
        if self.context.cancel_event.is_set():
            return ("cancelled", "cancelled")
        if iterations >= self.budgets.max_iterations:
            return ("failed", "max_iterations")
        if (
            self.budgets.token_budget is not None
            and tokens >= self.budgets.token_budget
        ):
            return ("failed", "token_budget")
        if (
            self.budgets.wallclock_timeout is not None
            and runtime >= self.budgets.wallclock_timeout
        ):
            return ("failed", "wallclock_timeout")
        return None

    async def _finalize(
        self,
        status: str,
        iterations: int,
        tokens: int,
        runtime: float,
        *,
        reason: str | None = None,
        result: str | None = None,
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "status": status,
            "iterations": iterations,
            "tokens": tokens,
            "runtime_seconds": runtime,
        }
        if result is not None:
            fields["result"] = result
        if reason is not None and status != "finished":
            fields["error"] = reason
        # Append the terminal event BEFORE committing the terminal status: an
        # SSE consumer polls (drain events, then check status) and stops once it
        # sees a terminal status with no pending events. Committing the status
        # first opens a window where it stops before the final run_status event
        # is written — so it would never receive it.
        await self.store.append_event(
            self.run_id,
            {
                "type": "run_status",
                "status": status,
                "reason": reason,
                "result": result,
            },
        )
        await self.store.update_run(self.run_id, **fields)
        logger.info(
            "agent run %s -> %s (reason=%s, iterations=%d, tokens=%d)",
            self.run_id,
            status,
            reason,
            iterations,
            tokens,
        )
        return {
            "status": status,
            "reason": reason,
            "result": result,
            "iterations": iterations,
            "tokens": tokens,
        }


def _iteration_signature(messages: list[dict]) -> str:
    """Stable signature of an iteration's assistant output for stall detection.

    Keyed on assistant message content + tool-call (name, args) only — tool
    *results* are excluded so legitimately-varying results (timestamps, fresh
    reads) don't mask a model that keeps proposing the identical action.
    """
    parts: list[Any] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            calls.append([fn.get("name", ""), fn.get("arguments", "")])
        parts.append([msg.get("content", ""), calls])
    return json.dumps(parts, sort_keys=True, default=str)
