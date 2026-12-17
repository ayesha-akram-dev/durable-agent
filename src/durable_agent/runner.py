"""Running an agent so that a crash costs the run, not the work.

The shape is ordinary: a loop that calls tools. What is different is that
every call is written down before it is made and after it returns, so that a
restart can tell the three cases apart -- never started, finished, and the
one in between.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .events import Clock, Event, EventType
from .recovery import OnDoubt, Recovery, Resolution, ToolPolicy, idempotency_key
from .state import Phase, State, apply, fold
from .store import EventStore, MemoryStore

Tool = Callable[..., Any]


class NeedsApproval(Exception):
    """The run stopped and is waiting for a person."""

    def __init__(self, name: str, state: State) -> None:
        super().__init__(f"run {state.run_id} is waiting for approval of {name!r}")
        self.name = name
        self.state = state


class Declined(Exception):
    """A person said no to this call, and the run asked for it again.

    Without this the denial is advisory: the workflow re-reaches the same
    line, ``has_completed`` is false because the call failed rather than
    succeeded, and the effect happens anyway. A "no" that the next loop
    iteration overrules is not a no.
    """

    def __init__(self, key: str, state: State) -> None:
        super().__init__(
            f"{key} was declined by a human; the run must not call it again"
        )
        self.key = key
        self.state = state


class NeedsDecision(Exception):
    """A restart found in-doubt calls that nobody is allowed to guess about."""

    def __init__(self, resolutions: tuple[Resolution, ...], state: State) -> None:
        listed = "; ".join(str(r) for r in resolutions)
        super().__init__(f"run {state.run_id} needs a decision: {listed}")
        self.resolutions = resolutions
        self.state = state


@dataclass
class Agent:
    """A durable agent: tools, policies, and a log it can be rebuilt from."""

    tools: dict[str, Tool] = field(default_factory=dict)
    policies: dict[str, ToolPolicy] = field(default_factory=dict)
    store: EventStore = field(default_factory=MemoryStore)
    clock: Clock = field(default_factory=Clock)
    require_approval: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.require_approval, frozenset):
            self.require_approval = frozenset(self.require_approval)
        self.recovery = Recovery(self.policies)
        self._projection: dict[str, State] = {}

    def register(
        self, name: str, tool: Tool, *, policy: ToolPolicy | None = None
    ) -> Agent:
        self.tools[name] = tool
        if policy is not None:
            self.policies[name] = policy
            self.recovery = Recovery(self.policies)
        return self

    # -- the log -------------------------------------------------------

    def state(self, run_id: str) -> State:
        """The run's state as the log describes it.

        Kept up to date by folding only the events that are new, because a
        full fold per step makes a run quadratic in its own log: the
        benchmark measured 103 whole-file reads over a 100-step run before
        this existed. The projection is still derived entirely from the log
        and is dropped whenever the log turns out to be shorter than the
        projection, which is what a truncated or replaced log looks like.

        The returned object is the live projection, not a copy. Read it;
        do not keep it and do not mutate it.
        """
        cached = self._projection.get(run_id)
        if cached is None or self.store.count(run_id) < cached.sequence:
            state = fold(self.store.read(run_id))
        else:
            state = cached
            for event in self.store.read(run_id, since=state.sequence):
                apply(state, event)
        self._projection[run_id] = state
        return state

    def forget(self, run_id: str) -> None:
        """Drop the cached projection. The next read folds from the log."""
        self._projection.pop(run_id, None)

    def _record(
        self,
        run_id: str,
        type_: EventType,
        *,
        name: str = "",
        step: int = 0,
        **payload: Any,
    ) -> Event:
        return self.store.append(
            run_id,
            Event(
                type=type_,
                name=name,
                step=step,
                payload=payload,
                at=self.clock.now(),
            ),
        )

    # -- running -------------------------------------------------------

    def start(self, run_id: str | None = None, **inputs: Any) -> str:
        run_id = run_id or uuid.uuid4().hex[:12]
        if self.store.read(run_id):
            raise ValueError(f"run {run_id!r} already exists")
        self._record(run_id, EventType.RUN_STARTED, **inputs)
        return run_id

    def call(
        self,
        run_id: str,
        name: str,
        *,
        step: int | None = None,
        attempt: int = 0,
        **arguments: Any,
    ) -> Any:
        """Make one tool call, durably.

        Already done on a previous attempt? Return the recorded result and
        make no call at all. That single check is what turns a replay from a
        re-run into a resume.
        """
        state = self.state(run_id)
        if state.finished:
            raise RuntimeError(f"run {run_id!r} has already ended")
        step = state.step if step is None else step
        key = idempotency_key(run_id, step, name, attempt=attempt)

        if state.has_completed(key):
            return state.result_for(key)

        if state.approvals.get(key) is False:
            raise Declined(key, state)

        if name in self.require_approval and not state.approvals.get(key, False):
            self._record(run_id, EventType.APPROVAL_REQUESTED, name=key, step=step)
            raise NeedsApproval(key, self.state(run_id))

        tool = self.tools.get(name)
        if tool is None:
            raise KeyError(f"no tool named {name!r}")

        self._record(
            run_id,
            EventType.CALL_REQUESTED,
            name=name,
            step=step,
            key=key,
            arguments=_safe(arguments),
        )
        try:
            result = tool(idempotency_key=key, **arguments)
        except Exception as exc:
            self._record(
                run_id,
                EventType.CALL_FAILED,
                name=name,
                step=step,
                key=key,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        self._record(
            run_id,
            EventType.CALL_SUCCEEDED,
            name=name,
            step=step,
            key=key,
            result=_safe(result),
        )
        return result

    def begin_step(self, run_id: str, step: int) -> None:
        self._record(run_id, EventType.STEP_STARTED, step=step)

    def note(self, run_id: str, text: str) -> None:
        self._record(run_id, EventType.NOTE, text=text)

    def finish(self, run_id: str, result: Any = None) -> State:
        self._record(run_id, EventType.RUN_FINISHED, result=_safe(result))
        return self.state(run_id)

    def fail(self, run_id: str, error: str) -> State:
        self._record(run_id, EventType.RUN_FAILED, error=error)
        return self.state(run_id)

    # -- approvals -----------------------------------------------------

    def approve(self, run_id: str, name: str) -> State:
        self._record(run_id, EventType.APPROVAL_GRANTED, name=name)
        return self.state(run_id)

    def deny(self, run_id: str, name: str, reason: str = "") -> State:
        self._record(run_id, EventType.APPROVAL_DENIED, name=name, reason=reason)
        return self.state(run_id)

    # -- recovery ------------------------------------------------------

    def resume(
        self, run_id: str, *, ask: Callable[[Resolution], bool] | None = None
    ) -> State:
        """Bring a crashed run back to a state it can continue from.

        Returns the state to carry on with, or raises ``NeedsDecision`` when
        an in-doubt call needs a person and no ``ask`` was supplied.
        """
        state = self.state(run_id)
        if not state.run_id:
            raise KeyError(f"no run named {run_id!r}")
        if state.finished:
            return state

        resolutions = self.recovery.resolve(state)
        undecided: list[Resolution] = []
        for resolution in resolutions:
            if resolution.action is OnDoubt.RETRY:
                self._record(
                    run_id,
                    EventType.NOTE,
                    text=f"resuming: {resolution.call.key} will be retried "
                    f"({resolution.reason})",
                )
            elif resolution.action is OnDoubt.ABANDON:
                self._record(
                    run_id,
                    EventType.CALL_FAILED,
                    name=resolution.call.name,
                    step=resolution.call.step,
                    key=resolution.call.key,
                    error="abandoned on resume: outcome unknown",
                )
            elif ask is not None:
                granted = ask(resolution)
                self._record(
                    run_id,
                    EventType.APPROVAL_GRANTED
                    if granted
                    else EventType.APPROVAL_DENIED,
                    name=resolution.call.key,
                    reason=resolution.reason,
                )
                if not granted:
                    self._record(
                        run_id,
                        EventType.CALL_FAILED,
                        name=resolution.call.name,
                        step=resolution.call.step,
                        key=resolution.call.key,
                        error="not retried: a human declined on resume",
                    )
            else:
                undecided.append(resolution)
        if undecided:
            raise NeedsDecision(tuple(undecided), self.state(run_id))
        return self.state(run_id)

    def unfinished(self) -> list[str]:
        """Runs that stopped without ending. What a supervisor sweeps up."""
        return [
            run_id
            for run_id in self.store.runs()
            if not self.store.is_finished(run_id)
        ]


def _safe(value: Any) -> Any:
    """Keep only what a JSON log can hold, without losing the shape."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return repr(value)


def phase_of(state: State) -> Phase:  # pragma: no cover - convenience
    return state.phase
