"""Rebuilding what a run knows by reading its log.

This is the part people skip. A checkpoint that stores a snapshot of the
agent's variables is easy and wrong, because the thing you need after a crash
is not "what did it think" but "what did it already do to the outside world".
Folding the log answers the second question; a snapshot answers neither
reliably, because it was written at some moment that is not the moment the
process died.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .events import Event, EventType


class Phase(str, Enum):
    NEW = "new"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass
class CallRecord:
    """One attempted effect, and how far it got.

    ``requested`` without ``completed`` is the only interesting state in the
    whole library: the log says the call was about to happen, and nothing
    says whether it did. Everything about recovery is a decision about what
    to do with those.
    """

    key: str
    name: str
    step: int
    requested: bool = False
    completed: bool = False
    failed: bool = False
    result: Any = None
    error: str = ""
    attempts: int = 0

    @property
    def in_doubt(self) -> bool:
        """Started and never resolved. The crash window, made visible."""
        return self.requested and not (self.completed or self.failed)


@dataclass
class State:
    """What the log says is true, right now."""

    run_id: str = ""
    phase: Phase = Phase.NEW
    step: int = 0
    calls: dict[str, CallRecord] = field(default_factory=dict)
    pending_approval: str = ""
    approvals: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    result: Any = None
    error: str = ""
    sequence: int = 0

    @property
    def finished(self) -> bool:
        return self.phase in (Phase.FINISHED, Phase.FAILED)

    @property
    def in_doubt(self) -> tuple[CallRecord, ...]:
        return tuple(call for call in self.calls.values() if call.in_doubt)

    def completed_calls(self) -> tuple[CallRecord, ...]:
        return tuple(call for call in self.calls.values() if call.completed)

    def result_for(self, key: str) -> Any:
        call = self.calls.get(key)
        return call.result if call and call.completed else None

    def has_completed(self, key: str) -> bool:
        call = self.calls.get(key)
        return bool(call and call.completed)

    def summary(self) -> str:
        done = len(self.completed_calls())
        doubt = len(self.in_doubt)
        return (
            f"{self.run_id}: {self.phase.value} at step {self.step}, "
            f"{done} calls done, {doubt} in doubt"
        )


def fold(events: Iterable[Event]) -> State:
    """Replay the log into the state it describes.

    Pure: the same events always give the same state, and nothing here
    touches the outside world. That is what makes recovery testable.
    """
    state = State()
    for event in events:
        apply(state, event)
    return state


def apply(state: State, event: Event) -> None:
    """Fold one event into a state, in place.

    Public because a long-running reader needs to keep a projection current
    without re-folding from the beginning; ``fold`` is this in a loop.
    """
    state.sequence = event.sequence
    if event.run_id:
        state.run_id = event.run_id
    payload: Mapping[str, Any] = event.payload

    if event.type is EventType.RUN_STARTED:
        state.phase = Phase.RUNNING
    elif event.type is EventType.STEP_STARTED:
        state.step = event.step
        state.phase = Phase.RUNNING
    elif event.type is EventType.CALL_REQUESTED:
        key = str(payload.get("key", event.name))
        call = state.calls.setdefault(
            key, CallRecord(key=key, name=event.name, step=event.step)
        )
        call.requested = True
        call.attempts += 1
        # A retry of a call that previously failed is in doubt again.
        call.failed = False
        call.error = ""
    elif event.type is EventType.CALL_SUCCEEDED:
        key = str(payload.get("key", event.name))
        call = state.calls.setdefault(
            key, CallRecord(key=key, name=event.name, step=event.step)
        )
        call.requested = True
        call.completed = True
        call.failed = False
        call.result = payload.get("result")
    elif event.type is EventType.CALL_FAILED:
        key = str(payload.get("key", event.name))
        call = state.calls.setdefault(
            key, CallRecord(key=key, name=event.name, step=event.step)
        )
        call.requested = True
        call.failed = True
        call.error = str(payload.get("error", ""))
    elif event.type is EventType.APPROVAL_REQUESTED:
        state.pending_approval = event.name
        state.phase = Phase.WAITING_FOR_APPROVAL
    elif event.type is EventType.APPROVAL_GRANTED:
        state.approvals[event.name] = True
        state.pending_approval = ""
        state.phase = Phase.RUNNING
    elif event.type is EventType.APPROVAL_DENIED:
        state.approvals[event.name] = False
        state.pending_approval = ""
        state.phase = Phase.RUNNING
    elif event.type is EventType.NOTE:
        state.notes.append(str(payload.get("text", event.name)))
    elif event.type is EventType.RUN_FINISHED:
        state.phase = Phase.FINISHED
        state.result = payload.get("result")
    elif event.type is EventType.RUN_FAILED:
        state.phase = Phase.FAILED
        state.error = str(payload.get("error", ""))
