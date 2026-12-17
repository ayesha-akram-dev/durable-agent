"""The log. Everything a run did, in the order it did it.

A durable agent is not an agent with a save button. It is an agent whose
history is the source of truth and whose in-memory state is a projection of
that history. The difference shows up the first time a process dies between
"the refund was issued" and "the refund was recorded".
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventType(str, Enum):
    RUN_STARTED = "run_started"
    STEP_STARTED = "step_started"
    CALL_REQUESTED = "call_requested"
    CALL_SUCCEEDED = "call_succeeded"
    CALL_FAILED = "call_failed"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_GRANTED = "approval_granted"
    APPROVAL_DENIED = "approval_denied"
    NOTE = "note"
    RUN_FINISHED = "run_finished"
    RUN_FAILED = "run_failed"


#: Events that end a run. Nothing may be appended after one of these.
TERMINAL = frozenset({EventType.RUN_FINISHED, EventType.RUN_FAILED})


@dataclass(frozen=True)
class Event:
    """One fact that happened. Immutable, ordered, never rewritten."""

    type: EventType
    sequence: int = 0
    run_id: str = ""
    step: int = 0
    name: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)
    at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "sequence": self.sequence,
            "run_id": self.run_id,
            "step": self.step,
            "name": self.name,
            "payload": dict(self.payload),
            "at": self.at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Event:
        return cls(
            type=EventType(raw["type"]),
            sequence=int(raw.get("sequence", 0)),
            run_id=raw.get("run_id", ""),
            step=int(raw.get("step", 0)),
            name=raw.get("name", ""),
            payload=dict(raw.get("payload", {})),
            at=float(raw.get("at", 0.0)),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> Event:
        return cls.from_dict(json.loads(line))


class Clock:
    def now(self) -> float:
        return time.time()


class ManualClock(Clock):
    def __init__(self, start: float = 1_766_000_000.0) -> None:
        self._now = start

    def now(self) -> float:
        self._now += 0.001
        return self._now
