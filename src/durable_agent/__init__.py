"""Agents that survive the process they started in.

A durable agent is not an agent with a save button. Its history is the source
of truth and its in-memory state is a projection of that history, which is
the only arrangement that can tell "never started" from "finished" from the
one case that matters -- started, and nobody knows.
"""

from .events import TERMINAL, Clock, Event, EventType, ManualClock
from .recovery import (
    DEFAULT_POLICY,
    OnDoubt,
    Recovery,
    Resolution,
    ToolPolicy,
    idempotency_key,
)
from .runner import Agent, Declined, NeedsApproval, NeedsDecision
from .state import CallRecord, Phase, State, apply, fold
from .store import (
    ClosedRun,
    EventStore,
    FileStore,
    MemoryStore,
    StoreError,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_POLICY",
    "TERMINAL",
    "Agent",
    "CallRecord",
    "ClosedRun",
    "Declined",
    "Clock",
    "Event",
    "EventStore",
    "EventType",
    "FileStore",
    "ManualClock",
    "MemoryStore",
    "NeedsApproval",
    "NeedsDecision",
    "OnDoubt",
    "Phase",
    "Recovery",
    "Resolution",
    "State",
    "StoreError",
    "ToolPolicy",
    "apply",
    "fold",
    "idempotency_key",
]
