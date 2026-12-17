"""What to do about a call that started and never finished.

There is no correct universal answer, and a library that picks one silently
is the problem. There are three honest answers and they belong to the effect,
not to the framework:

* **RETRY** -- the effect is idempotent, or the tool takes an idempotency key,
  so doing it twice is the same as doing it once. Safe and cheap.
* **ABANDON** -- the effect is not idempotent and not critical. Skip it, carry
  on, and record that it was skipped. The run continues with a known gap.
* **ASK** -- the effect is not idempotent and matters. Stop and get a human to
  look. Slow, and the only defensible choice for a payment.

The default is ASK, because the cost of guessing wrong is asymmetric: a
needless question wastes a minute, a duplicated refund costs money and trust.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

from .state import CallRecord, State


class OnDoubt(str, Enum):
    RETRY = "retry"
    ABANDON = "abandon"
    ASK = "ask"


@dataclass(frozen=True)
class Resolution:
    """What recovery decided about one in-doubt call."""

    call: CallRecord
    action: OnDoubt
    reason: str

    def __str__(self) -> str:
        return f"{self.call.key}: {self.action.value} ({self.reason})"


#: How a tool behaves when called twice. The only thing that can decide this.
@dataclass(frozen=True)
class ToolPolicy:
    """Declared properties of one tool, set by whoever wrote it."""

    name: str
    idempotent: bool = False
    on_doubt: OnDoubt | None = None
    max_attempts: int = 3

    def decide(self) -> OnDoubt:
        if self.on_doubt is not None:
            return self.on_doubt
        return OnDoubt.RETRY if self.idempotent else OnDoubt.ASK


#: What an undeclared tool gets. Note that ``on_doubt`` is left unset rather
#: than pinned to ASK: the two reach the same decision, but only one of them
#: can honestly say *why*, and "nobody declared anything about this tool" is
#: a different message to a human than "this tool asked to be escalated".
DEFAULT_POLICY = ToolPolicy(name="", idempotent=False)


class Recovery:
    """Decides what to do with each in-doubt call after a restart."""

    def __init__(
        self,
        policies: Mapping[str, ToolPolicy] | None = None,
        *,
        default: ToolPolicy = DEFAULT_POLICY,
    ) -> None:
        self.policies = dict(policies or {})
        self.default = default

    def policy_for(self, name: str) -> ToolPolicy:
        return self.policies.get(name, self.default)

    def resolve(self, state: State) -> tuple[Resolution, ...]:
        """One decision per in-doubt call, in the order they were started."""
        resolutions = []
        for call in sorted(state.in_doubt, key=lambda c: (c.step, c.key)):
            policy = self.policy_for(call.name)
            if call.attempts >= policy.max_attempts:
                resolutions.append(
                    Resolution(
                        call,
                        OnDoubt.ASK,
                        f"{call.attempts} attempts already, limit is "
                        f"{policy.max_attempts}",
                    )
                )
                continue
            action = policy.decide()
            resolutions.append(Resolution(call, action, _why(policy, action)))
        return tuple(resolutions)

    def needs_a_human(self, state: State) -> tuple[Resolution, ...]:
        return tuple(r for r in self.resolve(state) if r.action is OnDoubt.ASK)


def _why(policy: ToolPolicy, action: OnDoubt) -> str:
    if policy.on_doubt is not None:
        return f"{policy.name or 'the tool'} declares on_doubt={action.value}"
    if policy.idempotent:
        return "declared idempotent, so a repeat is harmless"
    if not policy.name:
        return (
            "no policy declared for this tool, so it is not known whether a "
            "repeat is harmless"
        )
    return "not declared idempotent, and a repeat may not be harmless"


def idempotency_key(run_id: str, step: int, name: str, *, attempt: int = 0) -> str:
    """A key a tool can use to collapse duplicate calls.

    Derived from the run and the step, not from a counter or a clock, so the
    *same logical call* produces the same key on every replay. A key that
    changes between attempts gives a remote service no way to recognise the
    duplicate, which is the usual reason "we send an idempotency key" fails
    to prevent anything.
    """
    base = f"{run_id}:{step}:{name}"
    return base if attempt == 0 else f"{base}:{attempt}"


Asker = Callable[[Resolution], bool]
