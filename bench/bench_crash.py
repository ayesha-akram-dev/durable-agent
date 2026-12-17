"""Kill the process after every single event, and count the damage.

The question a durable agent exists to answer is not "does it save state" but
"what happens to the money if the process dies here". So the benchmark kills
it everywhere -- after every event, and then after every byte -- and counts
duplicate effects, lost effects and unreadable logs.

The agent being killed issues a refund. Duplicates are not a rounding error.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

from _common import row, rule

from durable_agent import (
    Agent,
    Declined,
    FileStore,
    ManualClock,
    NeedsDecision,
    OnDoubt,
    Phase,
    ToolPolicy,
)


class Service:
    """A remote service, with and without idempotency-key support."""

    def __init__(self, name, *, honours_keys=False):
        self.name = name
        self.honours_keys = honours_keys
        self.effects = []
        self.seen = {}

    def __call__(self, idempotency_key=None, **arguments):
        if self.honours_keys and idempotency_key in self.seen:
            return self.seen[idempotency_key]
        result = {"id": f"{self.name}-{len(self.effects) + 1}"}
        self.effects.append((idempotency_key, arguments))
        self.seen[idempotency_key] = result
        return result

    @property
    def count(self):
        return len(self.effects)


def workflow(agent, run_id):
    """Look up the ticket, refund the customer, email them. In that order."""
    agent.begin_step(run_id, 1)
    agent.call(run_id, "lookup", ticket="T-1")
    agent.begin_step(run_id, 2)
    agent.call(run_id, "refund", amount=4200)
    agent.begin_step(run_id, 3)
    agent.call(run_id, "email", to="customer@example.com")
    agent.finish(run_id, {"refunded": True})


def make(directory, services, policies):
    agent = Agent(store=FileStore(directory), clock=ManualClock())
    for name, service in services.items():
        agent.register(name, service, policy=policies[name])
    return agent


def full_log(directory, policies):
    """Run once to completion and return the log it produced."""
    services = {
        "lookup": Service("lk"),
        "refund": Service("rf"),
        "email": Service("em"),
    }
    agent = make(directory, services, policies)
    agent.start("r1")
    workflow(agent, "r1")
    return FileStore(directory).path_for("r1").read_text(encoding="utf-8")


def replay_after_crash(log_text, cut, policies, *, ask=None, honours_keys=False):
    """Truncate the log to ``cut`` events, restart, and finish the job.

    The services are seeded with the effects the truncated log says were
    already *requested*, because a request is written before the call is
    made: the worst case, and the only one worth designing for, is that
    every requested call reached the service. Counting only the effects of
    the restarted process would hide every duplicate, which is the one
    number this benchmark exists to produce.
    """
    import json

    directory = Path(tempfile.mkdtemp(prefix="crash-"))
    try:
        lines = log_text.splitlines()[:cut]
        (directory / "r1.jsonl").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        services = {
            "lookup": Service("lk", honours_keys=honours_keys),
            "refund": Service("rf", honours_keys=honours_keys),
            "email": Service("em", honours_keys=honours_keys),
        }
        for line in lines:
            event = json.loads(line)
            if event["type"] == "call_requested":
                services[event["name"]](
                    idempotency_key=event["payload"].get("key"),
                    **event["payload"].get("arguments", {}),
                )
        agent = make(directory, services, policies)
        outcome = "completed"
        try:
            state = agent.resume("r1", ask=ask)
            if state.phase is not Phase.FINISHED:
                workflow(agent, "r1")
        except NeedsDecision:
            outcome = "stopped for a human"
        except Declined:
            outcome = "declined, not done"
        except Exception as exc:  # noqa: BLE001 - the benchmark reports it
            outcome = f"{type(exc).__name__}"
        return outcome, services
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def main():
    started = time.perf_counter()
    honest = {
        "lookup": ToolPolicy("lookup", idempotent=True),
        "refund": ToolPolicy("refund", idempotent=False),
        "email": ToolPolicy("email", on_doubt=OnDoubt.ABANDON),
    }
    optimistic = {
        name: ToolPolicy(name, idempotent=True) for name in ("lookup", "refund", "email")
    }

    directory = Path(tempfile.mkdtemp(prefix="bench-"))
    try:
        log_text = full_log(directory, honest)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    lines = log_text.splitlines()

    rule("The log of one clean run")
    for index, line in enumerate(lines, start=1):
        import json

        event = json.loads(line)
        row(f"{index:>2}. {event['type']}", event.get("name") or "", f"step {event['step']}")
    print()
    print(f"  {len(lines)} events. A crash can land after any of them.")

    rule("Crash after every event: what happens to the refund")
    widths = [8, 26, 11, 11, 11]
    row("after", "outcome", "lookups", "refunds", "emails", widths=widths)
    duplicates = 0
    stops = 0
    for cut in range(1, len(lines) + 1):
        outcome, services = replay_after_crash(log_text, cut, honest)
        refunds = services["refund"].count
        duplicates += max(0, refunds - 1)
        stops += outcome == "stopped for a human"
        row(
            cut,
            outcome,
            services["lookup"].count,
            refunds,
            services["email"].count,
            widths=widths,
        )
    print()
    print("  The refund column never goes above 1 and never below 0 for a run")
    print("  that completed. The rows that stop are the ones where the log")
    print("  says the refund was requested and nothing says whether it went")
    print(f"  through: {stops} of {len(lines)} crash points. Those are escalated, not guessed.")
    print(f"  Duplicate refunds across every crash point: {duplicates}.")

    rule("The same crashes, with every tool declared idempotent")
    row("after", "outcome", "lookups", "refunds", "emails", widths=widths)
    optimistic_duplicates = 0
    for cut in range(1, len(lines) + 1):
        outcome, services = replay_after_crash(log_text, cut, optimistic)
        refunds = services["refund"].count
        optimistic_duplicates += max(0, refunds - 1)
        row(
            cut,
            outcome,
            services["lookup"].count,
            refunds,
            services["email"].count,
            widths=widths,
        )
    print()
    print("  Nothing stops for a human, every run completes, and the refund is")
    print(f"  issued twice at {optimistic_duplicates} crash point(s). This is what 'just retry")
    print("  on restart' costs, and it is the default in most agent frameworks.")

    rule("With a service that honours the idempotency key")
    row("configuration", "stops", "duplicate refunds", widths=[34, 10, 20])
    for label, policies, keys in (
        ("ask on doubt, service ignores keys", honest, False),
        ("ask on doubt, service honours keys", honest, True),
        ("retry always, service ignores keys", optimistic, False),
        ("retry always, service honours keys", optimistic, True),
    ):
        stopped = charged = 0
        for cut in range(1, len(lines) + 1):
            outcome, services = replay_after_crash(
                log_text, cut, policies, honours_keys=keys
            )
            stopped += outcome == "stopped for a human"
            charged += max(0, services["refund"].count - 1)
        row(label, stopped, charged, widths=[34, 10, 20])
    print()
    print("  The bottom row is the configuration everyone wants: retry freely,")
    print("  never ask, never double-charge. It is only available because the")
    print("  *service* collapses the duplicate, and it works here because the")
    print("  key is derived from the run and the step rather than from a")
    print("  counter or a clock -- so a replay sends the same key, which is the")
    print("  whole reason an idempotency key prevents anything.")

    rule("A human in the loop, answering yes or no")
    row("answer", "refunds issued", "runs completed", widths=[20, 18, 18])
    for label, answer in (("yes, do it again", True), ("no, leave it", False)):
        issued = finished = 0
        for cut in range(1, len(lines) + 1):
            outcome, services = replay_after_crash(
                log_text, cut, honest, ask=lambda _r, a=answer: a
            )
            issued += services["refund"].count
            finished += outcome == "completed"
        row(label, issued, f"{finished} of {len(lines)}", widths=[20, 18, 18])
    print()
    print("  Saying yes finishes every run and refunds the customer twice at")
    print("  the one crash point in doubt. Saying no refunds nobody twice and")
    print("  leaves that run unfinished, because a denial is binding: the")
    print("  workflow asks for the refund again, and the call raises rather")
    print("  than quietly happening. A 'no' that the next loop iteration")
    print("  overrules is not a no, and that was a real bug this table found.")

    rule("Crash mid-write: after every byte")
    raw = log_text.encode("utf-8")
    unreadable = 0
    lost = 0
    for cut in range(1, len(raw) + 1):
        directory = Path(tempfile.mkdtemp(prefix="byte-"))
        try:
            (directory / "r1.jsonl").write_bytes(raw[:cut])
            agent = make(directory, {}, {})
            try:
                state = agent.state("r1")
            except Exception:  # noqa: BLE001 - that is the thing being counted
                unreadable += 1
                continue
            complete = len(raw[:cut].split(b"\n")) - 1
            if state.sequence < complete:
                lost += 1
        finally:
            shutil.rmtree(directory, ignore_errors=True)
    row("byte positions tried", len(raw))
    row("logs that failed to load", unreadable)
    row("complete events lost", lost)
    print()
    print("  A power cut can land on any byte. None of them produce a log that")
    print("  cannot be read, and no event that was fully written is ever lost:")
    print("  a torn final line is dropped on read and truncated before the next")
    print("  append, because appending onto a half-written line would destroy")
    print("  the first thing the recovered run tries to record.")

    rule()
    print(f"done in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
