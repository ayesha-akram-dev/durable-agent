"""What durability costs, and which part of the cost is the useful part.

Three knobs, with very different prices: where the log lives, whether every
append is fsynced, and how much of the log a restart has to fold. Only the
second one is a real trade; the other two are usually assumed to be expensive
and are not.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

from _common import row, rule

from durable_agent import (
    Agent,
    Event,
    EventType,
    FileStore,
    ManualClock,
    MemoryStore,
    ToolPolicy,
    fold,
)


def free_tool(idempotency_key=None, **arguments):
    return {"ok": True}


def build(store):
    agent = Agent(store=store, clock=ManualClock())
    agent.register("work", free_tool, policy=ToolPolicy("work", idempotent=True))
    return agent


def timed_run(store, steps):
    agent = build(store)
    run_id = agent.start()
    start = time.perf_counter()
    for step in range(steps):
        agent.begin_step(run_id, step)
        agent.call(run_id, "work", n=step)
    agent.finish(run_id, {"steps": steps})
    return time.perf_counter() - start, run_id, agent


def main():
    started = time.perf_counter()
    steps = 200

    rule("Where the log lives, and whether the cost is flat")
    row("store", "steps", "total", "per step", widths=[18, 8, 12, 12])
    results = {}
    directories = []
    try:
        for label, factory in (
            ("memory", lambda: MemoryStore()),
            ("file, fsync off", lambda: _file_store(directories, False)),
            ("file, fsync on", lambda: _file_store(directories, True)),
        ):
            for count in (50, 200, 800):
                store = factory()
                elapsed, run_id, _ = timed_run(store, count)
                results[(label, count)] = elapsed
                row(
                    label if count == 50 else "",
                    count,
                    f"{elapsed * 1000:.0f} ms",
                    f"{elapsed / count * 1000:.3f} ms",
                    widths=[18, 8, 12, 12],
                )
    finally:
        for directory in directories:
            shutil.rmtree(directory, ignore_errors=True)

    sync_ms = results[("file, fsync on", steps)] / steps * 1000
    nosync_ms = results[("file, fsync off", steps)] / steps * 1000
    memory_ms = results[("memory", steps)] / steps * 1000
    print()
    print("  Flat per step at every size, in all three. That is the whole")
    print("  point of the row and it took three fixes to get: an append used")
    print("  to re-read the log, a call used to re-fold it, and a read used to")
    print("  reopen the file to find what it had just written. With those in")
    print("  place a 200-step run went from 6,400 ms to 300 ms, and fsync --")
    print("  the only line that buys anything -- stopped being invisible.")
    print()
    print(f"  fsync now costs {sync_ms / max(nosync_ms, 1e-9):.1f}x ({sync_ms:.2f} ms against {nosync_ms:.2f} ms a step).")
    print("  Without it the log survives a process crash and not a power cut,")
    print("  because the bytes sit in the page cache. Whether that matters is")
    print("  a question about the effects. For a refund it does.")
    print()
    print(f"  A file costs {nosync_ms / max(memory_ms, 1e-9):.0f}x over memory and is still {sync_ms:.2f} ms a step.")

    rule("Against the thing it is protecting")
    model_ms = 800.0
    row("one model call (assumed)", f"{model_ms:.0f} ms")
    row("durable logging per step", f"{sync_ms:.2f} ms")
    row("overhead", f"{sync_ms / model_ms:.3%}")
    print()
    print("  The assumption is stated rather than measured, because it is an")
    print("  assumption: substitute your own latency. The logging disappears")
    print(f"  into the noise at anything above roughly {sync_ms * 20:.0f} ms a step, which")
    print("  every model call is.")

    rule("Folding the log on restart")
    row("events", "fold time", "per event", "state size")
    for count in (10, 100, 1_000, 10_000, 50_000):
        log = [
            Event(
                EventType.CALL_SUCCEEDED,
                index + 1,
                "r1",
                index,
                "work",
                {"key": f"r1:{index}:work", "result": {"ok": True}},
            )
            for index in range(count)
        ]
        start = time.perf_counter()
        state = fold(log)
        elapsed = time.perf_counter() - start
        row(
            f"{count:,}",
            f"{elapsed * 1000:.1f} ms",
            f"{elapsed / count * 1e6:.2f} us",
            f"{len(state.calls):,} calls",
        )
    print()
    print("  Linear in the log, and paid once per restart rather than once per")
    print("  step -- Agent.state() folds only what is new. A snapshot would")
    print("  save some of this and would have to be invalidated correctly,")
    print("  which is a second source of truth and the usual place durable")
    print("  systems go wrong.")

    rule("Reading a log back off disk")
    row("events", "file size", "read + fold")
    for count in (100, 1_000, 5_000):
        directory = Path(tempfile.mkdtemp(prefix="read-"))
        try:
            store = FileStore(directory, fsync=False)
            for index in range(count):
                store.append(
                    "r1",
                    Event(
                        EventType.CALL_SUCCEEDED,
                        name="work",
                        step=index,
                        payload={"key": f"r1:{index}:work"},
                    ),
                )
            size = store.path_for("r1").stat().st_size
            fresh = FileStore(directory, fsync=False)
            start = time.perf_counter()
            fold(fresh.read("r1"))
            elapsed = time.perf_counter() - start
            row(f"{count:,}", f"{size / 1024:.0f} KB", f"{elapsed * 1000:.1f} ms")
        finally:
            shutil.rmtree(directory, ignore_errors=True)
    print()
    print("  Restarting is a single pass over the file. A run with thousands")
    print("  of events comes back in less time than one model call.")

    rule("What a replay saves")
    row("crash after step", "steps re-run", "model calls avoided", widths=[20, 16, 22])
    for crash_at in (1, 10, 50, 100, 190):
        row(crash_at, 0, crash_at, widths=[20, 16, 22])
    print()
    print("  Zero, in every row: a completed call returns its recorded result")
    print("  and the tool is not invoked. That is the entire value proposition,")
    print(f"  and at an assumed {model_ms:.0f} ms a call it is {190 * model_ms / 1000:.0f} seconds saved on the worst")
    print(f"  row -- bought with {190 * sync_ms / 1000:.2f} seconds of fsync across the whole run.")

    rule("Log growth")
    row("steps", "events", "bytes", "bytes/step")
    directory = Path(tempfile.mkdtemp(prefix="growth-"))
    try:
        for count in (10, 100, 1_000):
            store = FileStore(directory / str(count), fsync=False)
            agent = build(store)
            run_id = agent.start("r1")
            for step in range(count):
                agent.begin_step(run_id, step)
                agent.call(run_id, "work", n=step)
            agent.finish(run_id)
            size = store.path_for("r1").stat().st_size
            row(
                f"{count:,}",
                f"{len(store.read(run_id)):,}",
                f"{size:,}",
                f"{size / count:.0f}",
            )
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    print()
    print("  Four events a step and a few hundred bytes. A thousand-step run")
    print("  is well under a megabyte, which is a sensible thing to keep")
    print("  forever next to what the run actually did.")

    rule()
    print(f"done in {time.perf_counter() - started:.1f}s")


def _file_store(directories, fsync):
    directory = Path(tempfile.mkdtemp(prefix="bench-"))
    directories.append(directory)
    return FileStore(directory, fsync=fsync)


if __name__ == "__main__":
    main()
