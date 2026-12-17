# durable-agent

Event-sourced LLM agents that survive the process they started in: append-only logs, honest recovery from in-doubt effects, and human-in-the-loop approvals.

[![CI](https://github.com/ayesha-akram-dev/durable-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ayesha-akram-dev/durable-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-161-brightgreen)
![Dependencies](https://img.shields.io/badge/dependencies-none-lightgrey)

A durable agent is not an agent with a save button. Its history is the source of truth and its in-memory state is a projection of that history — which is the only arrangement that can tell *never started* from *finished* from the one case that matters: **started, and nobody knows**.

That case has no correct universal answer, and a framework that silently picks one is the problem. This library makes it a declaration on the tool and escalates by default.

Pure standard library. No database, no broker, no dependencies.

---

## The question this exists to answer

> The process died somewhere between "issue the refund" and "record that the refund was issued." What now?

`bench/bench_crash.py` runs a three-step workflow — look up the ticket, refund £42, email the customer — then kills the process after **every event in the log** and again after **every byte**, and counts what happened to the refund. The remote service is seeded with the effects the truncated log says were already *requested*, because a request is written before the call is made: the worst case, and the only one worth designing for, is that every requested call reached the service.

The log of one clean run is 11 events, so there are 11 places to die:

| Crash after | Outcome | Lookups | **Refunds** | Emails |
|---|---|---|---|---|
| 1 | completed | 1 | 1 | 1 |
| 3 | completed | 2 | 1 | 1 |
| 5 | completed | 1 | 1 | 1 |
| **6** | **stopped for a human** | 1 | **1** | 0 |
| 7 | completed | 1 | 1 | 1 |
| 9 | completed | 1 | 1 | **2** |
| 11 | completed | 1 | 1 | 1 |

The refund column never moves. Event 6 is `call_requested` for the refund with nothing after it — the log says the refund was about to happen and nothing says whether it did — so the run stops and asks. The lookup is retried freely at event 3 and the email is sent twice at event 9, because both were *declared* safe to repeat.

### The same crashes with "just retry on restart"

Declare every tool idempotent, which is what most agent frameworks do by default:

| Crash after | Outcome | **Refunds** |
|---|---|---|
| **6** | completed | **2** |

Nothing stops, every run completes, and the customer is charged twice. That is the entire difference, and it costs one line of policy.

### What the four combinations actually give you

| Configuration | Runs stopped for a human | **Duplicate refunds** |
|---|---|---|
| ask on doubt, service ignores keys | 1 | **0** |
| ask on doubt, service honours keys | 1 | **0** |
| retry always, service ignores keys | 0 | **1** |
| **retry always, service honours keys** | **0** | **0** |

The bottom row is the configuration everyone wants: retry freely, never ask, never double-charge. It is only available because the **service** collapses the duplicate — and it works here because the key is derived from the run and the step rather than from a counter or a clock, so a replay sends the *same* key. A key that changes between attempts gives a remote service no way to recognise the duplicate, which is why "we send an idempotency key" so often prevents nothing.

### A human answering the question

| Answer | Refunds issued across 11 crash points | Runs completed |
|---|---|---|
| yes, do it again | 12 | 11 of 11 |
| no, leave it | 11 | **10 of 11** |

Saying no leaves that run unfinished, and that is correct: **a denial is binding**. The workflow reaches the same line again and the call raises `Declined` rather than quietly happening.

That was a real bug this table found. Originally `resume(ask=...)` recorded the denial and then the workflow re-requested the call — `has_completed` was false, because the call had *failed* rather than succeeded, so the effect happened anyway. A "no" that the next loop iteration overrules is not a no.

### Crash mid-write, after every byte

| | |
|---|---|
| Byte positions tried | 1,695 |
| Logs that failed to load | **0** |
| Fully-written events lost | **0** |

A torn final line is dropped on read and *truncated before the next append*. Appending onto a half-written line concatenates the new event onto the broken one, which destroys the first thing the recovered run tries to record — the one write you least want to lose.

---

## Three answers, declared by the effect

```python
from durable_agent import OnDoubt, ToolPolicy

ToolPolicy("search_tickets", idempotent=True)              # RETRY
ToolPolicy("log_metric", on_doubt=OnDoubt.ABANDON)         # ABANDON
ToolPolicy("issue_refund", idempotent=False)               # ASK
```

| | When | Cost of being wrong |
|---|---|---|
| **RETRY** | The effect is idempotent, or the tool takes an idempotency key. | None. |
| **ABANDON** | Not idempotent, not important. Skip it, record the gap, carry on. | A missing metric. |
| **ASK** | Not idempotent and it matters. Stop; a person decides. | A minute of someone's time. |

The default for an undeclared tool is **ASK**, because the costs are asymmetric: a needless question wastes a minute, a duplicated refund costs money and trust. An undeclared tool also says so — `"no policy declared for this tool"` rather than claiming the tool asked to be escalated, because those are different messages to the person reading them.

A call that has already been attempted `max_attempts` times escalates whatever its policy says. An idempotent call that has failed three times is not a retrying problem any more.

---

## Install

```bash
pip install git+https://github.com/ayesha-akram-dev/durable-agent.git
```

## Use

```python
from durable_agent import Agent, FileStore, NeedsDecision, OnDoubt, ToolPolicy

agent = Agent(store=FileStore("runs/"), require_approval={"issue_refund"})
agent.register("search_tickets", search, policy=ToolPolicy("search_tickets", idempotent=True))
agent.register("issue_refund", refund, policy=ToolPolicy("issue_refund"))
agent.register("send_email", email, policy=ToolPolicy("send_email", on_doubt=OnDoubt.ABANDON))

run_id = agent.start(customer="C-9")
agent.begin_step(run_id, 1)
tickets = agent.call(run_id, "search_tickets", customer="C-9")
```

Every tool gets an `idempotency_key` keyword, stable across replays:

```python
def refund(idempotency_key, amount):
    return stripe.Refund.create(amount=amount, idempotency_key=idempotency_key)
```

After a crash, in a new process:

```python
for run_id in agent.unfinished():
    try:
        state = agent.resume(run_id)
    except NeedsDecision as needed:
        for resolution in needed.resolutions:
            print(resolution)      # issue_refund: ask (not declared idempotent …)
        continue
    carry_on(run_id, state)
```

Or hand the decision to a person:

```python
agent.resume(run_id, ask=lambda resolution: prompt_an_operator(resolution))
```

`resume` is safe to call twice, and calling it on a finished or clean run changes nothing.

## Approvals

`require_approval={"issue_refund"}` stops the run *before* the call, per call rather than per tool:

```python
try:
    agent.call(run_id, "issue_refund", amount=4200)
except NeedsApproval as waiting:
    notify_an_operator(waiting.name)        # the run is parked in its log
# ... hours later, in another process:
agent.approve(run_id, waiting_name)
agent.call(run_id, "issue_refund", amount=4200)   # now it happens, exactly once
```

Approving step 2 does not approve step 5 — a £10 refund earning blanket consent for a £10,000 one is the failure mode. The log is ordered, so a grant after a denial wins, and the parked run costs nothing while it waits.

## Performance, and three things that were wrong

| Store | 50 steps | 200 steps | 800 steps |
|---|---|---|---|
| memory | 0.019 ms/step | 0.018 ms/step | 0.021 ms/step |
| file, fsync off | 0.740 ms/step | 0.644 ms/step | 0.626 ms/step |
| **file, fsync on** | **1.673 ms/step** | **1.486 ms/step** | **1.463 ms/step** |

Flat per step at every size — which is the point of the table, and it took three fixes:

1. **Append re-read the whole log** to find the next sequence number. O(n) per append, O(n²) per run. Now a cached tail keyed on the file's size and mtime, so a log rewritten underneath us still invalidates it.
2. **`Agent.state()` re-folded the whole log on every call** — 103 whole-file reads over a 100-step run. Now the projection folds only what is new, and is dropped whenever the log turns out shorter than the projection.
3. **Reading "what is new" reopened the file.** `_io.open` was **88% of the run's time at 7 ms a call** — fifteen times the `fsync` it existed to support. Reopening a file that was just written is expensive. Recent events are now served from the tail this store wrote and fsynced.

A 200-step run went from **6,400 ms to 300 ms**. Before the fixes, `fsync` measured as **1.0×** — completely hidden by the read amplification. It is now **2.3×** (1.49 ms against 0.64 ms a step), which is the real trade:

> Without `fsync` the log survives a process crash and not a power cut, because the bytes sit in the page cache. Whether that matters is a question about the effects. For a refund it does.

Against an assumed 800 ms model call, durable logging is **0.19% overhead**. Substitute your own latency — the assumption is stated rather than measured. And what it buys:

| Crash after step | Steps re-run on resume | Model calls avoided |
|---|---|---|
| 10 | **0** | 10 |
| 100 | **0** | 100 |
| 190 | **0** | 190 |

Zero in every row: a completed call returns its recorded result and the tool is never invoked. On the worst row that is **152 seconds saved for 0.28 seconds of fsync**.

Restarting is a single pass: a 5,000-event log reads and folds in 44 ms. Logs grow at about 477 bytes and four events per step, so a thousand-step run is under a megabyte — cheap enough to keep forever beside what the run actually did.

## Design notes

**No snapshots.** Folding is 1.2 µs an event and is paid once per restart, not once per step. A snapshot would save some of that and would need invalidating correctly, which is a second source of truth and the usual place durable systems go wrong.

**`fold` is pure.** The same events always give the same state and nothing in it touches the outside world. Every prefix of a log folds to something sensible, which is tested at every cut point and every byte — because a prefix is exactly what a crash leaves behind.

**Failure is an answer; only silence is doubt.** A recorded `call_failed` is not in doubt. A `call_requested` with nothing after it is.

**Append-only, with no update and no delete.** Nothing can be appended after a run ends, and the error names the run and the event rather than failing quietly.

**A JSON log cannot hold everything.** A tuple returned by a tool comes back as a list on replay, and an un-encodable object comes back as its `repr`. Both are tested, because a caller writing `a, b = result` will not find out until it crashes.

## Tests

161 tests on Python 3.10 through 3.13. Both benchmarks run in CI, so the tables above are regenerated on every commit.

```bash
pytest -q
ruff check .
python bench/bench_crash.py
python bench/bench_cost.py
```

Four things in this repository exist because a test or a benchmark contradicted the code:

- A human saying "no, do not retry" was ignored, because the workflow re-requested the call and `has_completed` was false. `Declined` makes a denial binding.
- The default policy claimed the tool had *declared* `on_doubt=ask` when nothing had been declared. Two different messages to a person; now it says which.
- Appending after a torn write concatenated onto the broken line, destroying the new event as well as the old one. The log now heals its tail before appending.
- The cost benchmark reported `fsync` at 1.0×, which is impossible. Chasing that found all three performance defects above, and a 21× speed-up.

## License

MIT
