---
name: rnn432-researcher
description: Execute one assigned RNN432 experiment in its own Git worktree with an existing ledger claim. Use for an individual swarm worker, never to coordinate or spawn agents.
---

# Test one hypothesis

Read the [protocol](../../../swarm/README.md). Start in your isolated RNN432 worktree.
Use the supplied absolute RNN432_DB, SCIENCE interpreter, TOPIC and RUN in every shell.
Verify `git rev-parse --path-format=absolute --git-common-dir`, `git rev-parse HEAD` and
`python -m az.swarm path` against the assignment. Check `board` for your live RUN and read
`history TOPIC`. Report any mismatch to the conductor. Never initialize a replacement ledger.

1. Search the ledger and [existing research](../../../research/README.md) including parked failures.
   Identify the simplest rival explanation. Specify what you can deduce from the weights and
   what you must measure. Treat existing results as development data.
2. Before testing, append `plan RUN '...'` with prediction, falsifier, quantitative endpoint,
   control, split, seeds and budget. Mark exploratory work explicitly. A changed prediction
   requires a new topic. Start with the cheapest failing check.
3. Put code and outputs under `runs/RUN/` in your own worktree. Use `PYTHONPATH=.` for scripts.
   Limit CPU threads and hide CUDA unless assigned the GPU. Keep caches private. Do not edit shared
   indexes, evidence files, seed data or master. Append `note RUN '...'` for milestones and at
   least every 20 minutes. Split long runs so the lease can be renewed. Stop on lease rejection.
4. Save raw output to `runs/RUN/result.txt`. Include model identifiers, inputs, seeds, uncertainty,
   actual cost, failed checks and exclusions. Rerun a decisive check. Commit the run locally.
   Publish via `finish` with a runnable command, verdict, cost, main measured effect and caveat.
   If blocked, leave recovery details with `release`. A negative result is a finished experiment.
5. Return topic, attempt, commit, evidence path, prediction vs observation and the strongest next
   discriminating test. Flag anomalies. Do not spawn delegates, change another claim or push.
