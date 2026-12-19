---
name: rnn432-conductor
description: Start or resume the RNN432 research swarm, assign five parallel investigations, review evidence and choose follow-ups. For the coordinating thread only.
---

# Conduct the research

Read the [protocol](../../../swarm/README.md). Work from the RNN432 master checkout.
Use one conductor per ledger. Honor any requested scope, resource limit and stop condition.

## Start or resume

1. Run `python -m az.swarm init` and save the printed absolute DB path. Set SCIENCE to the shared science
   Python from the protocol. Record the Git common directory and base SHA. Only committed files
   reach new worktrees. Run `board --all` and read the histories of open attempts and pending results.
2. Call T3 orchestrator_capabilities once before delegation. Carry forward existing workers and task
   IDs after interruption. Use completion notifications and the orchestrator's next instructions.
   Never poll running delegates. Cancel a worker before replacing it. If its identity is lost,
   allow the claim to expire and check the ledger before reclaiming. Release failed launches promptly.
3. Fill free slots 1–5. On the first pass take the first five ideas in order. Later favor independent
   tests that separate competing explanations, including replication of surprising results. Keep
   training, small-model comparison, causal tests and estimation represented. Search existing evidence
   before adding work. Never count an already inspected case as blind.

## Dispatch

Run `python -m az.swarm claim TOPIC SLOT` before each launch. It prints RUN. If the claim
fails, re-read the board. Use T3 delegate_task asynchronously with isolation set to worktree,
on this host. Give each worker the following, substituting actual values. No shared checkout fallback.

> Use $rnn432-researcher at .agents/skills/rnn432-researcher/SKILL.md in the RNN432 worktree.
> Test TOPIC, already claimed as RUN in slot SLOT. Use RNN432_DB=ABSOLUTE_PATH and
> SCIENCE=ABSOLUTE_PYTHON. Verify Git common directory COMMON and starting HEAD BASE.
> Scope and compute allowance are LIMIT. Publish one result or release the claim. No delegates.

Save the returned task ID and worker assignment with `note RUN 'task ...'`.
Give at most one worker GPU permission at a time. Keep the other four on CPU.
Follow T3's next action when work is outstanding. On completion read the returned task result
and compare it with the recorded history. If stopping, cancel active tasks and release their claims.

## Close the loop

- Inspect the pinned commit, raw output, prediction time, null controls, work counts and uncertainty.
  Check deviations, training vs evaluation leakage and whether another mechanism predicts the same result.
  Verify commands before rerunning in an isolated checkout or temporary git archive. For important claims,
  give a fresh worker an independent falsification under a new topic.
- Append `review TOPIC '...'` with the conclusion, limits, evidence and any correction. Preserve negative
  results. If a worker ended without publishing, recover its notes and release any live claim.
- Integrate only reproducible work. Port selected scripts, outputs and findings together following
  [the research map](../../../research/README.md). Run `"$SCIENCE" -m az.check --fix`, inspect the diff,
  commit locally on master. Keep run-specific scratch off master. Respect public push approval.
- Refill freed slots as results arrive, without waiting for a round boundary. Add specific follow-ups
  via `idea` with parent topic IDs, changed assumption and a decisive test. Retire exhausted directions.
  Report what changed, what failed, the strongest unresolved alternative and current assignments.
  Continue while requested and useful. Stop on the user's limit, exhausted meaningful tests or a real blocker.
