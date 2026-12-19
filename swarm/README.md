# RNN432 research swarm

One conductor, five workers on the same machine. Start a thread in this checkout with

> Use $rnn432-conductor. Keep five independent investigations running until I stop you.
> Test why the mechanisms emerge during training, how they transfer across sizes, and what they predict under intervention.

If the client doesn't discover project skills, point it to the [conductor](../.agents/skills/rnn432-conductor/SKILL.md).
The [worker](../.agents/skills/rnn432-researcher/SKILL.md) runs one registered test. The conductor
resumes on task completions. Restart with the same prompt after a session interruption.

## What would count as understanding?

Given the task, architecture and optimizer, predict a distribution over learned algorithms.
Given only final weights, recover a computation that predicts decisions, failures and the effects of edits.
[ARC's open problem](https://www.alignment.org/blog/ambitious-mechanistic-estimation/#fn60)
permits messy internal quantities. Define each by its update rule and causal consequences.

| Claim | Evidence needed | Current reference |
|---|---|---|
| Training selects a mechanism | Before fresh runs predict which seeds or recipes change a transition, then intervene on training with matched controls. | [Observed emergence](../research/findings/training.md) |
| A state carries the computation | Derive the state and readout from weights. Substitute matched states across prefixes and predict unseen continuations, including failures. | [Core and satellites](../research/findings/circuit.md) |
| The mechanism generalizes | Check exact small cases, unsuccessful seeds, equivalent neuron rescalings and permutations, then the distributed models. Separate width from length. | [All 180 checkpoints](../research/findings/sizes.md) |
| The state is causally used | Predict signed effects of new edits and targeted rescues. Include equal-size sham edits and off-distribution checks. | [Single-weight effects](../research/findings/whatif.md) |
| It explains performance | Integrate the predicted decision regions. Beat iid at matched arithmetic and isolate which mechanism helps against cheaper controls. | [Scores](../benchmarks.md) and [failure modes](../research/angles/race.md) |

Keep these claims separate. Probe fits are correlations. A successful edit can show necessity without
identifying the computation. An aggregate win against iid can hide cancellation across seeds.
For a new estimator freeze code and noise seeds before opening truth. Separate setup, advice, per-model
work and reference error. Report MSE ratios by base and budget, intervals, wall time and the best
simpler control. QMC is a control. Full surprise accounting is a separate objective.

## Local setup

Coordination uses Python 3.11+ and Git. From the repository root, run once per clone

```sh
export RNN432_DB="$(python -m az.swarm init)"
export SCIENCE="$(git rev-parse --path-format=absolute --git-common-dir)/science/bin/python"
python -m az.swarm board --all
```

If the shared interpreter is missing, install once with uv. Choose `cpu` in place of `cu128` on CPU hosts.

```sh
uv venv --python 3.12 "${SCIENCE%/bin/python}"
uv pip install --python "$SCIENCE" --torch-backend cu128 numpy==2.5.5 scipy==1.18.1 torch==2.11.0
```

Workers use `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''`.
For the one GPU allocation, leave CUDA visible and use `flock -n "$RNN432_DB.gpu" "$SCIENCE" ...`.
A busy lock means defer GPU work. Git worktrees share the database, interpreter and pinned commits.
Avoid network filesystems. Separate clones start with [the same evidence and queue](seed.json)
and independent histories. All worktrees must share a Git common directory.

## Ledger

Prefix commands below with `python -m az.swarm`. Only `init` creates a ledger. It seeds missing topics.
Read [the research map](../research/README.md) and [parked work](../parked/README.md) for deeper context.

| Command | Effect |
|---|---|
| `path`, `board [--all]` | Locate the DB or see live, expired, open and pending work. Include reviewed topics with `--all`. |
| `history TOPIC`, `search TEXT` | JSON lines in event order, with Unix timestamps. An empty search returns everything. |
| `idea TOPIC 'hypothesis and decisive test'` | Add a unique slug. Mention related slugs so searches find the chain. |
| `claim TOPIC SLOT` | Reserve one topic and one slot (1–5) atomically. Returns a fresh RUN. |
| `plan RUN 'prediction, falsifier, controls, seeds, cost'` | Register once before measuring. |
| `note RUN 'progress or task ID'` | Append progress. Each plan or note resets the one-hour lease. |
| `release RUN 'reason and recovery details'` | Return an interrupted attempt to the queue. |
| `finish RUN refuted 'effect and limits' --command '...' --cost '...'` | Publish a supported, refuted, mixed or inconclusive result with committed evidence. |
| `review TOPIC 'verification or correction'` | Append an assessment to a known or finished topic. Use a fresh idea for retests. |
| `backup /absolute/new.sqlite3` | Take a consistent local snapshot to a new path. |

SQLite serializes each check and insert in one immediate transaction. Expired attempts cannot renew,
publish or release replacements. A reclaim leaves the previous record intact. Workers cooperate through
the CLI. Anyone with filesystem access can still modify local files. Use `python -m swarm.check` for a
disposable concurrency and recovery test.

Publish from a clean worktree with raw `runs/RUN/result.txt` committed. A finish pins the commit under
`refs/rnn432/RUN/SHA` so it survives worktree cleanup. Use `git show SHA:runs/RUN/result.txt`.
Keep both the SQLite backup and Git objects. After a snapshot, `git bundle create /new/path.bundle --all`
captures local refs. To recover, restore missing refs from the bundle and set `RNN432_DB` to an absolute
path to a working copy of the snapshot. Stop old workers before switching ledgers. Live records and refs
are local. Only conductor-curated findings enter the published account.
