# RNN432

For a swarm run, read the [conductor skill](.agents/skills/rnn432-conductor/SKILL.md).
For one delegated hypothesis, read the [researcher skill](.agents/skills/rnn432-researcher/SKILL.md).
Start in the RNN432 checkout. The [research protocol](swarm/README.md) defines the shared evidence standard.

Workers use separate Git worktrees. Append live plans, observations, negatives and corrections through
`python -m az.swarm`. Only the conductor integrates verified findings into shared files.
For ordinary library changes run `"$SCIENCE" -m az.check` using the protocol environment. For the ledger run `python -m swarm.check`.
