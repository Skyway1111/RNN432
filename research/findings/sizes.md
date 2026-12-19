# The same intervention across three sizes

> Two tiny seeds stay at chance. The best 32-weight run changes its answer on 0.98% of reflected inputs, the best 432-weight run on 4.73%.

[Experiment](../../experiments/shift_reflection.py) · [All checkpoints and seeds](../../results/experiments/shift_reflection.txt)

Subtract twice the sequence mean from every input. This reflects the vector across the zero-mean
hyperplane. It preserves the Gaussian law, every rank and every gap. A changed answer proves that
the decision depends on an offset the target ignores. Agreement alone could mean a constant predictor.

CPU float64, 65,536 paired draws per size, shared across seeds and times. Accuracy uses the first
input in each pair. These are sample proportions. Zero observed disagreements gives no proof of invariance.

| Width, length | Final accuracy range | Best sampled seed | Disagreement on that seed at 2²⁴ → 2³⁰ |
|---|---|---|---|
| 2, 2 | 50.20–99.99% | 2 | 0.168% → 0 observed |
| 4, 3 | 75.77–98.41% | 0 | 2.27% → 0.98% |
| 16, 10 | 88.11–94.88% | 2 | 14.71% → 4.73% |

At width 2, s0 and s4 score 50.20% with zero observed disagreements at every checkpoint.
At width 4, s3 disagrees more than s2 despite 14 points higher accuracy. At width 16, all five improve
on both measures from warmup's end to the finish. Width and task length vary together, so this comparison
cannot isolate the effect of width.

## A loss-preserving change moves accuracy by 37.5 points

[Angular calculation](../../experiments/tiny_sectors.py) · [All 60 tiny checkpoints](../../results/experiments/tiny_sectors.txt)

At length two, second-largest means **minimum**. Negate the input weights and swap the readout rows.
On the negated input the new model has exactly the old hidden states, with both logits and target
swapped almost surely. The Gaussian input law is unchanged. Population cross-entropy is identical.
Argmax returns class 0 on an exact tie under either labeling, so accuracy can change.

| Tiny final seed | Logits tied | Accuracy | Mirrored accuracy |
|---|---|---|---|
| s0 | 62.4974% | 50% | 87.4974% |
| s1 | 0% | 99.9899% | 99.9899% |
| s2 | 0% | 99.9923% | 99.9923% |
| s3 | 62.5277% | 87.4723% | 50% |
| s4 | 62.4923% | 50% | 87.4923% |

The bias-free recurrence is positively homogeneous. Fix the first coordinate to ±1 and split the
second at every gate root, input tie and logit crossing. The margin is linear on each sector.
Rational arithmetic determines the boundaries and signs exactly for the stored weights. Each
interval (a,b) has Gaussian mass (atan b − atan a)/(2π), evaluated numerically.

At all archived steps for s0 and s4, no open sector favors class 1. Continuity excludes a strict
win on any boundary too. Their **decisions are constant**, although their confidence varies.
For s2 both classes win strictly at every saved step. This says nothing about unsaved steps.
A training theory must predict the tie regions and sign of the surviving comparison. Comparing
accuracy alone confounds what the optimizer learned with a convention at inference.

[Predicting one-sided comparisons](basins.md) tests the sign of the surviving class on new training runs.

## Reproduce

In the [science environment](../../swarm/README.md), run `python -m experiments.shift_reflection` and
`python -m experiments.tiny_sectors`. [checkpoint](../../az/zoo.py) takes a seed, sequences
seen (0 and powers 20 through 30) and (width, length). [logits and trace](../../az/model.py) support
all sizes. Estimator costs in [benchmarks](../../benchmarks.md) are specific to width 16.
ARC's separate example has no published trajectory here.

[AlgZoo](https://github.com/alignment-research-center/alg-zoo/tree/4433f505a90e85a37d35d34f80f6cccf4a37cef4)
selects the best of five by default. We include all five. The published
[training loop](https://github.com/alignment-research-center/alg-zoo/blob/4433f505a90e85a37d35d34f80f6cccf4a37cef4/alg_zoo/training.py)
uses Gaussian batches of 1,024, second-argmax cross-entropy, bias-free ReLU recurrence and AdamW
(weight decay 0.001) for 2²⁰ updates. At step t the rate is
0.04/√width × min(t/2¹⁴, 1) × max(0.01^(2t/2²⁰), 0.01).
Shortening training changes the decay schedule. Reusing the seed on different hardware need not
reproduce a published run. The archives contain parameters only, without optimizer state.
