# Which unit learns to detect a record?

> Changing relative learning rates for the first 2,048 updates switched the eventual positive record detector in 111 of 128 networks.

[Protocol and replay](../../experiments/assignment.py) · [Role definitions](../../az/roles.py) · [Results](../../results/experiments/assignment.txt) · [Measurements](../../results/experiments/assignment.npz)

## Distinguish the receiver, its source and its use

For a positive input weight $a_i$, divide the activation by $a_i$. The resulting unit
outputs the amount by which the input exceeds a threshold set by the previous state.
The **receiver** minimizes the mean squared error of that output against the increase
in the nonnegative running maximum, over all ten positions. This definition picks
one unit even when all fits are poor. Other units can encode a related comparison
with the opposite sign. See the [threshold test](gate_memory.md).

### Intervene before the receiver works

For 128 new 432-weight models (seeds 881000–881127), use only initialization and a
[balanced gradient forecast](formation.md) to update 3,072. Pick the two positive
units $j,k$ with largest $P(h_i>0)/E[(h_i/a_i)^2]$ in the forecast. Integrate
the current Gaussian input conditional on earlier values. This favors units
that often open by a small amount. Neither identity depends on the training batches.

For updates 1–2,048 multiply the Adam step on the input of $j$ by 2 and that of
$k$ by ½. Apply the opposite multipliers to their incoming recurrent rows, excluding
self-connections. Reverse the roles in a paired run with the same data. The control
uses the same multipliers but speeds up both pathways of one unit together. Decay
stays fixed. All subsequent training is ordinary.

Score +1 if $j$ wins, −1 if $k$ wins and 0 otherwise. Preference is half the
difference of scores between opposite runs. Entries are means across starts.

| Learning rates for the first 2,048 steps | Preference at 16,384 | At 65,536 |
|---|---:|---:|
| Input faster, recurrence slower | .625 | .621 |
| Both faster | .051 | .074 |
| Input faster alone | .512 | — |
| Recurrence faster alone | −.461 | — |
| Rescale units with initial logits fixed | .066 | — |

The long-run contrast is .547 with a paired 95% interval [.422, .672]. Reversing
the opposed changes switched the winner in 111/128 starts. This measures identity.
It does not imply a gain in accuracy or an irreversible commitment at step 2,048.

### When can we name the strongest connection?

In ordinary runs the selection score at step 2,048 picks 93/128 final receivers.
Only 16 of the eventual receivers already have mean opening-probability error below .10.
Before training, selecting by the step 4,096 forecast gets 77, an equal-cost iid
forecast gets 70 and the largest initial input weight gets 31.

Given the **actual** weights at each age, send a single positive pulse, then zeros.
Choose the unit whose next nine thresholds stay closest to the pulse. For that
receiver, rank incoming edges by mean squared contribution over those nine delays.
For the reference source at 65,536, change just the largest of the first nine
inputs by [conditional quantile reflection](gate_memory.md). Select the largest
mean squared change in an incoming contribution at position ten.

| Available weights | Pulse finds receiver | Largest input weight | Pulse finds source given true receiver |
|---|---:|---:|---:|
| 4,096 | 106/128 | 100/128 | 15/128 |
| 32,768 | 126/128 | 121/128 | 77/128 |
| 65,536 | 126/128 | 122/128 | 118/128 |

The early advantage over largest input is uncertain [−3.1, +12.5 percentage points].
The receiver is identifiable much earlier than its strongest source under these tests.

### Test what the self-connection does

Remove its self-connection **only at position ten**. When input nine is largest
and ten is second, mean accuracy falls from .886 to .381 in ordinary runs. Across
ordinary and both opposed treatments the drop is .566 [.527, .606]. With the top
two positions reversed it is .058, and on iid inputs .021. Subtracting the same
weight from a different diagonal costs .475 less on the first challenge and
.250 more on iid inputs. The effect is specific to this ordering.

## Output columns steer future detectors

In 96 separate starts (885000–885095), choose two candidates from the actual
weights at updates 1,024, 4,096 and 8,192. Exchange any subset of five blocks
between them, including their Adam state. The blocks are input, incoming from
the other 14, outgoing to those 14, internal 2×2 recurrence and readout.
Repeat after normalizing the two activation scales. A weight multiplier $g$
transports first and second gradient moments by $1/g$ and $1/g^2$.

The normalized readout exchange preserves every current hidden state. After
1,024 further updates it changes the signed assignment in .260 [.208, .313]
of cases. The normalized input exchange changes .017. Accuracy under the explicit
readout exchange falls 2.25 percentage points on average. A complete permutation
only relabels units in exact arithmetic. Inferring the readout swap by this symmetry
gave identical signed assignments in all 288 cases. Float32 accuracy estimates
differed by .082 percentage points on average and at most .732.

| Starting age | Forecast the signed assignment 1,024 updates later | Keep the immediate assignment |
|---|---:|---:|
| 1,024 | .821 | .602 |
| 4,096 | .732 | .643 |
| 8,192 | .606 | .606 |

These forecasts integrated 180 examples per four updates, pooled across all
subsets and both scalings. The gain .103 [.077, .130] missed the registered
lower bound of .09. Intervals throughout are pointwise, resampling whole starts.

Run `python -m experiments.assignment` with the science interpreter to score
the saved measurements. Use `--check` for the 288 exchanges, `--replay 0` for
one complete set of short paired trajectories or `--long 0` for the first
ordinary and opposed learning-rate pair. Ledger entries #1293, #1306, #1434,
#1617, #1866, #1901 and #1932 contain the designs, controls and tests.

## Does the largest delayed signal deserve special protection?

[Matched edits](../../experiments/matched_edits.py) · [Results](../../results/experiments/matched_edits.txt) · [Paired counts](../../results/experiments/matched_edits.npz)

An earlier comparison (#1764, #1823) found large damage from editing the edge
carrying the largest delayed pulse signal. Its sender was also more active.
The follow-up (#1896, #1945) used fresh edits on 144 previously studied final
models, seeds 2160048–2160191. The receiver has the best positive pulse fit.
Rank its 15 other senders by RMS contribution after one to eight zeros.
Let $s_k$ be the RMS activation of sender $k$ over nine prefixes of 4,096 iid rows.

Edit one edge at a time in both directions. Measure how often correctness
changes, averaging the two signs over the same 524,288 independent inputs.
Compare the top sender $j$ with the bottom seven, pooling over models.

| Edit to the coefficient from sender k | Top / weak | 95% interval |
|---|---:|---:|
| Same magnitude for all, ±.05 $a_c/s_j$ | 1.727 | [1.604, 1.862] |
| Same RMS threshold shift, ±.01 $a_c/s_k$ | .984 | [.959, 1.010] |
| Same RMS threshold shift, ±.05 $a_c/s_k$ | .992 | [.967, 1.018] |

This matches the direct shift on original states. Subsequent recurrent effects
can differ. At .05, pulse strength orders pairs of senders correctly 50% of the
time. Weighting standardized activity by input density at the threshold gives
78%. Propagating the perturbation through the gates gives 84%, close to 83%
from weighting by the probability of opening alone.

For **signed accuracy change**, [rank refinement](../angles/integration.md)
uses the same grid before and after each edit. At .9, 1.8, 3.6 and 7.2 million
operations per side, its reference-corrected MSE is .275, .201, .189 and .192 of
paired iid at .01, and .567, .325, .268 and .268 at .05. Design examples are
separate from estimation work. At .05 and the largest budget it orders mean
accuracy losses correctly for 90.6% of pairs. These are arithmetic comparisons.

Run `python -m experiments.matched_edits` to score, `--check` to rebuild every
design or `--replay 48` for all 91 models at the first index, including references.
