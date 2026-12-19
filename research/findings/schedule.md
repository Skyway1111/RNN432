# What survives a change in the order of training steps?

> From update 8,192 the two-gate equations predicted the final ten weights with 0.032% of the squared error of keeping them fixed.
> Reordering the same step sizes almost doubled the error rate temporarily. The difference in weights lasted much longer.

[Equations](overlap.md) · [Dynamics](../../az/centers.py) · [Schedule](../../az/step_order.py) ·
[Training](../../az/step_order.cpp) · [Test](../../experiments/step_order.py) ·
[Measurements](../../results/experiments/step_order.txt) · [Per-start data](../../results/experiments/step_order.npz)

## Forecasting one million updates

In 68 of 96 fresh starts, by update 8,192 the two units had opposite input signs, correctly oriented
readouts and overlapping gates at both true decision boundaries. We enrolled all 68. None lost
orientation. The results below condition on this early geometry. They say little about the other 28 starts.

For each input sign, the score difference changes at rate $S=A+B$ in the overlap. The positive
unit contributes fraction $f=A/S$. A batch pushes the boundaries off target, then later batches
push them back. Both the direction of this restoring force and Adam's estimated gradient variance
vary with the weights. Averaging these fluctuations produces motion even along directions that
preserve the decisions. The [forecast](overlap.md) includes both effects.

We froze predictions before drawing the remaining batches. They use the cut weights, Adam state,
input law and schedule. Integrate the slow drift in blocks of at most 256 updates. For each of
14 checkpoints, average the exact Gaussian error over the last 2,048 steps. To predict how far
a boundary moves in one step, work in each restoring mode of strength $d$. At stationarity its
mean squared step is $2d(1-β_1)/(1+β_1)$ times its variance. Sum over modes.

| Ordinary training | Measured | Forecast |
|---|---:|---:|
| Combined slope at 16,384 | 170.45 | 169.63 |
| Combined slope at 131,072 | 287.43 | 284.09 |
| Combined slope at 1,048,576 | 435.49 | 434.98 |
| Final errors per 10,000 inputs | 0.935 | 0.945 |
| Final standard deviation of $f$ across starts | .29069 | .29046 |

Across checkpoints the mean absolute relative errors of the pooled slope, risk and squared step
were 0.68%, 4.54% and 1.36%. Omitting the curvature correction increased the slope error to
7.38%. Dropping the variance feedback increased it to 18.12%. Curvature mattered much less for
predicting the risk alone.

Final squared error summed over all ten weights and starts was .000318 times squared movement
from the cut. The pointwise 95% interval resampling starts was [.000156, .000517].
Absolute error in $f$ averaged .00510. Its squared error was .00257 times that of holding the
cut fraction fixed and .00309 times an eight-fold linear prediction of changes from the cut weights.

## Change the schedule, keep the examples

Use exactly the same batches in all branches. Reverse the learning rates on zero-based updates
16,384 through 131,071 or replace them by their mean. Both preserve the sum of rates. A clock
based only on integrated step size predicts no difference once the schedules rejoin.

| Update | Reversed minus ordinary slope | Error ratio | Predicted slope difference | Predicted error ratio |
|---:|---:|---:|---:|---:|
| 32,768 | +16.53 | 0.6678 | +17.69 | 0.6546 |
| 131,072 | -66.35 | 1.7834 | -67.60 | 1.8313 |
| 139,264 | -38.39 | 1.0226 | -38.39 | 1.0155 |
| 262,144 | -1.80 | 0.9992 | -1.70 | 0.9990 |
| 1,048,576 | -0.54 | 0.9992 | -0.42 | 0.9992 |

At 131,072 the flat schedule lay between the other two, with a slope deficit of 33.04 and
1.380 times ordinary error. For both edited schedules together, the forecast missed .62% of
the squared change in the ten weights then, and 1.15% at 139,264. We continued the
reversed and ordinary schedules to the final step. Their difference was harder to predict, with
27.4% of the squared change left unexplained.

## Testing the simplest explanation for the remaining difference

At the final step ordinary and reversed runs differed by .304 RMS per weight even with nearly
equal error. A positive scaling $g_i$ of each hidden unit leaves all logits unchanged if we
multiply its input weight by $g_i$, the recurrent entry $R_{ij}$ by $g_i/g_j$ and readout
column $i$ by $1/g_i$. We predicted this symmetry would explain most of the difference.

At 262,144 we rescaled the ordinary branch to match the reversed branch's input gains.
Transform the two gradient moments by the inverse weight multipliers and their squares.
Continue training on the same batches. Squared distance to the final reversed weights,
relative to leaving the ordinary branch alone, was

| Intervention | Relative squared distance | Pointwise 95% interval |
|---|---:|---:|
| Match input gains | .730 | .463–.901 |
| Scale the other way, equal initial weight displacement | 1.867 | 1.547–2.362 |
| Change only the moments | .998 | .996–.999 |

Matching gains missed the predicted ceiling of .40. The opposite move missed the required
lower confidence bound of 1.70. Even using the **final** gains, rescaling removed a median
94% of the squared distance but increased pooled distance by 6.2%, missing the third prediction.
A few large readout discrepancies outweighed many good fits. Overall 22 of 25 pointwise tests passed.

In a follow-up calculation using the endpoints, also transferring the final slope fraction $f$
removed 99% of pooled squared distance. This reconstruction uses knowledge of the destination.
A causal test must choose the transfer earlier and continue training.

Run `python -m experiments.step_order` for the saved panel or add `--replay` to recompute
the forecasts and train every branch. Seeds 3,330,000–3,330,095 use independent initial and future
PCG64 streams. A separate sector calculation agreed at all 3,536 stored checkpoints. Replaying two
full trajectories and checking 104 final updates across branches with PyTorch gave a maximum
absolute error below $4·10^{-15}$ in the weights and optimizer moments.

## Transferring the history before the destination is known

[Intervention and replay](../../experiments/schedule_memory.py) ·
[Results](../../results/experiments/schedule_memory.txt) · [States](../../results/experiments/schedule_memory.npz)

Repeat the schedule reversal on seeds 3340000–3340159. Enroll the 112 with
both boundaries inside the overlap at 8,192. At 262,144 take the **ordinary**
learner and change its two input gains and the fraction $f$ of comparison slope
carried by the positive unit. Rebuild the weights to keep the two cutoffs, the
total slope and both overlap heights fixed. This preserves all current decisions.
Outside the overlap it can change the margins.

Choose the three coordinates by copying them from the reversed learner, by
minimizing the distance to its current weights or by minimizing the **forecast**
distance at 1,048,576. The last two use local Gauss–Newton steps in log gains
and log slope odds. Neither sees the remaining batches. Train all branches on
those same batches. Compare pooled final squared distance to the reversed learner
as a fraction of the ordinary-to-reversed distance.

| Transfer at 262,144 | Fraction left | Pointwise 95% interval |
|---|---:|---:|
| Input gains only, with moment rescaling | .72235 | [.45831, .89488] |
| Slope fraction only | .52921 | [.41375, .70570] |
| Both, with moment rescaling | .03306 | [.02566, .04396] |
| Both, keeping ordinary moments | .03378 | [.02624, .04493] |
| All four readout weights | .08811 | [.07724, .10350] |
| Choose only gains by forecast | .07025 | [.04293, .08845] |
| Choose all three for current proximity | .006098 | [.004582, .008226] |
| Choose all three for final proximity | .000477 | [.000377, .000625] |

The last edit starts **8.98 times farther away** in squared distance than optimizing
for current proximity. It ends at .078 [.069, .092] times that alternative. Even
the worst individual residual is .00147 or less of its original squared distance.
The effect concerns weights within a stable comparison. The two unedited schedules
already have very similar final error.

Run `python -m experiments.schedule_memory` for the paired analysis or add
`--replay 0` to regenerate the first eligible trajectory from initialization,
rebuild the interventions and forecasts, then replay all twelve continuations.
Ledger #1958 records the tests and baselines.
