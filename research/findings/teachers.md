# Two teachers that never agree

> With disjoint labels, 432-weight runs agreed on 97.97% of weight directions at update 512. The 32-weight runs agreed on 56.05%.
> At length three a forecast from initialization located the first sustained preference for the wrong rule in 29 of 32 runs.

[Labels and forecast](../../az/teachers.py) · [Training experiment](../../experiments/wrong_teacher.py) · [Results](../../results/experiments/wrong_teacher.txt)

## Keep every single-input clue

Let M > S > T > V be the four largest Gaussian quantiles Φ(xᵢ). Use V = 0 with
three inputs. Each teacher names a position.

| Teacher | Answer |
|---|---|
| N | S, the runner-up |
| Z | M if 1−M > T−V, otherwise T |
| C | Whichever of M and T remains |

Z is always wrong on N. Yet given **any single input** it gives exactly the same
probabilities for **all** the labels. For that position, at quantile u the probability
is (n−1)(1−u)uⁿ⁻². The rest is divided equally. Unlike the [soft version](utility.md),
each training row has a single hard label.

To see why, fix the top three positions and everything below them. Their unordered
quantiles are independent uniforms on (V,1). Around the midpoint b = (1+V)/2, C is
the most distant of the three. Reflect just C about b. This preserves probability,
leaves C unchanged, and exchanges the other two labels N and Z. Given one observed
position, use this pairing whenever it is outside C. If it is C, it never wins under
either rule and the other positions are exchangeable.

This forces equal expected cross-entropy for every integrable sum of single-input
logits. Pairwise information can separate the rules. Give position i score

$$f_i=-3u_i-2\sum_j (u_j-u_i)_+.$$

The slope in a candidate value u is 2k−3 with k larger values. Hence S wins
strictly with probability one. Any probability target matching even its own
coordinate conditional on each input pair would have the same expected score as
N, forcing the target to equal N almost surely.

## Where training diverges

The [experiment](../../results/experiments/wrong_teacher.txt) uses 32 paired CPU starts
per size with identical batches, [ARC's schedule](sizes.md) and AdamW. Each entry
compares N and Z or N and C at the **same initialization**. Weight direction is
the sign of displacement from that initialization, with ties worth half.

| Inputs | Updates | N/Z signs | N/C signs | N/Z same choice | Same choice on N's errors |
|---:|---:|---:|---:|---:|---:|
| 3 | 512 | .561 | .350 | .653 | .694 |
| 3 | 4,096 | .576 | .527 | .229 | .444 |
| 10 | 512 | .980 | .929 | .908 | .902 |
| 10 | 4,096 | .776 | .719 | .426 | .461 |

At three inputs Z training produces a strong preference for Z. At ten inputs the
prediction that Z would beat N by ten points on its own network failed. Z reached
35.50% against 34.96% for N at update 12,288, a difference of 0.54 points
[−0.21, 1.26]. The C network even scored 38.55% on Z. It picked an eligible
extreme on 86.0% of examples, compared with 59.6% for the Z network.

Switching teachers for the last 4,096 steps keeps the weights, optimizer, clock and
future inputs at the fork. Here are accuracies on the natural task.

| Inputs | Final update | Always N | Always Z | Z then N | Z then C |
|---:|---:|---:|---:|---:|---:|
| 3 | 8,192 | .810 | .170 | .797 | .069 |
| 10 | 12,288 | .697 | .350 | .665 | .114 |

This shows that the earlier training leaves room to learn the natural comparison.
Width, length and effective learning rate all change across the two sizes.

## What the initial weights predict

Use the [population forecast](../../az/field.py) with 256 Sobol inputs and their
negatives per block. Estimate each batch gradient's second moment by its squared
mean plus per-example variance divided by 1,024. Hold these moments fixed for
eight updates through 4,096 and sixteen thereafter. Both teachers were forecast
before training. For comparisons, score the sign of logit N minus logit Z
on four equally likely inputs made by reflecting C and swapping the remaining pair.
An other-start vote uses the observed signs on those inputs for all other starts.

| Inputs | Updates | Forecast sign of Z−N weight change | Initial direction | Forecast comparison | Swap forecasts | Other-start vote |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 512 | .958 | .751 | .937 | .723 | .614 |
| 3 | 4,096 | .915 | .570 | .879 | .301 | .812 |
| 10 | 512 | .560 | .499 | .856 | .856 | .709 |
| 10 | 4,096 | .574 | .500 | .631 | .593 | .754 |

At ten inputs the early forecast worked equally well with the teachers exchanged.
By 12,288 it predicted only 50.68% of displacement contrasts. Predicting shared
behavior is easier than explaining which lesson caused a particular change.

For three inputs, C is the position of largest |xᵢ|. Its sign and the order of
the other two values determine N and Z. This gives twelve triangles on a cube.
The [integrator](../../az/median.cpp) clips each by successive gate planes, then
by logit ties. A region's solid angle divided by 4π gives its Gaussian probability.
This integrates over all inputs up to floating-point error.

Define onset as the first of two consecutive checkpoints with mean sign of
logit Z minus logit N above .10. On the [saved grid](../../results/experiments/wrong_teacher.txt)
the forecast hit 29/32 exactly, including one at initialization, with mean absolute
error 32 updates. Always predicting 768 or using the other starts' median hit 15/32
with error 196. Extrapolating the initial normalized step hit 3/32 and missed the
threshold in 29. This full-distribution recount uses the original forecast cohort.
The remaining tables average two evaluation panels, with pointwise intervals over starts.
