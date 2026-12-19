# Which input connection makes the comparison switch?

> Removing an early gradient path changed the learned comparison in 142 of 258 predicted cases, versus 50 of 1,790 other starts.
> Blocking only the predicted input weight's path reproduced 134 of those 142 switches. Blocking the other reproduced three.

[Literal detach experiment](../../experiments/tiny_feedback.py) · [Counts and intervals](../../results/experiments/tiny_feedback.txt) · [Kernel](../../az/tiny.cpp) · [Forecast derivation](basins.md)

## Two paths into a shared weight

Use the two-input minimum task. The network uses a twice,

$$h=[ax]_+,\qquad z=d^\top[Rh+ay]_+.$$

If u is the loss derivative at the last preactivation, the contribution of one example
to the gradient of aⱼ is

$$u_j y + x\,1[a_j x>0]\,(R^\top u)_j.$$

We drop just the second term on updates 1 through 1,536. The forward pass is unchanged
at fixed weights. Every recurrent weight still gets its gradient through h. At restoration
we keep both the acquired weights and AdamW moments. Paired runs see the same Gaussian
batches, schedule and initialization. We compare strict winner sets at the end of warmup
(update 16,384), including which side wins when only one can.

## Test on 2,048 starts

Before training, run the [label-gradient forecast](basins.md) twice from each initial
state, once with and once without the second term. Each uses 24 blocks of 64 steps.
Different predicted sets flag 258 starts. With a single input-sign disagreement,
the forecasts also identify the unit whose input connection to test.

| Outcome | Count or estimate |
|---|---:|
| Correct set, ordinary / blocked | 1,908 / 1,865 of 2,048 |
| Correct on both runs | 1,804 of 2,048 |
| Changed in flagged group | 142/258 (55.04%, paired bootstrap interval 48.84–61.24%) |
| Changed elsewhere | 50/1,790 (2.79%, 2.07–3.58%) |
| Predicted exact ordered switch | 141 of 192 actual changes |
| Gained / lost the ability to choose both classes | 59 / 133 |
| Mean change in accuracy | −1.04 points (−1.52 to −0.57) |

Many flagged starts end up with the same comparison. Adding the [confidence term](scaling.md)
raised the exact switch count from 141 to 161 in an exploratory comparison. The simpler
sector-wide correction also got 161.

## Target a single connection

One of the 258 flagged starts had two predicted sign changes. For the remaining 257,
repeat training twice, suppressing the first-state path on just the predicted input
weight or just the other one. This follow-up used the earlier forecast after the
two-weight intervention had been studied. Its selector uses initialization only.

Count a success when the ordinary model and the edited model both match the original
ordered prediction. Targeting the chosen unit succeeds in 143/257, targeting its
neighbor in 3/257. The paired difference is 54.47 points (48.25 to 60.70).
Among the 142 starts where dropping both paths actually switched the comparison,
dropping the chosen path alone reproduced that switch 134 times, the other path three.

The two masks have the same duration and each removes one route. Their gradient
magnitudes can differ. This comparison helps locate the influence of the shared input.
It leaves open whether later movement depends primarily on the changed weights or on
the history stored in the optimizer.

## Precision and scope

Run `python -m experiments.tiny_feedback` with the [science interpreter](../../swarm/README.md)
and g++. The CPU float64 loop checks both masks and both single-unit variants against
direct PyTorch detachment, including the first 64 updates after restoration in the check.
The counts above use literal removal in the gradient sum. An algebraically equivalent
way to isolate feedback uses aⱼ times that term = Σᵢ Rᵢⱼ ∂L/∂Rᵢⱼ, then subtracts the
computed term. Small rounding differences can change a later strict winner. The paired
statistics concern a specific implementation and warmup horizon.
