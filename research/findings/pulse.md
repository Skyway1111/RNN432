# How one batch redirects hundreds of connections

> After one batch changed, a forecast got 90.8% of recurrent weight directions right over the next 15 updates in the 432-weight model.

[Experiment](../../experiments/batch_pulse.py) · [Results](../../results/experiments/batch_pulse.txt) · [Response functions](../../az/response.py)

At update 4,096 copy the weights, optimizer and clock. Give A and C
independent batches. Give B the first batch from C and the next 63
from A. B minus A isolates the effect of a single batch. C minus A
measures variability between ordinary runs starting at the same point.

## Opposite relationships to the gradient

Take Adam's diagonal multiplier $P$ and the output curvature
$H=E[J^\top(\operatorname{diag}p-pp^\top)J]$ at the fork. Here $J$ is
the logit Jacobian and $p$ the predicted probabilities. Use eigenvectors
of $\sqrt P H\sqrt P$ with eigenvalues $\lambda$. In each direction let
$u$ be the projection of $\sqrt P m$ and $g$ that of the scaled population
gradient. With learning rate $\eta$, $a=\eta\lambda$ and batch noise
$\epsilon$ of variance $C$, the constant-coefficient approximation is

$$u'=.9u+.1(g+\epsilon),\qquad g'=g-au'.$$

At stationarity $E[g'^2]=E[g^2]$ requires $E[gu']=aE[u'^2]/2$.
The next step therefore starts with $E[g'u']=-aE[u'^2]/2$. Substituting
in the first equation and equating second moments gives, for $0<a<38$,

$$U=E[u^2]=C/(19-a/2),\quad G=E[g^2]=9.5aU,\quad E[gu]=-aU/2.$$

This assumes fixed curvature, constant noise variance and no drift.
Measure $C$ from per-example gradients and use two independent estimates
of $g$ to avoid squaring integration noise.

| 432 weights | Observed $U$ / theory | Observed $G$ / theory | Gradient and momentum cosine | Predicted cosine |
|---|---:|---:|---:|---:|
| Fast, $a\ge .1$ | .982 | 1.026 | −.411 | −.394 |
| Slow, $a<.001$ | 16.9 | 3,240 | +.914 | −.004 |

Fast directions repeatedly overshoot, so momentum often opposes the
current gradient. The slow part still moves with it. Applying equilibrium
to all directions would miss much of the systematic learning.

## A signed prediction for each weight

Given the two first batches, project their scaled gradient difference
into the same basis. Start with zero displacement $z=\delta w/\sqrt P$
and zero momentum difference. At every step use the first equation above
on differences, with $\lambda z$ as the feedback and the known first
contrast as the only forcing. Update $z$ with the scheduled rate, bias
correction and weight decay. Transform back to individual weights.
Leave both Adam moments live in the actual training branches.

| Weights | Recurrent signs correct | Uniform probabilities, matched trace | No feedback | Relative squared error |
|---:|---:|---:|---:|---:|
| 10 | 86.5% | 74.4% | 66.6% | .559 |
| 32 | 90.3% | 83.1% | 70.2% | .174 |
| 432 | 90.8% | 81.6% | 64.6% | .113 |

Average over steps 2–16, all recurrent weights, ties worth half.
At ten weights using the largest eigenvalue everywhere gave **lower**
relative squared error, .392. At 432 weights it gave 1.038. Halving the
learning rate raised sign agreement to 93.8% at 432 weights. Using the
full-rate trajectory at half amplitude gave 81.6%.

The largest eigenvalue predicted a first reversal at step 3.16 on
average, observed 3.20. Halving the rate moved this to 4.39 predicted,
4.37 observed. The median of the other starts matched or beat the
within-one-step score at each rate. Predicting the whole sign sequence
was harder. At full rate it scored 78.6% [75.7, 81.4] versus 67.0%
for the other starts' majority at each step. **The interval missed the
registered lower bound of 77%.**

## Independent batches and future answers

For C minus A add independent gradient variance $2C$ at every step and
propagate the position and momentum covariance. At 432 weights, over
steps 17–64 the observed mean squared separation $\delta w^\top H\delta w$
divided by prediction was 1.001, .988 and 1.016 at batch sizes 256,
1,024 and 4,096. At 1,024, halving the rate cut separation by 54.2%
[52.3, 56.0], predicted 54.8%. At the original rate a simple equilibrium
estimate with $C=\lambda/B$ also worked here, ratio .999. For the
**single** batch contrast the observed separation was 2.67 times the
prediction. [Changing ReLU derivatives](jumps.md) explains much of this gap.

On unseen examples, forecast whether the original second logit overtakes
the original winner. Other logits can overtake both. Linearize the gap
and propagate a Gaussian distribution for its change. A label-free
estimate uses $E[g\mid u]\approx-au/2$ and residual variance $aC/2$
from the stationary moments with $C=\lambda/B$. Two continuations share
this uncertain drift. They draw independent future batches.

| 432 weights | Brier loss for overtaking | Brier loss for disagreement on overtaking |
|---|---:|---:|
| Initial gap, fitted noise scale | .10523 | .11023 |
| Gap and scaled derivative norm, fitted scale | .10186 | .10814 |
| Stationary, independent drift per stream | .09360 | .10015 |
| Stationary, shared drift | .09360 | .09022 |
| Integrated mean gradient, propagated noise | .06505 | .07963 |
| Same mean, derivative norm and fitted scale | .06477 | .07954 |

Given the integrated mean, the simpler fitted uncertainty did slightly
better. The stationary model predicted 10.8% disagreement, observed
11.8%. Assuming independent drift predicted 17.7%. These are probabilities
of a pairwise event, with no information about the future batches.

All three sizes used 128 fresh starts each, ordinary float32 AdamW,
batch size 1,024 before the fork and no exclusions. Scales were fitted
on 12 separate starts per size. Answers used 4,096 independent Gaussian
rows per size at steps 1, 4, 8, 16, 32 and 64. Of 50 registered checks,
49 passed with pointwise 95% intervals from 20,000 paired resamples of
starts, conditional on the panels.
