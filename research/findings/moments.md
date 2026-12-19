# How gradient noise redirects the growth of connections

> Changing only Adam's squared-gradient estimate reproduced 95.6% of the noisy network's choices at update 512. Changing momentum gave 75.5%.
> Matching step lengths explained much of the early effect. After 4,096 updates the noisy networks lagged this control by five accuracy points.

[Paired training](../../experiments/adam_noise.py) · [Forecast](../../az/field.py) · [Results](../../results/experiments/adam_noise.txt)

## Hold the expected gradient fixed

In [the smoothing experiment](utility.md) the 432-weight model learned faster
when every incorrect class got an equal training probability. Here the correct
class y always gets c = .30863. Let u be the uniform distribution on the nine
other positions. Draw k uniformly from those nine, independently for each row.

$$q = c e_y + (1-c)[u + t(e_k-u)].$$

K uses t = 0, O uses .65, and R repeats O with different k. P uses R's k and
sets t = 1 with probability .65² and zero otherwise. All four targets have
the same conditional mean. O, R and P also have identical conditional covariance.
There is no change in the correct probability, even on a single input.

Write Jᵢⱼ for the derivative of logit i with respect to connection j. The descent
direction for one example is Jᵀ(q−softmax(z)). At fixed weights and input, the
extra conditional variance of coordinate j is exactly

$$ (1-c)^2 \mathbb E[t^2] \operatorname{Var}_{k\ne y} J_{kj}. $$

Thus particular connections get different amounts of noise depending on how
they distinguish the wrong answers. For a fixed batch, sum these variances
and divide by the squared batch size. Equality of means at fixed weights does
not imply equal mean updates after Adam's division by a running scale.

## Change one optimizer input at a time

Use 32 independent CPU starts with identical Gaussian batches across arms.
For each branch evaluate clean and noisy batch gradients g and h at that
branch's own weights, using the same noise as O. M feeds h to the running mean
and g² to the running second moment. V feeds g and h². A uses g and g²+(h−g)².
The latter removes the cross term, which averages to zero over label noise.
L trains on K and rescales the whole update including weight decay to match
O's length at every step. Its largest relative discrepancy was .00459 in FP32.

| Arm | Same choice as O at 512 | At 4,096 | Accuracy at 4,096 | Strict final reversals at 4,096 |
|---|---:|---:|---:|---:|
| K, clean | 75.08% | 69.43% | 62.15% | 1.91% |
| O, noisy | 100% | 100% | 57.89% | .72% |
| R, repeat | 94.20% | 76.36% | 58.14% | .87% |
| P, occasional full noise | 94.07% | 76.60% | 58.34% | .91% |
| M, noisy mean only | 75.50% | 70.60% | 61.31% | 1.60% |
| V, noisy second moment only | 95.59% | 76.62% | 59.13% | 1.09% |
| A, squared noise only | 95.83% | 77.14% | 58.97% | 1.03% |
| L, matched length | 91.65% | 69.39% | 62.85% | 2.11% |

At 512 steps V beat M by 20.09 points (paired 95% interval 17.87–22.47).
V beat L by only 3.94 (3.08–4.84), missing the five-point prediction.
For each weight, compare the sign of its change from initialization to O's.
V matched that sign 4.80 points more often than M (4.12–5.48).

At 4,096, K beat O by 4.26 accuracy points (3.31–5.17). K beat V by 3.02.
The difference between that and half of K−O was .89 points (−.08 to 1.90).
V still beat O by 1.24 (.34–2.12). Adding the noisy mean to K alone cost .83
points (−.52 to 2.06). A was within the predicted two points of V, trailing by
.16 (−.32 to .69). L beat O by 4.96 (3.95–5.98). A scalar change of step
length misses the later deficit.

P−O accuracy was .46 points (−.52 to 1.37). The difference between R and P in
agreement with O was −.24 (−1.97 to 1.53). Both passed their respective 1.5
and 2.5 point predictions. This tests one change of the noise distribution.
[Strict reversals](reversal.md) require all four choices at the last step.

## Predict individual connections from initialization

Before training, run two [forecasts](formation.md) using the same mean gradient
rule K. Change only the target for estimating the squared individual gradients
added to the squared mean, using either K or one draw of O per design row.
Once the trajectories diverge the gradients are evaluated at different weights.

| Agreement on the sign of the weight difference K−O | 512 | 4,096 |
|---|---:|---:|
| Two forecasts | 88.50% | 52.13% |
| Average measured difference from the other 31 starts | 62.55% | 50.13% |
| Direction of the K forecast alone | 75.64% | 48.98% |
| Actual K−L using measured step lengths | 88.22% | 56.16% |

The two forecasts beat the other starts by 25.95 points (24.49–27.40) and 2.00
(.35–3.64). At 4,096 the forecast barely cleared its 52% point target. Cosine
fell from .919 to .051. It predicted a .17 point mean accuracy gap and the right
sign on only 14 of 32 starts. Using the other starts scored 29 of 32 and
reduced mean absolute error by 3.88 points (2.41–5.43).

The last two controls are exploratory. Regressing each observed vector K−O on
the corresponding K−L through the origin leaves 11.3% of the squared norm at
512 and 88.1% at 4,096, averaged across starts. The forecast still predicts part
of the early residual. Projecting both vectors perpendicular to K−L gives cosine
.513 (.472–.552) at 512, falling to .052 (.004–.099) at 4,096.

Run with the [science interpreter](../../swarm/README.md). Seeds 846000–846031,
two panels of 32,768 iid inputs and 8,192 quartets each. Intervals resample
paired starts 20,000 times and condition on these shared panels and forecasts.
