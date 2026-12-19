# Why a connection can move against its first gradient

> A calculation at update 4,096 predicted 84.1% of recurrent directions after a teacher switch. The initial gradient got 57.4%.

[Experiment](../../experiments/probability_feedback.py) · [Equations in code](../../az/response.py) · [Results](../../results/experiments/probability_feedback.txt)

## Differentiate the model's own correction

Train the 432-weight network with the [runner-up rule N](teachers.md) to
update 4,096. Copy its weights and AdamW state. In one copy switch to Z,
a rule that always disagrees but preserves every clue from one input.
Feed both networks identical batches. Write $\delta$ for the switched
weights minus the continuing weights. A direction below is the sign of a
coordinate of $\delta$, with half credit for zeros.

At a common weight vector let $J$ be the matrix of logit derivatives, $p$
the predicted probabilities and $e_y$ a one-hot label. The cross-entropy
gradient is $J^T(p-e_y)$. Changing the teacher initially adds

$$g=E[J^T(e_N-e_Z)].$$

If a weight changes, the prediction changes and every connection receives
a revised gradient. Holding $J$ fixed and differentiating $p$ gives the
generalized Gauss–Newton matrix

$$H=E[J^T(\operatorname{diag} p-pp^T)J].$$

Entry $H_{ij}$ is the expected covariance, over a class drawn from $p$, of
the two connections' effects on that class's logit. When it is positive,
moving weight $j$ upward pushes the next descent on $i$ downward. The
covariance can connect two weights in different layers or at different
uses of the same recurrent matrix.

Let $P$ be Adam's diagonal multiplier $1/(\sqrt{\hat v}+10^{-8})$ at
the fork. From zero difference in momentum and weights, iterate

$$m'=.9m+.1(g+H\delta),\qquad \delta'=(1-.001\eta)\delta-\eta Pm'.$$

Use the scheduled learning rates $\eta$. First-moment bias correction is
indistinguishable from one here. Only the initial state and independent
Gaussian integration enter the forecast. The equation omits changes in $J$,
the second moments and the derivative of softmax along the trajectory.

## Predictions before the switch

| Further updates | Initial direction correct | Feedback forecast correct | Predicted reversals | Actual reversals | Correct among predicted reversals |
|---:|---:|---:|---:|---:|---:|
| 16 | 61.6% | 85.6% | 39.9% | 38.4% | 80.0% |
| 64 | 57.4% | 84.1% | 43.1% | 42.6% | 81.1% |

At 64 steps the forecast advantage was 26.8 points [25.1, 28.4]. Rank
connections by $P_{ii}g_i\delta_i$ using the forecast. A positive product means
the initial force and predicted movement disagree. Among the 16 highest per
network, **88.8%** reversed [86.2%, 91.1%]. Those 16 carried 7.3% of squared
recurrent movement. Across all 432 weights the forecast overestimated total
squared displacement by a factor of 2.11. Predicting signs is easier than
predicting distance. The simpler uniform-probability calculation below
got 76.8% of signs right but had less squared error in the actual vector
(39.1% of the zero forecast's error versus 56.8%).

## Separate the two ways a gradient changes

Use a continuing N network as a reference. At each update give the switched
branch the Z target, but choose the sources of its probabilities and its
logit derivatives separately. Each branch keeps its own weights and moments.
The table gives agreement with the actual teacher switch on recurrent directions.
These interventions use the ongoing reference trajectory.

| Source of probabilities | Source of derivatives | At 16 | At 64 |
|---|---|---:|---:|
| Switched branch | Continuing reference | 89.5% | 88.0% |
| Continuing reference | Switched branch | 60.0% | 56.0% |
| Continuing reference | Continuing reference | 63.8% | 58.3% |

In the derivative-only branch, match each step difference from the reference
to the length in the full switch. The probability-only branch still leads
this control by 31.8 points [30.2, 33.4] at 64. Feedback matters throughout the
interval. Retaining both paths only after the first eight updates gave
77.0% agreement. Keeping both only during those eight gave 61.0%.

A second intervention takes both quantities from the reference, then adds
$H\delta$ at each update. At 16 updates this gave 88.8%. Keeping just the
diagonal gave 63.9%. Conjugating $H$ by random coordinate signs preserves its
diagonal and eigenvalues, including after scaling by $\sqrt P$ on both sides.
It gave 63.7%. Replacing $p$ by uniform probabilities and matching the
scaled trace gave 79.8%. The pattern of which connections influence one
another matters, and the model's current confidence improves the forecast.

## What happens to choices

Holding predictions to the continuing reference while changing derivatives
can destabilize scores. Mean N loss reached 4,862 nats at 64 updates. Test
a weaker change, replacing just one eighth of the target mass by Z.

At 16 updates that weaker switch changed 4.55% of choices. Keeping the
probability change alone reproduced 77.7% of the changed answers [74.5, 80.7].
Keeping the derivative change alone reproduced 38.7% [34.3, 42.9] and
changed 52.0% of choices overall. Equal first steps do not imply equal
subsequent stability.

At full dose and 64 updates the probability intervention reproduced 59.7%
of changed answers. The uniform-probability matrix reproduced 54.5% versus
48.9% for $H$, despite weaker agreement on connection signs. Its precision
was lower, 45.1% versus 56.0%. Here a hit requires the exact new answer.
Precision divides hits by all changes the intervention made. Recall divides
by all changes in the actual switch.

| Target mass switched at 64 updates | Recall gain of $H$ over uniform | Precision gain | F1 gain |
|---|---:|---:|---:|
| All | −5.58 [−8.00, −3.17] | 10.90 [8.31, 13.59] | 2.87 [0.49, 5.27] |
| One eighth | 7.92 [4.67, 11.20] | 27.08 [23.08, 30.47] | 16.64 [13.50, 19.62] |

Entries are percentage points. F1 is the harmonic mean of precision and
recall. The comparison is exploratory. A good account of weight directions
still leaves many individual decisions unexplained.

All comparisons use 64 paired starts. Intervals resample starts and are
pointwise, conditional on the integration panels. The results describe
short responses to a teacher change at this age.
