# Which connections set the comparison?

> Changing the recurrent matrix’s teacher reversed the 32-weight model’s preference in 82.4% of paired trials at update 1,024.

[Experiment](../../experiments/teaching_paths.py) · [Gaussian integrals](../../az/median.cpp) · [Results](../../results/experiments/teaching_paths.txt)

## Change the lesson for one matrix

The [two teachers](teachers.md) N and Z disagree on every input and match every
single-input conditional probability. N is the runner-up. With three inputs,
Z is the extreme closer to zero. Let $d$ be logit N minus logit Z, and define

$$q=E[\operatorname{sign}(d)],\qquad \alpha=E[d].$$

The sign of $q$ tells which teacher wins more head-to-head comparisons. A third
position can still win the decision. We integrate over all Gaussian inputs by
splitting the sphere at gate and score ties.

For each of 64 new starts, train all eight assignments of N and Z to the input
weights, recurrent matrix and readout. At every update use **one forward pass**.
Each matrix takes its own teacher's cross-entropy gradient at those shared weights
and updates its own AdamW moments. Hold initialization, examples and schedule fixed.
When we flip one assignment, each of the other two retains its teacher.

| Flip at initialization | Fraction that reverse the sign of q by 1,024 | Forecast sign of change on weights keeping their teacher |
|---|---:|---:|
| Input | .168 | .934 |
| Recurrent | .824 | .969 |
| Readout | .121 | .929 |

The last column compares paired final weights across the flip. It measures an
**indirect** effect. The altered matrix changes the activations, predictions
and derivatives used to train the other two. At update 1,024, flipping the
recurrent teacher moved an untreated weight by .488 on average in absolute
value, compared with .581 for a directly affected weight.

## Direction and strength come apart

At 1,024 the sign of $q$ followed the recurrent teacher in 88.3% of the six
conflicting assignments [84.9%, 91.4%]. It followed that teacher in 87.5% even
when both other matrices disagreed [82.0%, 93.0%]. Comparing how often each
teacher won the full three-way choice gave 77.3% in the latter test.

| Rule for predicting the sign of q under conflict | Correct at 1,024 |
|---|---:|
| Majority of matrices | 63.3% |
| Majority of weights, half credit on ties | 75.8% |
| Initial derivative of α along the predicted first direction | 69.0% |
| Recurrent assignment alone | 88.3% |
| Evolving the estimated gradients and moments | 94.3% |

The recurrent assignment predicts a direction even when the signal is weak.
At 4,096, the six conflicting assignments average **13.2%** as much $|q|$
as the two consistent assignments and **0.69%** as much $|\alpha|$. Both
the size of the gaps and their agreement in sign suffer. The ratios for
$E|d|$ and $|\alpha|/E|d|$ are 5.64% and 14.3%, respectively. Each ratio
compares averages over the assignments and starts.

There is a constraint on four of the six conflicts. For input weights $a$,
readout $O$ and mean cross-entropy **descent** directions $g_a,g_O$, each
logit is separately degree one in $a$ and $O$. Scaling either matrix up
scales all logits together. Contracting each derivative with its own matrix
thus cancels the shared softmax term, giving

$$a^T g_a - \langle O,g_O\rangle = E[z_{\text{input teacher}}-z_{\text{readout teacher}}].$$

If the teachers differ this equals $\pm\alpha$. Both gradients cannot vanish
at a nonzero mean gap. This identity concerns raw gradients. Adam's steps
need not obey it. In the two conflicts where input and readout agree, the
right side vanishes identically, yet the $|\alpha|$ ratio is still only
0.65% [0.57%, 0.74%]. The scaling constraint alone leaves this unexplained.

## Forecasts from initialization

Before training, estimate mean gradients and the second moments of 1,024-example
batches using 256 Sobol draws and their negatives per eight updates. Recompute
at the predicted weights. Compare to extrapolating the initial normalized
direction and to the mean observed $q$ of all other starts for that assignment.

| Update | Mean absolute error in q under conflict | Initial direction | Other starts |
|---:|---:|---:|---:|
| 512 | .011 | .054 | .056 |
| 1,024 | .030 | .114 | .069 |
| 2,048 | .071 | .107 | .060 |
| 4,096 | .083 | .094 | .052 |

The forecast loses to other starts from 2,048 onward. At 1,024 it correctly
predicts 95.5% of cumulative weight signs under conflict. For consistent
teachers it locates the first of two successive checkpoints with preference
above .10 for the assigned teacher in 107/128 trials. Six trials already met
the criterion at initialization. Mean absolute error was 24 updates versus
160 using the median of the other starts, on the [saved grid](../../results/experiments/teaching_paths.txt).

Intervals resample whole starts and are pointwise. These tests cover the
three-input, four-unit network through 4,096 updates. They leave open why
the recurrent assignment has more influence and whether this persists at
ten inputs.
