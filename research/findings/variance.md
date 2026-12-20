# Which decisions make integration useful?

> In five clean zoo models, motion within a fixed label rose from 12% to 66% of the variance removed by integrating one input.

[Winning intervals](../angles/integration.md) · [Paired estimator comparisons](../angles/strata.md) · [conditional-payoff](../evidence.md#estimating-accuracy-from-the-weights)

Hold nine inputs fixed. Vary the [last arrival among the top three](../angles/strata.md#what-gets-reused).
Call it $X$ and call the fixed information $C$. The two earlier leaders split
the range of $X$ into three bands with different correct answers. Write $q_b$
for their conditional masses, $e_b$ for the chance of an error in band $b$ and
$m=\sum_b q_b e_b$. If the overall error probability is $p$, then

$$p(1-p)=\operatorname{Var}_C(m)+D,\qquad D=E_C[m(1-m)].$$

Integrating $X$ removes $D$ per independent history. Two splits answer different questions.

- $W=E_C\sum_b q_b e_b(1-e_b)$ is variation left within bands. The other
  part of $D$ comes from differences in the error rates between bands.
- $J=E_C\sum_b q_b^2 e_b(1-e_b)$ is the residual variance when using one
  independent random evaluation per band and weighting by $q_b$. The extra
  factor $q_b$ is the probability that a second draw lands in the same band.
  That three-point method already removes $D-J$.

| Pooled quantity | Initial | Terminal |
|---|---:|---:|
| Error probability | .8866 | .0879 |
| Variance removed per history, $D$ | .05965 | .05867 |
| Fraction of all variance removed | .595 | .738 |
| Within-band share, $W/D$ | .119 | .662 |
| Extra fraction of all variance removed beyond three points | .040 | .223 |

The fraction rose even though the absolute variance removed fell slightly.
One model gave .156 and .580 for the within-band shares. Repeating on fresh
inputs reproduced the pooled fractions. These measurements cover five fixed
weight sets. They do not include the extra cost of the sweep or a balanced
rule for choosing histories. A rule fitted to band error rates and one bit
about band width can match $D$ with $W=0$. The total alone cannot identify
what the network computes.

## Which recurrent change matters?

Take two values of $X$ in one band. Permute only the lower values in the
prefix, keeping the leaders, magnitudes and suffix fixed. Variation of the
error change under this permutation accounts for 36.0% of terminal $W$.
Only the recurrent state can carry the permutation to the output.

For a prefix $P$ let $d(P)$ be the hidden state difference at the arrival
of $X$. The final logit change is $L(P)d(P)$. Here $L$ multiplies the
remaining recurrent and readout matrices with the secant slope of each
intervening ReLU. A donor prefix $P'$ supplies both endpoints, the target
supplies just the first. Predict the missing target endpoint by adding
$L(P')d(P)$ to its initial logits. This recomputes the gate response at
arrival and borrows only its later propagation.

On arrivals 5–9 the weighted F1 for a change in correctness was .970 versus
.899 when borrowing the entire donor logit shift and .929 using local target
slopes. An independent calculation matched 59,790 forecast choices. This is
a prediction with a donor. Fitting additive scores to all four known corners
can also reproduce nearly all the aggregate variation. At arrival ten the
gate correction is exact and was excluded from the forecast test.

## What can we discard below fourth place?

[Code](../../experiments/lower_bins.py) · [Measurements](../../results/experiments/lower_bins.npz) · [Results](../../results/experiments/lower_bins.txt)

Let $f$ be the Gaussian CDF of the fourth largest input. Conditional on its
position and the leaders, the remaining six values are independent draws
below that threshold. Divide their CDF range into six bins of mass $f/6$.
Between endpoints $l,r$ in input units the conditional mean is
$6(\phi(l)-\phi(r))/f$. Use these means instead of the actual values, or
force every bin to occur once, or do both. A random permutation of six
distinct bins keeps the same single-slot distribution as six independent
bin choices. It changes the joint law.

| Change in accuracy × 1,000 | Noise .002 | Noise .004 |
|---|---:|---:|
| Replace values by bin means | +.762 | +.994 |
| Force distinct bins, keep continuous values inside | −.323 | −.816 |
| Both | +.565 | +.367 |
| Replace just the lowest bin by its mean | +.238 | +.258 |
| Replace just the highest bin by its mean | +.448 | +.668 |

The comparison integrates $X$ over 15,360 histories per model on all 192
archived learners, using [direction 2](../../experiments/gap_lines.py).
The highest bin holds only 3.7% of the discarded variance versus 78.5% for
the lowest. Yet it mattered more. The predicted sign was wrong. The highest
minus lowest shifts were .209 [.129, .290] and .409 [.311, .507] in table
units. Direct evaluation on 65,536 independent Gaussian sequences per learner
confirmed both signs with simultaneous 95% bands over ten comparisons.

Why does compressing the highest bin raise the estimate? It can hide a competing response
to the fifth largest input. At .002 there were 40,740 fixes and 35,377 newly
wrong answers in the direct check. The network chose an edited slot on the
wrong side of 6,177 fixes and 2,406 regressions. That leaves 3,771 of the
5,363 net fixes, **70%**. At .004 the share was **76%**. We predicted under
half. This split uses the wrong choice to identify the competitor. It does
not establish what would happen if its score were removed.

Moving the lowest value matters in a different comparison. With distinct
bins, taking CDF midpoints instead of conditional means introduces a large
mean error in the negative tail. Correcting just the lowest midpoint removes
93% and 92% of the excess bias. Applying the same shift to its neighbor
preserves the total input change but removes only 61% and 65%.

### Do these projections estimate accuracy better?

On 180 familiar starts with direction 0, compare the conditional integral
under each rule at a provisional 138.24M arithmetic cap. Charge 24,000 setup
and 1,024 per history plus the sweep. The common allowance for constructing
each rule is a sensitivity check. It does not time or fully price quadrature.

| Lower inputs | MSE relative to iid at .002 | .004 |
|---|---:|---:|
| Original continuous distribution | .277 | .261 |
| Independent 24-bin means | .291 | .263 |
| Distinct six-bin means | .481 | .459 |
| Independent six-bin means | .562 | .597 |
| Distinct six-bin midpoints | 1.225 | .953 |
| Expected order statistics | 2.819 | 3.156 |
| Fourteen-atom moment rule | 2.414 | 3.088 |

The last rule places the fourth value and the six lower values together.
Cyclic shifts and a sign flip match all first and second moments and each
marginal third moment in CDF units. The errors remain large. The best
six-bin rule benefits from partial cancellation. It loses to the full
distribution by .201 [.114, .288] iid units pooled across scales. The
outer histories still use structured sampling. These are development
comparisons. Run the module with `--verify-all` to reproduce all three panels.

## Which gaps need resolution?

In Gaussian CDF units let $A>B>F$ be the two earlier leaders and fourth
value. Their spacings $v=(B-F)/(1-F)$, $d=(A-B)/(1-F)$ and $1-v-d$
are uniform on the simplex. Either $v$ or $d$ is Beta(1,2). The other
divided by the remaining length is uniform. Try three Gauss–Jacobi nodes
for $F$, four for the first spacing and five for that uniform fraction.
Integrate the incoming leader exactly and randomize the lower ranks.

| First spacing, then fraction | Signed error at .002 / .004 | MSE relative to iid at actual charge |
|---|---:|---:|
| $d$, then $v/(1-d)$ | +.00487 / +.00365 | 10.23 / 4.39 |
| $v$, then $d/(1-v)$ | +.00125 / +.00060 | 1.17 / .64 |
| $v$, then squared nodes for $d/(1-v)$ | −.00065 / −.00042 | .57 / .47 |
| Same axes with random placement in each probability bin | −.00002 / −.00009 | .38 / .32 |

The squared rule uses $r^2$ with $r$ distributed as Beta(2,1).
Randomizing $d$ alone in the first rule cut absolute bias 64% and 57%.
Neither cleared the predicted 60% lower bound. Opposing errors from
$F$ and the last fraction partially cancel. [Run upper_ranks](../../experiments/upper_ranks.py)
with `--verify-all` for [all 22 rules](../../results/experiments/upper_ranks.txt) on 180 development starts.
