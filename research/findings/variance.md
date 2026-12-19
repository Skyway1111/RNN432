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
