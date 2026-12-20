# Which part of the last comparison changes after warmup?

> At warmup, even an oracle adding constant score offsets can recover only 35–39% of the four-case failures that training later fixes.

[Derivation of the interaction](training.md#why-can-the-right-comparison-still-lose) · [Code](../../experiments/order.py) · [Gate sweep](../../experiments/order.cpp) · [Per-learner data](../../results/experiments/order.npz) · [Results](../../results/experiments/order.txt)

## Can a fixed preference explain the mistakes?

Take the top two of nine inputs, at positions $a,b$ with values $M>S$. Keep
them in place or exchange their values ($s=+1,-1$). Append a new record
$H>M$ or a low value $L<S$ ($t=+1,-1$). The target is $a$ when $st=1$ and
$b$ otherwise. Write the four score differences as

$$f_s(x)=z_a-z_b=m+s o+t v+st D.$$

Give an oracle the four answers. Allow it a different constant adjustment for
each output, shared over all four cases. It can suppress every other position.
The adjusted mean $m'$ must then satisfy

$$|o+v|-D < m' < D-|o-v|.$$

The interval exists precisely when **$D>\max(|o|,|v|)$**. Each inequality
identifies a different requirement.

* Swapping the prefix leaders must move the score in the right direction for
  both final values. With $G(x)=f_+(x)-f_-(x)$ this means $G(H)>0>G(L)$,
  equivalent to $D>|o|$.
* Replacing low by high must move the score in the right direction for
  both prefix orders. This requires $D>|v|$.

If we also hold the pair sum and the outsiders fixed, replace $|o+v|$ and
$|o-v|$ by the maxima of $J_{st}-t o-s v$ over $st=1$ and $st=-1$
respectively, with $J$ the [outsider penalty](training.md#what-improves-after-warmup).
The criteria survive any common positive change of score scale.

| Observation | 176 starts | 128 starts |
|---|---:|---:|
| Warmup, positive interaction | 91.7% | 91.4% |
| Warmup, possible with free offsets | 43.3% | 39.8% |
| Warmup, possible with pair sum and outsiders fixed | 30.3% | 27.7% |
| Warmup, actually wins all four | 17.6% | 16.1% |
| Final, possible with free offsets | 83.7% | 82.4% |
| Final, actually wins all four | 64.7% | 63.6% |

Restrict to failures at warmup that win all four at the end. Free offsets at
warmup permit **38.7% [34.6, 42.8]** and **35.1% [30.4, 39.8]**. We expected
the response to the last input to fail more often. Instead, prefix order alone
fails in 26.3% and 28.5%, versus 6.8% and 6.3% for the last input alone.
Across all warmup cases the imbalance reverses in the bottom quarter of
$(M-S)/(H-L)$.

Let the oracle adjust by prefix order too and 64.9% and 63.6% become
possible. Adjusting by last value instead gives 45.5% and 41.4%. Allowing
both additive effects leaves just $D>0$, or 93.4% and 93.1%. These bounds
use the answers separately for each quartet. In the smaller
[gate-polytope study](../evidence.md), 1,856 of 5,259 repairs that preserve
total $D$ are impossible with any common output offsets. A second draw gives
1,743 of 5,181. Moving a gate can change more than a constant preference.

## Can the prefix alone specify a repair?

Move each final gate’s drive by the same amount in both prefix orders,
bounded by the absolute difference between its two drives. Require $D$ to
stay fixed for **every** $H>M,L<S$. Since $4D=G(H)-G(L)$, the derivative
of $G$ must stay fixed on both tails. Each gate contributes a signed slope
on the interval between its two thresholds. The possible sums of these
slopes are distinct for each of the 10,944 model and position pairs checked.
So every moved interval must stay inside $[S,M]$, before and after the shift.

On fresh inputs to the 304 models, even allowing each required margin
to improve separately leaves at most 16,250 of 453,296 later gains
reachable (3.58%). Learning within the bound recovered 0.91%. Protecting
only the central 97.5% of each conditional tail recovered 9.83%.

Without protecting $D$, using both prefix orders gave 6.55 points on the
four cases and 5.28 on ordinary accuracy. Simply discarding every output
except the two true prefix leaders and the last position gained 8.11 on
ordinary inputs. Both procedures used external sorting. Training the
recurrent matrix alone gained 4.56 and 1.80 points respectively.
See [prefix-shift](../evidence.md#record-detection-and-comparison) for the
held-out position failures and the independent slope check.

## Would a higher record fix the direction?

For unit $i$ let $r_i^s$ be its recurrent drive and $g_i$ its input weight.
Write $q_i(x)$ for the fraction of the segment joining $r_i^+$ and $r_i^-$
above $-g_i x$. Integrating the ReLU slope along that segment gives

$$G(x)=\sum_i c_i q_i(x),\qquad c_i=(O_{ai}-O_{bi})(r_i^+-r_i^-).$$

A zero-length segment contributes zero. Each term has at most two knots.
Solve for the sign between consecutive knots, including the two tails, and
sum Gaussian interval masses. At positive infinity only terms with $g_i>0$
remain in these models. A larger record can also destroy a correct direction.

| Among later four-case gains at warmup | 176 starts | 128 starts |
|---|---:|---:|
| Wrong direction on the record | 47.2% | 51.5% |
| Wrong direction on the low value | 7.3% | 7.4% |
| Given a wrong record, some higher record fixes direction | 67.8% | 65.1% |
| Given a wrong record, independent redraw above $M$ fixes it | 8.7% [7.2, 10.3] | 8.1% [6.4, 9.8] |

The predicted redraw rate exceeded 20%. Even restricting the redraw to $x>H$
gives just 13.0% and 12.2%. Training makes the right direction common at
ordinary record heights. It rises from 60.3% and 56.7% to 90.2% and 89.2%
over all weighted records. Sending the record to infinity at the end gives
84.2% and 82.1%. These are score directions. Both scores can still lose.

## Do the gates have to match the prefix?

Exchange $c$ and $q$ between warmup and final weights for the same learner,
unit, prefix and last value. Positive rescaling of individual units leaves both
terms unchanged. The outcome below is $G(H)>0$.

| Source of $c$ | Source of $q$ | 176 starts | 128 starts |
|---|---|---:|---:|
| Warmup | Warmup | 60.2% | 56.8% |
| Warmup | Final | 66.6% | 65.1% |
| Final | Warmup | 66.4% | 62.5% |
| Final | Final | 90.1% | 89.3% |
| Final | Final, unrelated weighted quartet in the same model | 88.7% | 87.9% |

Changing both gives 17.3 and 18.5 points more than adding the two separate
gains. Averaging both orders of substitution gives $c$ a share of 49.8%
[43.6, 56.0] and 46.0% [38.6, 53.5]. Neither share establishes a majority.
A simpler explanation remains viable for high records. An unrelated final gate
pattern changes about 10% of signs but costs only 1.4 points on average,
well below the predicted seven. On low values the same shuffle costs about
14 points. The exchanges describe how the computation changes. They do
not identify which gradient updates produce it.

## Reproduce

Run `python -m experiments.order --verify-all` in a full clone. The two
archived cohorts are the ordinary starts of `pulse-growth` and `paired-ranks`.
Warmup ends at update 16,384 and training at 1,048,576. Use 8,192 fresh
prefixes per learner for offsets and two separate sets of 4,096 for the record
and exchange tests. Weight by $\min(\Phi(-M),\Phi(S))$ and draw both last
values from the conditional normal laws. Repeat on independent inputs.
Each test has simultaneous 95% intervals across both cohorts from 20,000
learner resamples. Checks include the full recurrence, extended precision at
the knots and unit rescaling. See [registered predictions](../registrations.md).
