# When a new record changes the answer

> After seven inputs, adding separate prefix and suffix scores for earlier positions caps accuracy at 90.71%. ARC’s example gets 95.33%.
> Seed 2 learns to expose the prefix maximum as the answer well after a linear probe can read out the second-largest value.

[Experiment](../../experiments/reversal.py) · [All cuts and checkpoints](../../results/experiments/reversal.txt) · [Ordinary accuracy](errors.md)

## A necessary interaction

Take the largest and second-largest values in the first k inputs, at positions a and b. Try both
orders, then append the same two continuations to each. With one later value above the prefix
maximum (H), the prefix maximum wins. With every later value below the prefix second (L),
the prefix second wins. All other continuations put the answer in the suffix.

| Prefix | H | L |
|---|---|---|
| Maximum at a | a | b |
| Maximum at b | b | a |

Let d be logit a minus logit b. Correct decisions in all four cases require
I = d₁H − d₁L − d₂H + d₂L > 0. This holds even with a fixed priority for ties.
If every earlier position scores Fᵢ(prefix) + Gᵢ(suffix), I is zero. At least one case must fail,
even granting the model arbitrary scores for all suffix positions.

## A sharp accuracy ceiling

For any continuous iid law, transform values to uniform quantiles. Write m and s for the prefix
maximum and second, u for suffix length and n = k + u. Conditional on the prefix, the two events
have masses H = u(1−m)mᵘ⁻¹ and L = sᵘ. The two orders are equally likely. Average the four-case
constraint over independently drawn continuations from each event. Every additive model loses at
least D/2, where D = E min(H,L). A prefix ranking fixed across continuations loses at least D.

Both limits are attainable. Give each earlier position a distinct slope in (0,1) on the largest
suffix quantile. When the prefix maximum has the larger slope, set the two intercepts so their lines cross halfway
between s and m. In the opposite ordering, separate the intercepts enough to always pick the more
likely of H and L. Suppress all other prefix scores. Let the suffix scores select the true answer
whenever it lies there. A fixed ranking always uses the more likely event.

The joint density of m,s is k(k−1)sᵏ⁻² on 0 < s < m < 1. Set r = s/m. Integrate m first,
splitting at H = L, or m = u/(u + rᵘ). This gives

$$D = \frac{ku}{n(n-1)}\int_0^1 (k-1)r^{k-2}
\left[1-\left(\frac{u}{u+r^u}\right)^{n-1}\right]dr.$$

| Length | Prefix | Fixed ceiling | Additive ceiling |
|---|---|---|---|
| 3 | 2 | 83.33% | 91.67% |
| 10 | 7 | 81.41% | 90.71% |
| 10 | 9 | 90.04% | 95.02% |

Length two needs a single comparison [with possible ties](sizes.md). There are no two earlier
positions to reverse. At length ten the tightest cut is seven. The bound rules out an entire
class of scoring rules, without identifying any particular neuron.

[Decision conflicts and loss](dependence.md) give stronger limits for scale-invariant models and detect reversals even below these ceilings.

## When the reversal appears

Each cut uses 4,096 independent Gaussian prefixes. For each prefix draw one H and one L suffix
from their conditional laws. Score strict wins. The H and L columns weight by their respective
probabilities to recover ordinary accuracy conditional on that event. The four-case columns
weight by min(H,L), emphasizing prefixes where both answers are plausible. “Pair” checks a vs b.
“All” requires the correct winner against every class in every case. The product of the four
separate success rates gives an independence comparison. Standard errors group by prefix.

| 432 weights, seed 2, k = 9 | H | L | Pair | All ± SE | Product |
|---|---|---|---|---|---|
| 2²⁴ sequences | 28.2% | 76.8% | 5.6% | 2.2 ± 0.3% | 3.9% |
| 2²⁵ | 32.6% | 83.7% | 10.0% | 7.1 ± 0.6% | 6.5% |
| 2²⁶ | 39.6% | 87.7% | 14.4% | 11.2 ± 0.7% | 10.3% |
| 2²⁷ | 77.2% | 91.5% | 61.9% | 52.7 ± 1.0% | 44.8% |
| 2³⁰ | 91.7% | 95.4% | 82.5% | 76.2 ± 1.0% | 70.1% |

At 2²⁵ the [second-maximum probe](training.md) already reaches R² .91. At 2²⁶ I is positive on
92% of the weighted cases while only 14% pass the four pair comparisons.
The raw output counts I above 10⁻¹⁰ times one plus the sum of absolute pair margins to exclude
roundoff at zero.

At k = 7 the five 432-weight runs go from 0.7–2.3% all-four success at 2²² to 20–34% at 2²⁴
and 56–85% at 2³⁰. ARC's separate example gets 85.3 ± 0.6%. The five final 32-weight models range
from 41% to 96%. These are observed trajectories. The checkpoints alone cannot establish which
training signals produced them.

## Which connections reverse a choice?

[Gate calculation and edits](../../experiments/reversal_gates.py) · [Per-unit contributions and controls](../../results/experiments/reversal_gates.txt)

With one input left, let Δh be the hidden state for the first prefix order minus the second.
For each last value take the slope g of ReLU between the two resulting preactivations, separately
for each neuron. This is the fraction of the segment above zero. At identical endpoints use
the active bit. Write W for the recurrence, O for the readout and w for the input weights.
Then the contribution of the final use of edge j → i to I is exactly

$$I_{ij}=(O_{ai}-O_{bi})(g_{Hi}-g_{Li}) W_{ij}\,\Delta h_j.$$

Summing gives I. A gate active in both orders and on both branches transmits the same prefix
difference twice, so it contributes zero. Positive wᵢ can only increase g from L to H,
negative wᵢ can only decrease it. Terms cancel. This decomposition alone cannot price an edge cut
that also changes the prefix state and gates.

**Prediction from weights.** A ReLU changes by at most |wᵢ| times the last-input change, in the
same direction for both prefix orders. The difference between those changes has the same bound.
For a random pair of distinct prefix positions the mean squared readout contrast is 2k/(k−1)
times its variance across those positions. Group neurons by the sign of wᵢ and choose the larger
sum of wᵢ² times the variance of column i over prefix rows. This bound suggests which sign carries the larger share of I. It is
unchanged by positive rescaling or permutation of hidden units.

**Intervention.** Within each H or L branch, replace the chosen group's final activations by their
mean across the two prefix orders. This erases information distinguishing the orders in that group.
Predict a larger loss on H for a positive group and on L for a negative one. As a sham, rotate
the same logit edit over the earlier positions, averaging all nonzero cyclic shifts. Each preserves
the edit norm. Neither edit is guaranteed to occur on a natural input.

| Model | Chosen sign | Share of mean I | Pair accuracy loss H / L, points | Sham H / L |
|---|---|---|---|---|
| Example | − | 99.1% | 3.9 / 86.6 | 3.7 / 18.3 |
| 16×10 s0 | − | 81.3% | 17.8 / 54.1 | 11.8 / 21.3 |
| s1 | − | 95.0% | 31.0 / 33.1 | 7.2 / 17.8 |
| s2 | − | 98.6% | 18.2 / 69.1 | 7.8 / 18.3 |
| s3 | − | 97.3% | −0.2 / 84.3 | 4.0 / 16.6 |
| s4 | + | 59.4% | 42.9 / 11.8 | 10.9 / 22.0 |
| 4×3 s1 | − | 102.2% | 43.0 / 35.2 | −3.0 / 3.0 |

These rates average the two orders on 8,192 new prefixes weighted by min(H,L). The five 4×3
and six 16×10 endpoints were already studied. The chosen sign supplies over half the mean I
on all eleven, barely so on 4×3 s0. Opposing contributions can push a share above 100%.
The directional edit prediction fails on 4×3 s1. Its predicted branch loses 7.7 ± 1.0 points
less than the other. On 16×10 s1 the difference is only 2.1 ± 1.3 points and reverses after
subtracting the sham. Readout variance alone chooses the same sign on all six 16×10 models.

In 16×10 s2 between 2²⁶ and 2²⁷, the mean contributions of neurons 0 and 3 grow from −0.03
and 0.19 to 5.70 and 3.91. Edge 0 → 3 becomes the largest positive term at 3.44. Earlier,
the largest is 0 → 6 at 2.29. Predicting this recruitment from training remains open.
