# Holding the information in each input fixed during training

> After 512 updates, preserving each input's label probabilities preserved 94.5% of weight directions at length ten and 72.9% at length three.
> At 4,096 the same edit cost 20.2 and 32.2 accuracy points. Restoring the true labels halfway through recovered much of the loss.

[Utility solver](../../az/utility.py) · [Paired training](../../experiments/utility_targets.py) · [Results and intervals](../../results/experiments/utility_targets.txt)

## Change the comparisons while preserving individual clues

Let Y identify the second largest input, uᵢ = Φ(xᵢ), and p(u) = (n−1)(1−u)uⁿ⁻².
Given xᵢ, the probability of class i is p(uᵢ). Every other class gets an equal share of
the remaining probability. Train a second network on a soft target Q with these same
conditional means. Choose a positive scalar utility g so that

$$Q_i=\frac{g(u_i)}{\sum_j g(u_j)},\qquad
\mathbb E[Q_i\mid u_i]=p(u_i).$$

Symmetry covers the other classes. For every function of just xᵢ the population
correlation with each label stays fixed. In Q, the odds between earlier positions
are independent of any later input. This removes the incentive to [reverse their
ranking](reversal.md). Q still depends on all inputs through its denominator.

This is also the stationarity equation for [optimal additive logits](additive.md).
With L(t) = ∫₀¹ exp(−t g(v)) dv, the conditional mean at u is

$$\int_0^\infty g(u)e^{-t g(u)} L(t)^{n-1}\,dt.$$

We iteratively multiply g by the ratio of desired to computed means, renormalize
and invert the integral numerically. On a finer independent quadrature the largest
discrepancy was 2.5 × 10⁻¹¹. The float32 training lookup interpolates g on the
Gaussian scale. Its largest probability error over 131,072 sampled rows per length
was 1.1 × 10⁻⁶. Matching here is numerical.

## Why use probabilities?

The signed [one-input projection](formation.md) 1/n + A also has the correct
marginals, but its cross-entropy can fall without limit. At length ten take X = x₉,
W = −x₁₀ and f = min(X₊, W₊). Three ReLUs suffice to compute f. Store X₊ and use
W₊ − (W − X₊)₊ at the last step. Give class ten score −s f and all others zero.
The log normalizer lies between log 9 and log 10 for s ≥ 0. The coefficient of s
in the remaining loss is

$$\mathbb E[f(1/90 + p(\Phi(-W)) - p(\Phi(X))/9)]<0.$$

To check the sign put c = 1/√(2π) < 2/5 and R(u) = u⁹(1−9u/10), an integral of p.
Then E f = c(1−1/√2) < .12 by integrating the squared Gaussian tail. The positive
p term is at most c R(.5) by independence. When Φ(X) ≥ .7 we have X > .5, so
$\mathbb E[f\mid X]\ge\int_0^{1/2}(.5-ct)\,dt>.2$. The coefficient is therefore at most
.12/90 + .4 R(.5) − (.1−R(.7))/45 < −.000127. This shows a failure of the
objective without assumptions about Adam's trajectory.

## Paired interventions

Both sizes use 32 new CPU initializations, seeds 805000–805031, the [ARC schedule](sizes.md)
and identical Gaussian batches except for R. N uses natural labels. S shuffles only
the wrong coordinates of Q, matching entropy, correct mass and squared distance to Y
on every row. H samples one hard class from Q. R repeats N with independent data.
NQ and QN change only the labels after 2,048 steps, keeping weights and Adam state.

Share of changes from initialization with the same sign as N, with zero worth half.

| Model | Step | Q | S | H | R |
|---|---:|---:|---:|---:|---:|
| 32 weights | 512 | 72.85% | 81.74% | 74.02% | 99.02% |
| 32 weights | 1,024 | 66.31% | 77.93% | 66.31% | 98.63% |
| 432 weights | 512 | 94.47% | 81.74% | 96.98% | 98.26% |
| 432 weights | 1,024 | 89.16% | 78.81% | 91.25% | 96.82% |

Natural-task accuracy at 4,096 with 32,768 fresh Gaussian inputs per length.

| Weights | N | Q | S | H | R | NQ | QN |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 80.92% | 48.71% | 62.41% | 47.25% | 81.06% | 47.14% | 80.45% |
| 432 | 48.31% | 28.07% | 56.90% | 28.33% | 48.42% | 30.19% | 44.80% |

N−Q was 32.21 points (paired 95% interval 29.09–35.30) and 20.25 points (18.56–22.02).
In the 32-weight Q network, substituting mean Gaussian order statistics gave 96.84%
accuracy despite 48.71% on ordinary magnitudes. At length three the median of the
template is always the input closest to zero.

At fixed logits z define I = E[(Y−Q)·z], the excess loss under Q over Y. It vanishes
for additive logits under exact calibration. The difference I(N)−I(Q) at length ten
grew from .00130 nats at step 512 to .58174 at 4,096. At that point the values for
N, Q, NQ and QN were .604, .023, .028 and .482. Recent supervision strongly affects
the result. The two sizes differ in width, learning rate and task length.

## Predicting the effect on particular connections

Before training we froze [gradient forecasts](formation.md) for both labels and the
mean of S. Compare the predicted sign of each **difference between N and Q weights** to
what happened. The controls use a single initial gradient calculation or the average
observed difference for the other 31 starts.

| Weights | 512 | 4,096 with 95% interval | Initial at 4,096 | Other starts | Both choices right when N and Q differ |
|---|---:|---:|---:|---:|---:|
| 32 | 91.89% | 89.84% (86.23–92.48) | 54.10% | 55.27% | 80.24% |
| 432 | 80.45% | 57.82% (55.86–59.65) | 50.08% | 50.46% | 19.56% |

At length three the final weight difference has mean relative error .437 and cosine
.897. At length ten these are 1.148 and .257. Predicting a zero difference beats
the forecast in relative error there. Its absolute error on the accuracy effect is
also 3.40 points worse than using the other starts. The 432-weight forecast has
limited predictive power for the later intervention despite passing its sign target.

## The simpler smoothing explanation

S beat N at length ten. On the same starts, holding the true mass fixed at .30863
and sharing the remainder equally (K) did even better. This is ordinary label smoothing.
The alternatives S0 and J0 spread incorrect mass uniformly. S0 keeps S's correct
mass. J and J0 take the preceding batch row's probabilities, cyclically aligning the
correct class to the new example before any uniform replacement.

| Training labels | N | S | S0 | K | J | J0 |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy | 48.31% | 56.90% | 59.89% | 62.45% | 56.44% | 60.99% |
| Natural log loss | 1.190 | 1.808 | 1.777 | 1.810 | 1.859 | 1.823 |
| Strict last-step reversals | .21% | 1.25% | 1.97% | 1.90% | .81% | 1.68% |

K−N accuracy was +14.14 points (11.93–16.34). J missed the prediction of staying
within five points of K, trailing by 6.02. This was an exploratory follow-up on
known starts. The cost in natural log loss is substantial. The comparison ends
one quarter of the way through warmup. A [separate intervention](moments.md)
changes the noise in Adam while keeping the mean teaching signal fixed.

Run `python -m experiments.utility_targets` with the [science interpreter](../../swarm/README.md).
Intervals resample paired starts 10,000 times, conditional on shared evaluation draws.
