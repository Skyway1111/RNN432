# Competing gaps

> Local gate projections beat sampling on six networks in aggregate at all eight budgets. A secant control also wins at lower cost.

**Status:** active

[Local estimator](../../az/estimators/race_local.py) · [Shared code and two-scale estimator](../../az/estimators/race.py) · [Scores](../../benchmarks.md) · [Checks](../../experiments/race_check.py) · [Output](../../results/experiments/race_check.txt)

## What should an interpreter predict?

A perfect runner-up circuit switches labels exactly where two contenders tie. The learned circuit has a
preference at the tie. How much evidence must the other contender accumulate to win? A useful answer should
give both orientations of the comparison, change when a recurrent weight changes, and remain invariant under
permutation and positive rescaling of hidden units. Accuracy follows by giving each predicted winning region
its probability. The estimator reads one set of weights. It has no base identity, training data or accuracy table.

## Exact gap law

Transform each input to y = −log Φ(−x). These are independent unit exponentials in the same order.
By memorylessness the spacings of the sorted values are independent exponentials with rates 10 down to 1.
Write M, S, T for the top three original values and G, H for the transformed gaps M to S and S to T.

- D = min(G,H) has rate 3. The nearer tie is lower (H smaller) with probability 2/3, upper with probability 1/3.
- Given which tie, the excess E = |G−H| is independent of D, with rate 1 for lower and 2 for upper.
- At D = 0 the transformed offsets of M and S above T are (E,0) or (E,E). Opening either tie adds (2D,D).
  Both orientations share the same state at zero. Only two input slots move. Each orientation has probability 1/2.

## Local projection

[Checks](../../experiments/race_local.py) · [Output](../../results/experiments/race_local.txt)

The local version represents each moving signal by its initial value and the mean derivative over
successive gap intervals with endpoints 0, 0.04, 0.15 and 0.5. Weight derivatives by the true density
exp(−3D), normalized on each interval. For the two inputs, if the normal survival probability is
p exp(−sD) with s = 1 or 2, the derivative is s times that probability divided by the normal density.
Four-point Gauss–Legendre integration gives each interval’s average input derivative.

For a gate with linear preactivation from z to y, crossing zero at fraction u of an interval of width L,
the fraction of probability before the crossing is F = (1−exp(−3Lu))/(1−exp(−3L)). The active share is
F for a closing gate or 1−F for an opening gate. Integrating the slope gives the projected endpoint
ReLU(y) − |y−z|(F−u). With no crossing use ReLU(y). These are coefficients of an approximation,
so a closing gate can have a negative projected endpoint. The next interval reanchors the gate at
ReLU of its carried preactivation. At readout join consecutive projected margins and integrate their
winning interval. Assume a winning label at a knot stays ahead, and a loser at 0.5 never recovers.

Local contexts use four Gauss nodes v on [0,1], mapped to CDF(A) = v^(3/2) with weights proportional
to √v times the Gauss weight. This resolves low T more finely. Visit the eight contexts in bit-reversed
order, pairing the two excess magnitudes first. The intervals, map and ordering are heuristic, selected
using the same development copies as the two-scale rule. The 288-copy replication uses new noise seeds
127000–127005 after those choices were fixed.

At n = 8 on the benchmark the projection and context RMSEs are 0.00479 and 0.00701. They still cancel
on s1 (+0.00899 and −0.01119 bias). Swapping only the projection or only the context rule into the
two-scale estimator gives MSE ratios 1.204 and 2.267, against 0.575 together. Reassigning positions
12 ways gives 1.77–4.17. The secant control drops the gate correction, keeping the same input increments
and interval probabilities. It has lower MSE ratios at every budget. Freezing the gate pattern at the tie
instead loses by factors of 17–102. This supports the need to track gate switches. It leaves the benefit
of integrating the local derivative at every gate unproven.

Charge 36,000 setup ops and 3,040 per tie. Each active interval costs 410 for indexing, margins and
readout plus 64 per active step, 256 per recurrent multiply after the first moving slot and 20 per crossing.
Secant and frozen use 32 per step without crossing costs. Budget selects n at 900,000 ops per level.

## Two-scale projection

Compute each preactivation z at the tie. For an exponential D with mean τ write U = D/τ. Approximate
each neuron's preactivation by z + gU, preserving its value at the tie and its projected mean.
The linear parts propagate g exactly under this assumption. The two moving inputs contribute their mean
changes, computed by four-point Gauss–Laguerre integration of scalar inverse normal CDFs.

For a ReLU the mean change is the initial tangent g if z > 0, zero if z < 0, plus a correction
|g| exp(z/g) when zg < 0. This is the integral of the ramp beyond the zero crossing −z/g.
At z = 0 the change is max(0,g). Project back to an affine function through the tie and this mean.
All gates see the same U, retaining the cancellation of shared signals. The projection loses curvature.

Use two scales, τ = 1/18 near the tie and 1/3 for the whole law. Treat the projected mean logits as values
at their respective scales. Interpolate from zero to the first scale, then from the first to the second,
extending that line to infinity. Intersect the nine half-lines where the correct logit wins. An interval
[a,b] contributes exp(−3a) − exp(−3b). At zero and the first scale, presume a winning label stays ahead
and skip the remaining calculation. This assumption can fail on reversals. No ordinary inputs are classified
to estimate a hit rate. The only full trajectories computed by the mean method are ties of probability zero.

## Shared background approximation

Use all 45 unordered pairs on each tie type. Each receives n of eight contexts.

- A = Φ(T) has law Beta(8,3). The two-scale version splits its CDF at T = 0, with mass 56/1024 below. Use the conditional median
  below and three equally weighted nodes 1/2 and 1/2 ± 1/√8 in conditional probability above.
  Use two Gauss nodes for exp(−rate × E). This gives eight combinations.
- Below T the seven conditional CDF values are uniform. Their eight ordered spacings are uniform on a simplex.
  Give each spacing 1/12 and add 1/3 to one of them. Averaging over these eight choices matches all first
  and second moments before the inverse normal transform.
- Pair the ten positions in nine round-robin matchings, folding the ninth onto the first. For matching j and
  context k in GF(8), use αj+k for the magnitude combination, j+αk for the unpaired top position among the
  eight remaining slots and j+α²k for the enlarged spacing. Here α³ = α+1. XOR the slot with ranks 1–7
  for the lower positions. Across a complete 8 × 8 array any two codes cover all 64 combinations once.

The extra matching, unequal masses, prefixes and coupling of codes to positions mean those moment identities
do not hold jointly for the network. Even at n = 8 there is only one background per triple per tie type.
The rule cannot converge by increasing n further. The short scale, quadrature and layout were selected
on 48 development copies (noise seeds 5000–5005), including comparisons to other layouts. The finite array
is a numerical approximation. [ARC excludes QMC](https://www.alignment.org/blog/on-cumulative-squared-error-for-mechanistic-estimators/).
The mechanistic claim rests on deriving each conditional probability by projecting every recurrent gate.

## Two-scale replication on the challenge model

[Independent test](../../experiments/race_example.py) · [Output](../../results/experiments/race_example.txt)

After freezing the method, perturb ARC’s example 256 more times at σ = 0.002, using 2²¹ reference inputs
per copy. The MSE ratio ranges from 0.339 to 0.488. Every pointwise 95% bootstrap interval is below 1.
The secant control has lower ratios at three settings and the family lattice at two.

## Two-scale controls

[Conditional tests](../../experiments/race_response.py) · [Output](../../results/experiments/race_response.txt)

- Freezing the gates at the tie loses badly. Replacing each projected change with the change at its mean
  input (secant) makes the recurrence equivalent to evaluating the network on shifted inputs. This cheaper
  control predicts individual conditional probabilities better. The mean method's lower aggregate MSE at
  n = 1–3 partly comes from error cancellation. A special advantage for integrating each ReLU is unproven.
- Holding contexts fixed and integrating D densely separates projection error from the context approximation.
  At n = 8 their respective RMSEs are 0.00823 and 0.00857. On noisy copies of the example their biases
  are −0.00697 and +0.00666. On s1 both are negative. More contexts alone cannot fix this.
- Given the nearer tie and the two ordered contenders, compare predicted accuracy with 2²⁰ Gaussian inputs
  per network. At n = 8 the fraction of within-model variance explained on noisy copies is 0.65 for the
  lower tie and 0.87 for the upper. On clean models it is −0.47 and 0.56. The clean lower-tie prediction
  loses to the per-model mean. At n = 1 even the noisy lower-tie score is negative.
- Across the example's [864 single-weight edits](../../results/experiments/weight_whatif.txt) of ±0.02,
  n = 8 predicts accuracy with 0.00183 RMSE. Ranking the 256 recurrent links by mean damage over both signs
  gives Spearman 0.995 and all 30 top links. Each edit was evaluated from its own weights.

## Two-scale accounting

Charge 24,000 setup ops even when cached, 2,880 per tie plus 160 for layout and reduction.
Per projected response charge 70 for indexing, 256 per recurrent multiply after the first moving input,
96 per active step for input and gate arithmetic, 15 extra per crossing, 160 for readout and 170 for margins
and interval mass. Secant and frozen use 64 and 32 per step without crossings. These are arithmetic
estimates. Budget selects n at 800,000 ops per level, clipped to 1–8. Costs vary with the gates and can exceed
the request. The benchmark always scores actual mean charged work.
