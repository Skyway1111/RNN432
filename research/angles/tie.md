# Tie projection

> Exact ReLU intervals with lattice-based outer integration. The family lattice wins all eleven comparisons.

**Status:** parked

[Estimator](../../az/estimators/tie.py) · [Scores and reproduction](../../benchmarks.md) · [Notation](../notation.md)

## What is deduced

Choose the positions (p,q,r) of the three largest inputs. Each of the 720 families has mass 1/720.
Write Φ for the standard normal CDF. Draws are unnecessary because the conditional laws are known.

- A = Φ(T) has the Beta(8,3) law. Given A, V = ((Φ(M) − A)/(1 − A))² is uniform.
- Given T and M, S is normal restricted to (T,M). The other seven inputs are independent normals below T.
  Write each as Φ⁻¹(A Φ(z)) for independent standard normal coordinates z.
- Accuracy is the average over families of the integral over A, V and z of the **conditional probability of correctness over S**.

The last integral over S is exact up to floating point. Before q the state is constant. At q store the two endpoints.
On every interval each preactivation is affine, so a sign change from a to b inserts a knot at fraction a/(a − b).
Interpolate the whole state there before applying ReLU. Adjacent intervals share a single matrix multiply at their
common knot. At readout, intersect the nine linear inequalities favoring q on each interval. Sum their normal masses
and divide by Φ(M) − Φ(T). This includes interior mistakes even when both ends are correct.

## What is approximated

The seven lower inputs disturb the decision most near a tie. For each family, put S = T = 0.65 and M = 1.55
(rounded typical values), and the lower inputs at their conditional mean. Backpropagate the q versus r logit
difference through its active gates to get the seven coefficients g. At this reference point the change of
coordinates from z contributes the same derivative to all seven coefficients.

1. Set CDF(A) = u^(5/4) and V = v^(3/2), concentrating resolution at low T and small M − T.
   Divide the unit square into n × n panels. Across the eight r choices per (p,q), the offsets from the panel
   center are signed odd integers divided by 2√63. Both columns have mean zero, variance 1/12 and zero cross moment.
   Central symmetry kills every cubic term. This exactness applies to the unweighted square rule for a common
   integrand. Assigning different r to its points is an approximation. Weight by the Jacobian ∝ u^(1/4)√v,
   normalizing separately for each family.
2. Construct seven weighted orthogonal contrasts per (p,q) from cosine columns, projecting away 1, T and M.
   Orient them along the eigenvectors of the sum of g gᵀ over r. Map each column to normal quantiles by weighted
   rank, then center and standardize within each family.
3. Rescale only the component parallel to g so the discrete law has E[z] = 0 and E[(gᵀz)²] = ‖g‖² in every
   family. These identities hold in latent coordinates. Nonlinear truncation and subsequent gate flips can
   still bias the answer. Higher moments and dependencies between coordinates are uncontrolled.

The choice of cosine modes and panel grading is heuristic, selected using other noise draws (seeds 5000–5005).
The raw cosine columns are a transformed rank-one lattice. For the tent map τ(u) = 1 − |2u − 1|,
cos(πfx) = cos(π τ(frac(fx/2))). Orthogonalization, rotation and ranking modify those points. Ranking each
rotated column separately does not guarantee independent normal coordinates. In particular, the seven
frequencies become 1 + n times fixed integers from n = 18, so increasing the resolution can repeat similar
configurations. [ARC excludes quasi-Monte Carlo](https://www.alignment.org/blog/on-cumulative-squared-error-for-mechanistic-estimators/).

[Controls](../../experiments/tie_controls.py) · [Output](../../results/experiments/tie_controls.txt).
Giving every model the example network’s g keeps the target weights in the exact S integral. This tests
whether the target’s own g improves the outer rule. Across n = 3, 5, 7, 8 the mean MSE ratios are 0.468
with fixed g and 0.511 with the target’s g. The target wins only at n = 7. The scores provide no consistent
evidence that model-specific sensitivities explain the gain over sampling.

## Checks and cost

[Checks](../../experiments/tie_check.py) · [Output](../../results/experiments/tie_check.txt).
The knot integrator agrees with the independent affine-coefficient implementation to 1e−8 on 69,120 lines.
The no-gradient control keeps the same rule and exact intervals, omitting the rotation and directional rescaling.
The Gauss control keeps the projection and uses five Gauss–Legendre evaluations in the conditional CDF of S.
Its extreme nodes miss the outer 4.7% at each end, precisely where mistakes concentrate. This comparison alone
cannot establish an efficiency gain from exact integration.

Costs use the repo’s multiply-add convention. Each knot costs 256 for recurrence, 16 for input and 170 at readout.
Each segment adds 32 for roots and 64 for sorting per step, 35 per new knot and 70 at readout. Normalization costs
22 per line. Setup allowances are 9,000 per family for forward and backward passes and the shared eigensystem,
1,100 per line for the square rule, inverse CDFs and QR even when cached, and 350 for rotation, sorting, normal
scores and moment correction. These are operation estimates, excluding memory traffic. The budget selects a
grid by typical cost, with a minimum of n = 3. Small requests can therefore overrun substantially. Scoring uses the measured knot counts and mean cost across models.
