# Integrate the last of the three leaders

> Tracking changes in all ten scores beats independent sampling at four arithmetic budgets. A fixed rule for the other inputs limits accuracy.

**Status:** active

See [refined rank and faster gap calculations](integration.md) for the follow-up and stronger controls.

[Estimator](../../az/estimators/rank.py) · [Gate crossings](../../az/estimators/rank.cpp) · [Checks](../../experiments/rank_elimination.py) · [Counts](../../results/experiments/rank_elimination.npz) · [Results](../../results/experiments/rank_elimination.txt)

## One variable tests three decisions

Take the three largest inputs. Let k be the last of their positions, and let the other two values
be A > B at positions i and j. Write U for the fourth-largest value. Conditional on these positions,
U and the lower inputs, the three leading values before ordering are independent normals above U.
So even after fixing A and B, the remaining input x at k has the normal law truncated below at U.

| Range of x | Correct answer | Required action |
|---|---|---|
| U < x < B | j | Keep the old runner-up |
| B < x < A | k | Select the arriving input |
| A < x | i | Promote the old maximum |

The last case requires a [reversal](../findings/reversal.md) of the first two scores. The method
uses the actual recurrent weights to work out where the model changes its mind. It can predict
a wrong answer from *any* of the ten positions.

Keep the state up to k fixed. Represent the next preactivation by its value and right derivative
at U plus a sorted list of changes in slope. Between two changes every preactivation is affine.
When unit r crosses zero at c, its rectified output gains the ramp |slope| (x − c)₊. Its effect on
the next preactivation is that ramp times column r of the recurrent matrix. Pass earlier changes
through the gates open at the knot, taking one-sided slopes at exact zeros. Repeat to the readout.

Split again at A and B. On each piece, intersect the nine affine inequalities for the required
answer to win, with ties going to the first index. Each resulting interval (l,h) contributes
[Φ(h) − Φ(l)] / Φ(−U). Gate crossings above x = 4 are ignored by continuing the last affine piece.
Even reversing all predictions beyond 4 changes a line by at most Φ(−4)/Φ(−U).
Summing with each line's largest coefficient bounds this error by 0.000135 on the tested grids.

## Integrating the other nine inputs

1. The positions form 120 equally likely triples. Of the 20 entirely in the first six slots,
   visit ten that cover each pair twice, assign double weight and alternate with the other ten.
   Visit every later triple. Orient i and j by a cyclic tournament and reverse on successive visits.
2. F = Φ(U) has law Beta(7,4). In CDF units rescale the interval above F to (0,1).
   The two earlier leaders divide it into three lengths v, d, 1−v−d. For independent uniform
   s and z these have the right law if d = 1−√(1−s) and v = z(1−d).
3. The fifth value has CDF F y^(1/6) for uniform y. The five lower values have six normalized
   uniform spacings on that shorter interval. For each of six choices make one spacing larger
   by 1/√7 than the common base (1−1/√7)/6. This reproduces the first two spacing moments.
   The 42 affine permutations modulo seven balance pairs of the remaining seven positions.
4. Use Gauss–Jacobi quadrature on t = u^p with density p u^(p−1) for the probability coordinate of
   F, then s, z and y. Use 6, 7, 6, 6 nodes with p = 1.5, 1.3, 1.3, 1. Allocate integer copies by
   mass, favoring close leaders by s^(−0.30), and divide the corresponding weights among copies.
   A fixed permutation couples the marginal rules. Their moment identities need not hold jointly.
5. With n budget levels and m the outer rule's mass for a particular ordered pair of leading
   positions, multiply its contribution by 1/(m + 2/(90n)). Normalize each answer's mass to 1/10.

This rule reads only the three weight arrays. The layout seed 2098213 was selected during
development on perturbations of these six bases. The final screen examined 48 designs, then eight
finalists. No correction is fitted to the target network. The uncertainty below concerns new noise
on these bases. It excludes design selection and variation across new training runs.

## What pays for the calculation?

Each level gives 110 lines and a cap of 900,000 multiply-adds. Charge 24,000 for setup,
360 per line for the design and reduction, each used matrix column plus 16 zero tests per product,
and the scalar work for propagating roots and intersecting margins. A normal CDF costs ten.
These are arithmetic estimates. An interrupted sweep charges the whole cap and renormalizes
the completed lines. Every primary sweep completed. Compiled iid evaluation is faster on CPU.

The first panel has 128 fresh perturbations per base with σ = .002 and 96 with σ = .004.
Each reference proportion r uses N = 2²² independent Gaussian inputs. Set v = N r(1−r)/(N−1).
Divide the mean of (estimate − r)² − v/N by the mean of v / floor(cap / 2,880).
The [output](../../results/experiments/rank_elimination.txt) also uses the actual spend per model.
Pointwise 95% intervals use 10,000 bootstrap draws within each of the six bases.

| MSE / full-cap iid | 0.9M | 1.8M | 3.6M | 7.2M |
|---|---:|---:|---:|---:|
| ARC example, .002 | .393 | .164 | .185 | .168 |
| All six, .002 | .337 | .307 | .343 | .393 |
| Only the three leading positions can win | .391 | .950 | 2.410 | 3.964 |
| Point checks on the same lines | .605 | .804 | 1.311 | 2.886 |
| Seven-point interpolation except at k = 10 | .522 | .447 | .594 | .655 |
| Unadjusted outer masses | .339 | .581 | .443 | .560 |
| [Local secant](race.md) | .555 | .575 | .545 | .703 |
| [Family lattice](tie.md) | .875 | .798 | 1.012 | .688 |
| All six, .004 | .566 | .389 | .388 | .373 |

At .002 all 24 base-by-budget upper limits are below one. At .004 the first budget's intervals
for the example and s2 include one. At the smallest budget the three-position shortcut ties
the full method after accounting for work. At higher budgets the bias from ignoring other
outputs becomes costly. The exploratory point control uses two Gauss nodes per rank interval
for k ≤ 8 and four otherwise. The secant control exceeds the first cap on 68 of 768 models at .002.

## Predicting a particular failure

Take cases with the largest input last. On s2 accuracy rises from .394 to .765 between 2²⁶ and
2²⁷ training sequences. The same formula applied to each checkpoint predicts .384 and .762.
This localizes a change in behavior. It does not explain why the weights learned it.

Among positive input weights choose the unit maximizing its input weight times the difference
between its mean score weight for positions 1–9 and its weight for position 10. Add that difference
to its position-10 weight, removing its relative veto. Apply the same edit to position 9 as a control.
On the example the control hurts more, contrary to the original verbal prediction. Conditional
accuracy goes from .935 to .562 and .513 respectively. The solver gives .938, .563 and .499.
The other five clean networks show the opposite ordering. On 48 noisy copies the rule gets
both damage signs in all cases and the relative order in 46.

A second panel of 24 new copies per base and scale exposes the limit. At 115.2M and 230.4M
both pooled ratios exceed one. At 230.4M every base loses and the mean errors are +.00273 and
+.00319. Extending the one-dimensional sweep cannot remove this bias in the outer rule.

Run `python -m experiments.rank_elimination` with the archived counts. Use `--check` for a short
recount and `--recount` to regenerate and verify all counts. For the standard 32-copy suite use
`python -m az.bench rank --budgets 9e5,1.8e6,3.6e6,7.2e6`.

## Can we also integrate the size of the other nine inputs?

[Experiment](../../experiments/radial.py) · [Measurements](../../results/experiments/radial.npz) · [Results](../../results/experiments/radial.txt)

Let $X$ be the last arrival among the three leaders. Write the other nine inputs
as $R\theta$, with $\|\theta\|=1$. Scaling by $1/R$ preserves every ReLU sign,
logit ordering and true rank. For a fixed slot, before conditioning on ranks,
$3X/R$ has a Student distribution with nine degrees of freedom. To put $X$ in
the top three, truncate $X/R$ below the third-largest component of $\theta$.
Use the same winning intervals with this density, proportional to $(1+t^2)^{-5}$.
The substitution $t=\tan u$ gives a $\cos^8 u$ integral. Stopping at $t=5$
omits less than $10^{-6}$ conditional probability since the cutoff is at most
$1/\sqrt3$. The [kernel](../../az/estimators/refine.cpp) prices the changed CDF.

Call the ordinary conditional probability $G$ and its angular average $A$.
For independent histories within each placement, averaging the radius removes
$E[(G-A)^2]/m$ from the variance of $m$ equally weighted terms. With
[balanced histories](strata.md#how-much-does-integrating-one-input-buy), write
$D=\bar G-\bar A$. The MSE reduction is $E[D^2]+2E[D(\bar A-p)]$ at true accuracy $p$.
Both terms change. Before caps, the measured reduction in iid units fell from
$.0437+.0021$ to $.0298-.0098$ on 184 familiar starts and new layouts.

At 2.16–138.24M, averaging over the four caps and two noise scales, the balanced
MSE ratio fell from .389 to .376. Only one of eight paired differences cleared
the joint 95% band. The angular sweep used 88.6% of the cap versus 83.3% and
lost seven comparisons at actual spend. Keep the simpler Gaussian calculation.
Run `python -m experiments.radial --verify-all` to replay both and check the
angular formula independently by integrating the Gaussian result over $R$.
