# Integrating the last of the three leaders

[Estimator](eliminate.py) · [Slope jumps](eliminate.cpp) · [Protocol](study.py) · [Checks](verify.py) · [Results](result.txt) · [Scores](scores.csv)

Use `estimate(w, budget)` for one float64 `az.model.W`. It returns accuracy and charged multiply-adds. The tested budgets are multiples of 900,000. The only model data it reads are the three weight arrays. Compilation uses the repository's native kernel loader.

```python
from az.model import load
from runs.f433a7cf573d074f.eliminate import estimate

accuracy, cost = estimate(load("example"), 7_200_000)
```

## Eliminate one rank

Let k be the last **position** among the three largest values. The other two have values A > B at positions i and j. Write U for the fourth-largest value. Given the locations, U and everything below it, the three leading values are independent draws above U before ordering. Thus x at k is a normal restricted to (U,∞), independent of A and B. The answer is j up to B, k between B and A, and i after A. The last case requires promoting an earlier leader when a new record arrives, the comparison that [forms late in training](../../research/findings/reversal.md).

A line reuses the state before k. In each later layer store a preactivation vector at U, its right derivative, and an ordered list of slope jumps. Between inherited knots it is affine. A crossing of unit r at c contributes the ramp |slope| (x−c)₊ times column r of the next matrix. At an inherited knot mask the old jump by the open gates. For an exact zero use the difference of the two one-sided ReLU slopes. At readout split again at B and A. Intersect the nine linear half-lines for each win, respecting the first-index tie rule, and integrate by normal CDF differences.

Gate roots are tracked up to x = 4. Continue the last affine piece beyond that. The possible error on any line is at most Φ(−4)/Φ(−U). Weighting with the largest of the three assigned coefficients per line bounds this approximation alone. It says nothing about the error of the outer rule.

## Approximate the background

1. There are 120 unordered triples of positions. A triple well before the end costs more. Take all 100 with k ≥ 6 in zero-based indexing. Choose 10 of the other 20 so each pair appears twice. Give them double weight, alternating complementary sets. A cyclic orientation assigns the two earlier ranks, reversing on later visits.
2. F = Φ(U) has law Beta(7,4). On the remaining unit interval above F the two earlier leaders have ordered uniform CDFs with three spacings (v,d,1−v−d). Use independent uniform s,z and put d = 1−√(1−s), v = (1−d)z. These spacings are exactly the three rank probabilities on that line.
3. The fifth value has CDF F y^(1/6) with y uniform. Below it the five remaining CDFs have six normalized Dirichlet(1,…,1) spacings. Assign each spacing (1−1/√7)/6 and enlarge one by 1/√7. Across the six choices this matches first and second moments. The 42 affine permutations modulo seven balance every pair of remaining slots.
4. Use marginal Gauss–Jacobi rules on uniform coordinates t = u^p with density p u^(p−1). For F's probability coordinate, s, z, y use 6, 7, 6, 6 nodes and powers 1.5, 1.3, 1.3, 1. Assign integer multiplicities proportional to quadrature mass, multiplied by s^(−.30) for the close pair. Divide their weights correspondingly. Fixed permutations couple the finite factors across triples. The joint rule is approximate. Its individual moment identities need not hold after coupling.
5. Before reading weights, let m(p,q) be total quadrature mass where the true leaders are p,q. Multiply the three coefficients on each line by 1/(m(p,q)+2/(90n)), then normalize each answer's mass to 1/10. n is the budget level. This reduces imbalance without amplifying tiny cells as much as exact pair balancing.

There are no Gaussian test draws, low-discrepancy sequence or pointwise correctness counts in this calculation. The mass on every line follows from the network's actual gates. The scalar rules, placement and fixed permutation index 2098213 are design choices informed by development. [The last screen](dev.py) compared 48 assignments and examined eight finalists on the same six bases before fixing one index for every budget. There is no base-specific advice. The finite background rule need not become exact at high budgets.

## Accounting

Every call pays 24,000 for setup and 360 per line for layout, inverse CDFs, calibration and reduction, even cached. Charge every nonzero column used in each matrix multiply, plus 16 tests per multiply. Skip the known initial zero state. Count slope arithmetic, insertion comparisons, interval intersections and normal CDFs (10 each) in the kernel. Operation counts are estimates under the repository convention, excluding compilation, scheduling and memory traffic. Report a dense charge, faster sparse iid sensitivity and warm times separately. For a hard stop charge the whole cap and normalize the completed lines. Budgets below setup return the symmetry prior 0.1. The test reports all stops.

Controls compare restricted three-way readout, fixed gates at (A+B)/2, five- and seven-knot logit chords, and the seven-knot rule with the exact terminal layer for k = 9. Local secant and the family lattice keep the repository's cost conventions. The lattice is QMC. The native iid timing includes rank tagging and rounds to a full SIMD block.

The [exploratory point control](points.py) was added after the first noise level. It keeps the same backgrounds, roles and calibration, replacing the sweep with Gauss–Legendre integration of pointwise correctness inside each of the three CDF intervals. It shares the dense prefix through the recurrent contribution at k.

## Evidence

`forecast.npz` contains case identifiers, model digests, forecasts and charges, per-arm counters, conditional forecasts and extra layouts. `observed.npz` holds independent reference totals and hits by half, answer, terminal status and arriving rank, eight iid checks and sparse-work estimates. `study.py` fixes serial order and seeds. `analyze.py` writes the full per-base and pooled table. Confidence intervals are conditional on these bases and this design, pointwise except for the labeled Bonferroni check.

For each model, let r be the reference proportion on N fresh iid inputs and set v = N r(1−r)/(N−1). The corrected squared error is (prediction−r)²−v/N. Divide its mean by the mean of v / floor(C/2880) with C the full cap or each model's individual charge. Averaging these ratios per model instead is the separate paired test against controls, with equal weight for the four primary budgets. Independently splitting reference inputs in two gives a second unbiased squared-error estimate, the product of the two residuals.

[The high-cost diagnostic](boundary.py) uses the unchanged estimator on a second panel of 24 fresh copies per base per noise level. The panel was added after the main test and forecast before its own independent reference inputs. `boundary.npz` contains model digests, estimates and charges at nine powers of two. `boundary_0.npy` and `boundary_1.npy` contain reference hits out of 2²².

From the checkout root with the assigned SCIENCE interpreter, run `bash runs/f433a7cf573d074f/run.sh` to reproduce. For a short replay with the committed data use `PYTHONPATH=. "$SCIENCE" runs/f433a7cf573d074f/verify.py` and `PYTHONPATH=. "$SCIENCE" runs/f433a7cf573d074f/analyze.py`.

The target and the six bases follow [ARC's AlgZoo challenge, notes 8 and 9](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/). The [cumulative-error note](https://www.alignment.org/blog/on-cumulative-squared-error-for-mechanistic-estimators/) explains why beating iid by itself does not establish a mechanistic interpretation. Here the test of mechanism is what happens when the recurrent switches, rival set or record veto change. This is a finite-budget accuracy claim.
