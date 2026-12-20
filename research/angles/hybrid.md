# When should we integrate the last of the three leaders?

> Integrating late arrivals and using points for early arrivals gave 24–25% of iid error at equal arithmetic on familiar learners.

**Status:** active

[Estimator](../../az/estimators/hybrid.py) · [Prefix reuse](../../az/estimators/hybrid.cpp) · [Sweep](../../az/estimators/refine.cpp) · [Experiment](../../experiments/hybrid.py) · [Scores](../../results/experiments/hybrid.txt) · [Data](../../results/experiments/hybrid.npz)

[Held comparison](../evidence/arc.md) · [Prospective test and decision rules](../../experiments/arc/README.md)

## The rule

Let $k$ be the zero-based position of the last arrival among the three largest
inputs. Order the two earlier positions by decreasing value. This gives
$k(k-1)$ equally likely placements for each $k$ from 2 to 9. There are 240
in total. The first 40, ending at $k\le5$, have probability $1/6$.

Condition on all inputs except the arrival at $k$. That input must exceed
the fourth largest value. Its conditional Gaussian law splits at the two
earlier leaders into bands with three different correct answers. Track all
ten logits. Each ReLU crossing can change their slopes, adding work to every
remaining layer. Integrating an early arrival can thus cost several times as
much as a late one. A point estimate pays only for the selected evaluations.

- For arrivals 3–6, share the prefix over 4, 4, 5 or 5 points. Give every
  band one point. Assign the next where it most reduces $q^2/n$ for mass $q$
  and count $n$. Bend the cuts toward label changes and balance offsets among
  cells touching the same edges. Weight hits by cell probability.
- For arrivals 7–10, propagate each change of slope to the output. Intersect
  the nine inequalities for the correct logit within each affine segment.
  Sum [Gaussian mass over the winning intervals](integration.md). No points
  are required on this coordinate.

Both branches stratify the other inputs within each placement. Write $d$ for
the gap between the previous leaders in CDF units divided by the tail above
fourth place. Under the [spacing law](../findings/variance.md#which-gaps-need-resolution),
$2d-d^2$ is uniform. Set it to $u^{1.25}$ for uniform $u$ and multiply
errors by $1.25u^{0.25}$ to concentrate work near ties. Truncating each
Gaussian above 5.5 removes less than $1.91\times10^{-7}$ joint probability.

Use the first 32 development learners' prices to give each placement roughly
inverse square root cost many repeats. Budget the branches separately.
Charge each setup 24,000, each planned history 720 and each planned point
36, plus actual matrix column products, support tests, interval operations
and reductions. An incomplete row uses the rest of that branch's budget.
Keep the relative weights of completed rows. This can bias the result.
Combine the two estimates with weights $1/6$ and $5/6$.

## What transfers to one layout?

Use 160 familiar learners, perturbation direction 2 at .002 and .004 and
four caps, 2.16M, 8.64M, 34.56M and 138.24M. Each prediction uses one
layout. Either share it across learners or draw one per learner. The latter
is shared over noise scales. Average the eight MSE ratios with equal weight.
Iid gets one fresh sample per 2,880 operations, with no input or label cost.

| MSE in iid units | Fixed layout | Fresh layout |
|---|---:|---:|
| Hybrid | .240 [.211, .269] | .252 [.220, .283] |
| Points throughout | .287 | .316 |
| Intervals throughout, same subcaps | .261 | .278 |
| Intervals throughout, one budget | .285 | .289 |
| Hybrid charged for all columns | .273 | .296 |
| Hybrid with equal subdivisions and independent offsets | .252 | .265 |
| Hybrid minus points | −.047 [−.093, −.0005] | −.064 [−.114, −.014] |
| Hybrid minus intervals with same subcaps | −.020 [−.048, .007] | −.026 [−.056, .004] |

The comparison with points is resolved on average. The one with all
intervals remains open at this replication count. The fixed grid has
mean signed error +.00126, versus −.00009 with fresh grids. About one
hybrid query in five stops early. All did under the full-column sensitivity.
The fixed-grid intervals condition on that grid.

Reference counts use $2^{22}$ independent inputs per perturbed weight set.
Subtract the estimated reference variance before pooling. Using products
of errors on separate halves changes ratios by at most .00125. Intervals
are simultaneous over six registered comparisons, resampling starts 20,000
times. See [registrations](../registrations.md). Reproduce with
`python -m experiments.hybrid --verify-all`.

These prices measure arithmetic. The late line integral follows from the model. The other
nine inputs and early point evaluations still use structured sampling.
This leaves [ARC's mechanistic requirement](strata.md#what-does-this-establish-on-arcs-example) open.

## What wins on a CPU?

Use [Prepared](../../az/estimators/prepared.py) on an AVX-512 CPU with GCC.
The [native kernel](../../az/estimators/prepared.cpp) groups histories by arrival,
then applies the original stopping rule in history order. Its cut uses active
columns. The CPU also evaluates padded lanes and rows after that cut.
Use these paths for latency tests only.

```python
from az.estimators.prepared import Prepared

points = Prepared(8_640_000, seed=5462000)
hybrid = Prepared(8_640_000, seed=5462000, integrate=True)
# Reuse the prepared queries on new 432-weight vectors.
p, h = points(weights), hybrid(weights)
```

On six familiar bases, use 128 new directions per base at both noise scales.
For each of four levels give iid the number of rows it can finish in each
method’s measured CPU time. Give each direction a new layout shared over
scales. The following means price grids as resident. Averages over new
layouts describe the risk before choosing one for reuse.

| MSE relative to equal-time sampling | Fresh | Precomputed bank |
|---|---:|---:|
| Hybrid | .845 | 1.052 |
| Points | .374 | .449 |
| More points, using 78–92% of hybrid time | .304 | .373 |
| Shifted family lattice | .389 | .471 |

The hybrid’s simultaneous 95% intervals were [.800, .890] and [.996, 1.108].
At the top level 88% of its time went to the late integral. Multiplying error
by CPU time gives 2.35 times the points cost. The points and lattice products
remain unresolved against each other. Building the grid for each model raises
the hybrid ratio to 6.82 against fresh sampling. Sharing the cost across
192 queries gives .88. These times depend on this Ryzen 7 7800X3D.

Compared with float64 the hybrid RMS difference is 0.0000084 and maximum
difference 0.000752. A single point near a tie caused the maximum.
All 12,288 early and late row counts agreed. A full dense charge for the
padded computation exceeds the nominal cutoff by 13–27% on average across
the four levels. See [arc-fast](../evidence/estimation.md) for the stricter stop,
independent segment checks, both clocks and precision controls.
