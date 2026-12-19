# Estimate accuracy by reusing the same input history

> With cached grids, sharing prefixes gave 26–35% of warm float32 sampling’s MSE. Equal-mass cuts were competitive.

**Status:** active

[Estimator](../../az/estimators/strata.py) · [Kernel](../../az/estimators/strata.cpp) · [Grids](../../data/strata.npz) · [Replay](../../experiments/strata.py) · [All 24 comparisons](../../results/experiments/strata.txt)

## What gets reused?

Fix the positions of the top three values. Call the last of them to arrive $X$.
The other two have values $A>B$ at positions $i,j$. Let $U$ be the fourth largest
input. Conditional on the other nine values and the chosen positions, $X$ is
a standard normal restricted to $X>U$. The calculation truncates at 4.5, dropping
at most 0.000034 probability across ten inputs.

| Value of $X$ | Correct answer |
|---|---|
| $U<X<B$ | Position $j$ |
| $B<X<A$ | Position of $X$ |
| $A<X$ | Position $i$ |

Compute the hidden state up to $X$ and the recurrent product $Rh$ once.
Each trial value now costs only $[Rh+aX]_+$ and the remaining steps.
A late arrival makes extra trials especially cheap. Group 16 histories with the
same arrival time, evaluate a few points per history and sum their weighted hits.

**Live integration.** The [sweep](integration.md#a-faster-sweep-over-all-nine-rivals)
locates all ReLU switches and winning intervals for a given history in real arithmetic.
The registered version here used 146 histories per 0.9M operations and float32
propagation. On two terminal cohorts its MSE was 0.235–0.320 times dense iid at
equal arithmetic. It lost to warm float32 iid at every budget. Counting unused
vector lanes and imposing the stricter cap raised the arithmetic ratios to 0.327–0.504.

**Weighted points.** After seeing that result, we kept the histories and traded
exact intervals for speed. Each label band gets a point. Where development
networks often change correctness, split again. For a piece of mass $w$ and
conditional hit probability $p$, one random point contributes $w^2p(1-p)$ to
variance. Choose splits using this quantity and select fixed locations by agreement
with live calculations on development models. The `mass` control splits bands by
Gaussian mass alone. The `uniform` control ignores label boundaries. All three
get the same point counts, location search and arithmetic.

## What transferred?

This follow-up was exploratory. Forecasts were locked at `c8fe83e` before the new
reference draws. Grid selection used ARC’s example and zoo seeds 0–4, plus noisy
copies of those six. All 704 test starts were separate from these development models.
These starts had appeared in other research. Two groups of 192 at update 1,048,576
got eight perturbations each. A third group of 320 at update 65,536 got six.
Pair noise scales 0.002 and 0.004 for 9,984 copies. Use $2^{20}$ independent float64
reference examples per copy and subtract the variance of that estimate from MSE.

| Baseline for the weighted points | MSE ratio across groups, scales and budgets | Largest joint 95% upper limit |
|---|---:|---:|
| Dense iid at equal arithmetic | 0.313–0.421 | 0.484 |
| Fresh float32 iid at equal warm time | 0.256–0.345 | 0.397 |
| Prelabelled float32 iid at equal warm time | 0.308–0.432 | 0.496 |

The timed baselines get ideal iid variance at the measured count. Fresh includes
generating inputs and labels. The bank comparison prices throughput. Intervals use
20,000 resamples of starts, simultaneous over both noise levels and four budgets
within each group and baseline. They condition on the measured times and grids.

- **Arithmetic.** Live integration was more accurate in all 24 comparisons.
- **Latency.** The archived native implementation ran in 9.41–77.27 µs per model
  on a Ryzen 7800X3D with warm grids. Live took 4.89–5.63 times longer. The
  development search cost about 73 CPU seconds once. The selected grid takes
  18–153 kB per budget. Timings exclude search, compilation and loading.
- **Attribution.** Splitting at likely changes cut conditional MSE to 0.820–0.919
  of equal-mass cuts on the first two directions. Error from the other nine inputs
  can offset that gain. No budget resolved an overall win over equal-mass cuts at
  both scales within any group. A larger cached lattice was competitive at higher
  budgets. The result leaves the value of learning the cuts unsettled.

## What does this establish on ARC’s example?

[Recount](../../experiments/example_noise.py) · [Predictions and counts](../../results/experiments/example_noise.npz) · [Joint intervals](../../results/experiments/example_noise.txt)

Use 384 new Gaussian perturbation directions of the example, paired across scales,
and $2^{19}$ new float64 inputs per direction. The base was used for development.
Mean accuracy falls from 95.3% to 92.3% and 84.8%. Ratios divide reference-corrected
MSE by the ideal iid variance at $\lfloor B/2880\rfloor$ trials.

| Budget in millions | Weighted points .002 | .004 | [110-line sweep](integration.md#a-faster-sweep-over-all-nine-rivals) .002 | .004 |
|---:|---:|---:|---:|---:|
| 0.9 | .267 | .327 | .500 | 1.342 |
| 1.8 | .200 | .268 | .385 | .783 |
| 3.6 | .165 | .202 | .499 | 1.546 |
| 7.2 | .131 | .232 | .260 | .355 |

Resample directions jointly over 56 comparisons. All eight weighted-point upper
limits are below 1. Every difference from the mass and uniform controls includes
zero. The sweep uses a different grid from the 146-line live method above.
Run `python -m experiments.example_noise --verify` to score saved predictions and
rebuild one direction. Use `--verify-all` for all 384.

[ARC’s challenge](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/)
also asks how the estimate follows from the weights. The point method counts
weighted successes. The sweep deduces the winning intervals for each fixed history.
Both approximate the distribution of the other nine inputs with selected histories.
The numerical wins leave that extrapolation unexplained.
[ARC distinguishes quasi-Monte Carlo from mechanistic estimation](https://www.alignment.org/blog/on-cumulative-squared-error-for-mechanistic-estimators/).

## How much does integrating one input buy?

[Experiment](../../experiments/conditional_integral.py) · [Predictions](../../results/experiments/conditional_integral.npz) · [All comparisons](../../results/experiments/conditional_integral.txt)

Given a history, let $p$ be its conditional success probability and $Z$ the weighted
hit rate from eight points. Give each label band a point, then split by mass, with
one independent uniform quantile per piece. Since $E[Z\mid\text{history}]=p$,
replacing $Z$ by $p$ removes exactly $E[(Z-p)^2]/m$ from MSE for $m$ equally
weighted histories. The remaining error comes from which histories we used.

On 160 familiar starts with new randomized layouts, that penalty was .105 and
.074 times full-budget iid MSE at noise .002 and .004. One draw per history
would cost 2.32 and 2.25 iid units of error. These are fixed-history comparisons.
At equal arithmetic caps the float64 sweep beat the eight points in all eight
comparisons and a shifted lattice in four. Balancing the remaining inputs saved
more, .197–.384 iid units over independent draws within the same 240 placements.
Adding joint balance to marginal balance gave no resolved improvement.

Use `python -m experiments.conditional_integral --verify-all` to replay the four layouts
per start on direction 1 of the [line panel](lines.md), at 2.16–138.24M. The sweep
pays 24,000 plus 720 per history and active operations. It stopped early in 73
of 5,120 cases. The points get credit for prefix reuse. All intervals resample
starts jointly over both scales and all caps within each comparison family.
This development check leaves wall time and the outer approximation open.

## Reproduce

The estimator needs a C++17 compiler with GNU vector extensions. From the repo root
in the [science environment](../../swarm/README.md#local-setup),

```python
from az import model
from az.estimators import strata

w = model.load("example")
for budget in strata.CAPS:
    print(budget, strata.estimate(w, budget), strata.estimate(w, budget, rule="mass"))
```

The pair is estimated accuracy and charged multiply-add equivalents. The charge
includes 2,048 for setup, 720 per planned history and all padded lanes.
In a full clone, `python -m experiments.strata` recomputes ratios and matched
counts from the saved predictions and clocks. Add `--verify-all` to replay
119,808 predictions and charges across all three rules. The [original study](../evidence.md#estimating-accuracy-from-the-weights)
is `centerline-transfer`. Its report gives the full timing protocol, grid construction,
controls, numerical checks and correction to the separate area baseline.
