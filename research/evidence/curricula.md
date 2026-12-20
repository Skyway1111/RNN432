# Predicting and steering an individual training run

> A smaller simulation forecasts much of early learning. Ranking training sets depends on the initialization and the clock.

## Forecast from initial weights

The target uses the [CPU learner](../../az/learner.py), 1,024 fresh Gaussian
rows per update and the stock schedule. The forecaster sees no target batches.
For the original float32 reduction order use the [protocol environment](../../swarm/README.md#local-setup).

```python
from az.learner import initial
from az.forecast import forecast, simulate

w0 = initial(5570000)[0]
p = forecast(w0, through=4096)
assert p["weights"].shape == (3, 432)
w, m, v = simulate(w0, [6000])[0]
```

The [forecast](../../az/forecast.py) simulates 256 rows per update. Each 90 rows
visit all ordered leader pairs. A scrambled Sobol stream per pair draws their
values by inverse order statistics, then the eight others below the runner-up.
A regression fits displacement and most recent increment separately per matrix
using virtual displacements through that age. Scale the two Adam moments
separately. Group coordinate RMS errors by location, movement magnitude and
whether the source has the largest input gain. These are typical errors within
groups, without a coverage guarantee for an arbitrary initialization.

The [tables](../../data/forecast.npz) use 24 other starts. Test on **104 new
initializations** with two independent training streams each. Squared errors
below divide sums across starts and coordinates by the corresponding sums for
leaving the weights at initialization. The virtual prediction is a single
simulated model. The mean prediction combines ages.

| Updates | Mean weight error ratio | Virtual choice agreement | Agreement on actual errors |
|---:|---:|---:|---:|
| 4,096 | 0.405 | 65.8% | 58.9% |
| 32,768 | 0.737 | 74.9% | 28.9% |

At 4,096 two real runs from one start agree on 71.6% of choices. The balanced
simulation beats same-cost iid by 7.14 points. Balancing just runner-up identity
already gets 64.25%. At 32,768, half the squared distance between real siblings
accounts for 42.7% of the frozen error and 77.4% of the recent increment energy.
This estimates the uncertainty left by unknown batches. The forecast misses
much of the remainder. Its error ratio for the most recent increment is 0.953.

Pass an array `x` of shape (rows, 10) to `forecast(w0, x)`. The output
`prob` predicts choices by combining the virtual logits with a prior from labels
and development models. At 32,768 its mode agrees on 82.14%, the prior alone
on 82.09%. Running the mean weights achieves only 21.43%. These are distinct
objectives. The forecast of time to sustained 75% missed by 5,335 updates on
average, worse than the 4,699 of the development median.

The six calibrated ages double from 1,024 to 32,768. `simulate` alone supports
arbitrary steps through the full schedule, with no claim of late accuracy.
The simulation spends one quarter as many training rows. Developing its
calibration took more compute than a single real trajectory. See the
[registration and replay](../evidence.md) for `init-future`.

**Independent forecast check.** On another 96 starts with two ordinary
continuations each, averaging two batch-128 paths gave 1.021 [0.978, 1.064]
times the calibrated weight error of one batch-256 path at 32,768. After
subtracting the common choice pattern, the Brier improvement was −0.000178
[−0.000675, 0.000318]. This rules out the predicted gain above 0.001.
In a separate 64-start test, a weaker early second-moment correction cut
raw squared weight error by 25.8% at 4,096 with no clear choice gain.

Only 0.21% of recurrent entries in the ensemble study were below −3,
yet they held 57% of the squared recurrent norm. In a truncated check
on 57 new starts, the unit with the largest input gain at 16,384 supplied
51 of the 56 extreme connections at 32,768. Most starts had none. A
gradient forecast failed to distinguish them reliably beyond a simpler
gate-rate rule. One of 28 interventions supplied 57% of the apparent
effect of flooring Adam’s denominator. The causal test remains incomplete.

## Which comparisons to practice

On 96 fresh starts and **one common pool**, predict the deficit in probability
of the correct answer after 10,240 steps relative to other starts. This is
the magnitude of the correct logit gradient after subtracting the typical
value for that example. Two independent ordinary simulations per start and
16 reference models supplied these scores. Pick the higher score in each pair
for steps 10,241–14,336 and save its partner for 19,457–23,552. This maximizes
the predicted pressure in the first block over all allowed pair swaps.

Require 75% accuracy at three checks spaced 512 updates apart. Record the
first check, cap time at 24,064 and retain all misses. Mean times were 16,885
in random order, 17,456 with higher scores first and 18,336 with lower scores
first. The last schedule delayed learning by 1,451 updates [890, 2,011] with
simultaneous 95% intervals. The first failed to beat random order. Subtracting
the same contrast on the wrong initialization gives 1,355 [125, 2,585].
This clears zero but misses the registered lower bound of 256.

On independent cases at 15,360, higher scores first gained 4.89 percentage
points on the predicted difficult half and lost 1.71 on the other half.
The complementary exposure reversed this split. Predicting pressure works
better than predicting the net effect on time. See `training-chooser`.

## Exact extremes for two inputs

At seed 5593006 choose one of each of six pairs of blocks. The alternative
maps $(x,y)$ to $(-y,-x)$, preserving label, signed gap and norm. Try all
720 permutations of each set. Run 256 updates per block with 16 rows per
update and a common Gaussian tail, ending at 4,096. Here the clock records
the **end** of 32 consecutive updates at or above 90% population accuracy.
Every one of the 46,080 courses succeeds.

| Criterion | Fastest | Slowest |
|---|---|---|
| Ordered sequence | FEGBCD in 558, 48 ties | DFKCBA in 2,632, unique |
| Mean over orders | GHCDEF in 974.49 | GHIJKL in 1,736.76 |

The faster set wins all 720 order-matched pairs. A common shift changes which
ReLUs receive gradient even at the same gap. In a separate order study,
transplanting weights after 1,536 steps transferred 1,682 updates of delay.
Transplanting the two Adam moments transferred 17. Changing the second-moment
decay early had a strong effect. The optimizer helped write a difference into
the weights. A forecast from initialization often found a fast course but did
not reliably beat equal-cost random search. Other starts had censored courses,
including some that only succeeded far beyond this horizon.

Retrieve the actual inputs and labels from a full clone. For a different
criterion choose `latest`, `fast_set` or `slow_set`. The last two use a
canonical order. The solver at `9ce5e7be` shares identical prefixes exactly.
The exhaustive search for this example cost 137,413,632 updates.

```python
import numpy as np
from az.evidence import arrays

with arrays("teaching-search", "evidence/courses5593006") as z:
    order = z["earliest"]
    w0 = z["weights"]
    x = np.concatenate([z["blocks"][order].reshape(-1, 16, 2), z["suffix"]])
    y = np.concatenate([z["block_class"][order].reshape(-1, 16), z["suffix_class"]])
    assert np.array_equal(x.argmin(-1), y)
```

These extrema apply to the specified FP64 two-input training procedure and
finite candidate family. Changing the horizon or the initialization can change
which sequence is slowest and which ever succeed.
