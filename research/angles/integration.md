# Which parts of the runner-up decision are worth integrating?

> Integrating the runner-up’s winning intervals beats warm float32 sampling at seven budgets on six familiar networks. One transfers.

**Status:** active

[Rank integral](../../az/estimators/refine.py) · [Gate sweep](../../az/estimators/refine.cpp) ·
[Gap integral](../../az/estimators/flow.py) · [Suffix calculation](../../az/estimators/flow.cpp) ·
[Position and magnitude rule](../../az/estimators/placement.cpp)

[Experiment](../../experiments/leader_integrals.py) · [Counts and timings](../../results/experiments/leader_integrals.npz) ·
[Per-model results](../../results/experiments/leader_integrals.txt) ·
[Standard rank](../../results/bench/refine_sigma0.002.json) · [Standard gap](../../results/bench/flow_sigma0.002.json)

Both methods take only the weights and an arithmetic cap. They condition on where the three
largest inputs occur. This determines which answer the task requires as one variable changes.
The model can choose any of ten outputs. Tracking which score actually wins is the useful deduction.
The assignment of the other inputs to quadrature points is a separate source of accuracy.

## Refine every rank

The [one-dimensional sweep](rank.md) integrates over the last arrival among the three leaders.
Its original outer rule represents the five lowest values by six possible spacing patterns.
More work eventually just averages that approximation more precisely. At 230.4 million operations
its squared error is 5.78 times the sampling baseline at weight noise .002.

In the refined rule, truncate each normal above H with tail probability $0.1/(900000 n)$ for $n$ levels.
By a union bound the probability removed across the ten inputs is at most $1/(900000 n)$.
Use CDF coordinates normalized on this truncated interval.

* The fourth-largest value has CDF coordinate F distributed as Beta(7,4).
  Given F, the two earlier leaders split the interval above F into three relative lengths.
  Draw their middle length as $d=1-\sqrt{1-u^{4/3}}$ and the first as $(1-d)v$.
  The extra power allocates more lines to close leaders. Weight each by $u^{1/3}$ and normalize.
* Below F, successively condition on the next maximum. Multiply F by the successive products
  of six unit coordinates raised to powers $1/6,1/5,1/4,1/3,1/2,1$.
  A final coordinate chooses a permutation of the seven lower positions.
* Each block covers a full Cartesian grid. Subdivide the F and gap coordinates first.
  More levels refine all ten coordinates, including the one assigning lower positions.
  The placement seed is one of 64 candidates selected using a geometric criterion.
* Collapse the first ReLU step by input sign. At coincident gate crossings, combine the slope
  changes before applying the next ReLU. On each affine interval, discard it if any rival
  defeats the required answer at both ends. Otherwise intersect the nine winning half-lines
  and integrate normal mass over contiguous wins. Ties go to the first output.

The sweep pays 24,000 for setup, 650 per planned line, used matrix columns, tests,
crossings, clipping and Gaussian probabilities. It stops and renormalizes completed lines if
the next line exhausts the cap. That truncation can introduce bias.

## Spend less on large gaps

Use the [smaller exponential spacing](gap.md) D. Two rival labels share the same state at D = 0.
The method checks D at .06, .22, .70 for a lower tie and .03, .16, .70 for an upper tie.
Cache the preactivations at the tie. At each check, recompute the suffix from the first changed
input, including gate switches. Evaluate the sixteen hidden units together in single precision.

A win at the tie ordinarily ends the calculation. Check again at the middle knot if the lead
is at most 2% of the logit range, or if the maximum arrives last. Halve the lead threshold on a
lower tie with the maximum first among the pair. Recheck a new first-knot win within 1% of the
range. Approximate the intervening winning intervals by clipping all margins along a chord.
Interpolate in $\exp(-D)$ with a midpoint correction and cube it to get survival probability.
The stopping rule can miss a rival that later overtakes a winner. Bias dominates at high budgets.

Each planned context costs 850, each tie 2,766 and a shifted suffix 464 plus 288 per recurrent
step. Reserve the maximum cost of both orientations before starting a context, then weight the two
branches by 2/3 and 1/3. Early stopping can disturb position balance. The layout was selected
from 256 candidates by agreement with their ensemble on unscored development weights.
That search and algorithm design precede the benchmark. Per-call costs include the geometry
allowance even when the grid is cached.

## Two held perturbation panels

Ratios below divide mean squared error by the expected error of independent sampling at the
full arithmetic cap. Each sample gets a cost of 2,880. Subtract the estimated variance of the
reference accuracy from squared errors. Columns use separate draws on the same six fixed models.
The rank panel uses 96 copies per base and noise scale, each with $2^{22}$ reference inputs.
The gap panel uses 1,024 directions per base, paired across scales, each with $2^{20}$ inputs.
The standard suite linked above uses a separate 32 copies and the mean work spent.

| Cap in millions | Rank .002 | Rank .004 | Gap .002 | Gap .004 |
|---:|---:|---:|---:|---:|
| .9 | .416 | .609 | .346 | .400 |
| 1.8 | .325 | .400 | .408 | .434 |
| 3.6 | .372 | .283 | .269 | .356 |
| 7.2 | .308 | .274 | .248 | .324 |
| 14.4 | .211 | .273 | | |
| 28.8 | .316 | .311 | | |
| 57.6 | .259 | .234 | | |
| 115.2 | .339 | .299 | | |
| 230.4 | .187 | .164 | | |

Giving the same rank contexts a few points per label interval also helps. At 230.4M this
control gets .344 and .298. A family lattice gets .332 and .289. The extra gain from the exact
sweep is smaller than its gain over independent sampling. At 7.2M and .002, freezing the
gap method's gates gives 194.02 and skipping the rechecks gives .599.

In randomized native single-model timings on a Ryzen 7 7800X3D, the gap method with cached
geometry beat fresh float64 sampling on each model at both noise scales and all four caps.
The largest simultaneous 95% upper ratio was .742 for elapsed time and .892 for arithmetic.
Resampling holds the model families and design choices fixed. Single precision sampling and
rebuilding the grid for each query each reversed the result on s1 at .002, 1.8M.
On the standard suite, at 230.4M the gap approximation loses with a ratio of 2.83 at mean spend.
The refined rank result is an arithmetic comparison. Its branching and grid construction are costly.

Run `python -m experiments.leader_integrals` for the table and intervals. Add `--verify` to
recompute one complete record per method, base and noise scale, or `--verify-all` for all records.
These checks reuse the archived time measurements. The native timers exclude process startup
and compilation. The standard benchmark includes compilation in the first duration.

## A faster sweep over all nine rivals

[Estimator](../../az/estimators/rivals.py) · [Grid](../../az/estimators/rivals_grid.cpp) ·
[Gate crossings](../../az/estimators/rivals.cpp) · [Replay](../../experiments/rival_sweep.py) ·
[All budgets](../../results/experiments/rival_sweep.txt) · [Study and controls](../evidence.md#estimating-accuracy-from-the-weights)

Hold nine inputs fixed. Move the latest of the top three from the fourth-largest value
up to 4.5. The true runner-up changes twice. At a ReLU crossing with incoming slope $s$,
the slope of its output jumps by $|s|$. Propagate that jump through the outgoing weights.
Between crossings each rival margin is affine. Intersect all nine inequalities and add
the Gaussian mass of every interval where the right answer wins. Truncating the ten inputs
above 4.5 removes less than 0.000034 probability. Float32 propagation can move crossings.

Use 110 lines per 0.9M operations. Stratify positions and magnitudes, giving extra weight
to rare placements. Choose each grid by agreement on unscored development networks.
Charge 8,192 for setup and 650 per planned line, then charge each completed operation.
When the cap binds, normalize by the mass completed. This can introduce bias.

**Which wins transfer?** For each of six familiar bases, use 192 fresh noise directions
at standard deviations .002 and .004. Estimate reference accuracy with $2^{22}$ fresh
examples per copy. The sweep beat dense iid at all nine arithmetic caps. At seven it also
beat fresh float32 iid including random number generation, measuring warm native time
on one core. Rebuilding the grid reduced the seven to one. On the example alone at .002,
five passed both comparisons. The 95% joint bands cover 108 primary comparisons.

At 115.2M operations the MSE ratios against warm float32 iid were .453 and .539.
Against points on the same grid they were .725 and .838. The latter comparison at .004
lost significance over the broader 1,662 comparisons. On 192 new learners this was the
only cap passing both sampling tests at both noise scales (.540 and .636 against timed iid).
On the known failure 2160041 none passed. A cached lattice with twice the arithmetic ran
faster at 115.2M and gave lower error at .004 on the six bases. Placement matters.

On [384 new directions of the example](strata.md#what-does-this-establish-on-arcs-example)
at .004, the sweep lost to dense iid at 0.9M and 3.6M with MSE ratios 1.34 and 1.55.
See [shared prefixes](strata.md) for a faster alternative at 0.9–7.2M.
In a full clone, run `python -m experiments.rival_sweep` to score the frozen evidence.
Add `--verify-all` to recompute 27,072 estimates and charges. This checks the portable
implementation against the archived AVX-512 program. Timings and joint bands come from
that program. See `python -m az.swarm result closing-rivals` for the full replay.
