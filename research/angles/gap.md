# Integrate the smaller gap between the three leaders

> Following gate changes as two ranks separate beats sampling on six networks at four budgets. At 100M operations the approximation loses.

**Status:** active

See [refined rank and faster gap calculations](integration.md) for the follow-up and stronger controls.

[Estimator](../../az/estimators/gap.py) · [Recurrent updates](../../az/estimators/gap.cpp) · [Experiment](../../experiments/gap_budget.py) · [Counts](../../results/experiments/gap_budget.npz) · [Results](../../results/experiments/gap_budget.txt) · [Standard benchmark](../../results/bench/gap_sigma0.002.json)

## One pass at a tie gives two possible labels

Let M > S > T be the largest three of ten independent Gaussian inputs. Under
Y(x) = −log Φ(−x), each input becomes a unit exponential. The top two spacings
G = Y(M) − Y(S) and H = Y(S) − Y(T) are independent exponentials of rates 1 and 2.
They are also independent of T and the lower values. The smaller spacing D has rate 3.

* With probability 2/3, H is smaller. At D = 0, S and T coincide, with M above them
  by an independent rate-1 exponential in Y. Either tied slot can become S.
* Otherwise M and S coincide, above T by a rate-2 exponential. Again either can become S.

Given the side, excess, positions and other inputs, open D by multiplying the survival
probabilities of M and S at the tie by exp(−2D) and exp(−D). All other inputs stay fixed.
An interval (a,b) on which the correct logit wins contributes exp(−3a) − exp(−3b).

## What the gates do

Run the network at the tie. On each orientation check the two moving slots against the
other eight logits and each other. For a lower tie use D = .07, .24, .67. For an upper
tie use .04, .17, .65. Stop at a win. Winners already ahead at the tie skip the sweep,
except those within 2% of the logit range, checked at the middle knot. Halve this
threshold for a lower tie when M precedes S. Continue a failed recheck to knot three.

For a shifted input, a precomputed linear response through a typical gate pattern supplies
the first estimate at all later positions. At each position add the effect of
ReLU(z′) − ReLU(z) − P(z′ − z) for the old and new preactivations and the assumed mask P.
Only gates off the assumed pattern need work. Propagating each correction before
processing later gates gives the exact recurrent response to the input change, up to rounding.
Freezing the gates instead makes the 7.2M risk more than 170 times sampling's at σ = .002.

Between checked points interpolate all nine margins against the runner-up.
Intersect their winning half-lines in chord coordinate x. Map x back to
D = a + (b − a)x / (β + (1 − β)x), choosing β from the physical gap at the midpoint.
Skip this correction when skipping a knot. With budget left, split the first winning
chord at the earliest sign change in the earliest layer with any changed gates and
recompute its suffix. This can miss earlier bends at later layers. A win can reverse
and a final loss can recover. Both are ignored. At a budget cutoff, extrapolate the
last losing chord or retain the tie prediction if no chord was evaluated.

## The other coordinates and the budget

Φ(T) has a Beta(8,3) distribution. In CDF coordinates, the next value is Φ(T) times the
seventh root of an independent uniform and the remaining six are uniform below that.
Each marginal uses equally weighted, equally spaced nodes matching the first three
uniform moments. The joint rule is approximate. A matching of positions gives every
ordered M,S pair m orientations, m the nearest integer to (budget − 50,000)/380,000.
There are 45m ties. One of 32 assignments was selected for agreement with the
ensemble on development weights. This costs five bits of layout choice. Knots,
thresholds and priorities are additional design choices. No reference accuracy enters.

The charge includes 2,048 setup operations, 850 per tie for input geometry even on
cache hits and 2,656 for a tie pass less 16 per skipped recurrent column. Mask and
response construction depend on active gates. Each checked shift pays for the two
responses, corrections at every subsequent position, final scores and interval roots.
A shift must fit a reserve of 15,400 operations. Each split pays for its suffix.
This is a scalar arithmetic convention. CPU latency includes compilation on first use,
and warm sampling also benefits from parallel evaluation across inputs.

## What survived validation

640 perturbations per fixed network, with paired noise at two scales, each have
two independent 2¹⁹-input reference counts. Subtract the estimated reference variance.
Bootstrap whole perturbations within network, keeping scales, budgets and methods paired.

| Operations | 0.9M | 1.8M | 3.6M | 7.2M |
|---|---:|---:|---:|---:|
| MSE / full-cap iid, σ = .002 | .319 | .325 | .289 | .292 |
| ARC example alone | .191 | .166 | .124 | .103 |
| MSE / full-cap iid, σ = .004 | .358 | .364 | .345 | .351 |
| ARC example alone | .269 | .220 | .295 | .260 |
| MSE / actual-spend iid, σ = .002 | .269 | .318 | .256 | .274 |
| Skip the split, actual-spend iid, σ = .002 | .237 | .276 | .231 | .253 |

All 30,720 primary calls stayed within their caps. The 128 simultaneous 95% upper
bounds are below .788 under the standard 2,880-operation iid charge. The cheaper
no-split method beats the primary at actual spend on all eight comparisons. With sparse
iid products, s3 at 7.2M and σ = .002 is inconclusive. On the first 128 copies per base
at 7.2M, conditional MSE at σ = .002 is .00165 versus .00328 with straight chords and
immediate tie acceptance. Drawing one gap per orientation retains the placements but
loses most of the advantage. These two methods cost different amounts.
At 7.2M the warm time per model was 1.071 ms versus .761 ms for compiled iid on this CPU.

The wider-budget test uses 96 fresh copies of each base per scale. At 100M the
MSE ratios rise to 1.467 and 1.236. With 24 copies at each of six training ages,
early checkpoints are less reliable. These ages reuse the same five training runs.
No inference about a population of new learners follows from resampling perturbations.

Run with CUDA hidden and single-threaded BLAS. The check regenerates the first
independent reference of every group. The full experiment recomputes the forecasts
and conditional references. Add `--recount` to regenerate all stored counts.

```sh
python -m experiments.gap_budget --check
python -m experiments.gap_budget --selection
python -m az.bench gap --budgets 9e5,1.8e6,3.6e6,7.2e6
```
