# Prospective RNN432 comparison

This is the analysis plan for [ARC’s challenge](https://www.alignment.org/blog/algzoo-uninterpreted-models-with-fewer-than-1-500-parameters/).
Predict the probability that a network selects the second largest of ten
independent standard normals. Use first-index ties. Separate three questions.

1. Does the method beat independent sampling at the same scalar work?
2. Does it do so at the same elapsed time, with what preparation?
3. Which part of the improvement comes from deducing a decision region from the weights?

The independent read-only review rejected a full mechanistic claim.
[Weighted points](../../research/angles/strata.md) and
[lattices](https://www.alignment.org/blog/on-cumulative-squared-error-for-mechanistic-estimators/)
extrapolate from chosen inputs. The [hybrid](../../research/angles/hybrid.md)
deduces intervals of success for one input on late arrivals but still samples
the other nine. Even a numerical win leaves [deduction over the whole law](https://www.alignment.org/blog/competing-with-sampling/)
and surprise accounting open. This study does not estimate training loss.

## Targets and separation

Use every final model and every direction. [Cohort keys](cohorts.py) are fixed.
The ordinary group has 192 independent starts from 5300000. Transfer has
48 more from 5301000 with 24 each at half and double warmup. Use four noise
directions per start. [Acquisition](../../research/evidence/estimation.md)
used a grouped float32 implementation of the recipe. Eleven of 28 absolute
second-moment checks missed tolerance. Compare distributions without
assuming exact stock trajectories. Never select a learner by its accuracy.

ARC’s example and the five named zoo networks were all development bases.
Use 384 new directions per base. Pair the same iid Gaussian direction at
standard deviations .002 and .004 on all 432 weights, without renormalizing.
One block includes its own clean forecast and common reference inputs.
Six additional clean blocks measure the named networks individually.
Total 2,550 blocks, 9,078 weight evaluations per full schedule including
repeated clean weights. Only the noise is new on the named bases.

The shared layout seed is 5310000. New layouts use 5311000 + 5 times the
block number and the next four keys. Reuse within a block across variants.
Noise, independent references, direct sampling trials and start bootstrap
use separate roots 5330000 through 5360000 in increments of 10000.
The older live and switch grids retain all development choices.
No fitting, selection or grid search on this panel. Freeze the code first,
then seal all forecast shards together before computing any reference hits.

## Costs and predictions

[Forecasts](forecast.py) declare every supported cell. Blank cells are
structural. Abort on missing values, inconsistent identities or impossible
counts. Use 0.9M times powers of two through 230.4M (nine levels), plus
2.16M times powers of four through 138.24M (four hybrid levels).
At a scalar cap B give iid floor(B/2880) complete evaluations with free
inputs and labels. Report actual charges too. A stopped hybrid branch pays
its entire allocation. Column skipping, partial coverage and renormalization
can matter. Include a dense-charge rerun, fused iid at 2368 per row after
272 setup, sequential active iid, and ideal iid at estimated active price.
The latter uses the mean of the first 16,384 costs. Include free-input
scrambled Sobol prefixes and complete nets, plus two rank lattices.

H uses prefix-shared points on the earliest sixth of placements and
integrates the remaining five sixths. P uses points for all. G uses intervals
for all. Gsplit assigns the H subcaps. Flat variants use equal subdivisions
and independent offsets. P-late replaces just the late H integrals with points.
P-on-G uses G’s proposed histories. Joint and joint-8 compare interval and
eight-point averages with a second outer design. Use complete, identical
histories separately to measure the variance of point placement. These
uncapped diagnostics log work and never enter a capped win.

Warm single-thread prices use the two [native audits](../../research/evidence/estimation.md)
and the public [wrapper clocks](../../results/experiments/arc/) on one Ryzen
7 7800X3D. The primary clocks use the initial timings in each audit. Keep the
repeat and preparation schedules separate. Use monotone median curves rounded
up to 16 rows. Give the bank the better measured ordering. In the native
sensitivity table leave out-of-range inversions blank as NaN. Compare ideal
risk and actual float32 decisions on four fresh and four fixed independent
input streams. Fixed streams are reused across blocks. Order changes speed,
the recorded bank trials use identical row sets in input order.

Methods with arithmetic=0 in risk.tsv are latency controls. H32 and P32 use
AVX-512 float32 with the active cutoff and execute extra lanes. Pwide spends
the frozen larger point budgets from the pilot. Q32 is the shifted family
lattice. The named cap indexes a clock for these methods. Compilation is
excluded. Resident prices assume grids ready. Build and load prices amortize
setup over 1, 8, 32 or 192 models. New layouts priced at resident or shared
rates estimate expected reuse over possible grids. Only build1 charges
a distinct construction per query. Timing uncertainty is separate from
uncertainty about prediction errors.

## Decision rules

[Tests and thresholds](inference.py) are fixed for clean ordinary starts,
noisy ordinary starts, noisy example and the noisy six pooled. Average
ratios equally across supported caps and both scales in noisy panels.
Within a cell divide mean corrected loss by mean sampling variance at
matched cost. Differences use the same denominator. Separate test families
are named in the code. No inference across unrelated families.

* Primary arithmetic prediction, H below .50 iid over all thirteen levels.
  Over the four hybrid levels expect H and H-new below .40 and each to
  beat its P control by .02 iid units. Expect H-dense below .50 and paired
  change ratios below .80. The sign of H minus Gsplit is uncertain.
* Primary CPU prediction, resident Pwide below .65 of both fresh and bank
  iid. Expect lower MSE than H32 at less time. Expect H32-new below fresh
  but above bank on average, with build1 above fresh. Expect no clear
  difference in time times MSE for P32 versus Q32. Report losses at
  individual levels regardless of pooled outcomes.
* For full histories write point minus integral as d, integral minus truth
  as e. The extra risk is E[d²] + 2E[ed]. Expect positive net savings
  from integration and the cross term within ±.02 iid units. This tests
  cancellation separately from how much conditional noise is removed.
  Controls without a directional prediction are two-sided diagnostics.

[Reference](reference.py) uses two independent float64 halves totaling
2²² draws per block, 2²⁶ per named clean block. Recompute both ends of
each half by the standard PyTorch recurrence for the first block in every
shard. With p the observed proportion and N total, subtract p(1−p)/(N−1)
from squared error. Use the paired sample variance for changes, counting
joint hits. Keep negative losses. Check by multiplying errors on opposite
halves. The top-decile diagnostic squares the mean signed error per block.

Resample whole training starts, or directions within each fixed base.
Use the same 20,000 draws for related tests including overlapping panels.
Use two-sided simultaneous 95% bands from the maximum absolute standardized
deviation within each family. Claim a win only if the upper bound is below
one for risk ratios or zero for differences. Use the stricter thresholds
for predictions. Require an interval inside a stated tolerance for
equivalence. Split warmups descriptively. For named clean cases give six
simultaneous Clopper–Pearson input intervals. These do not estimate
variation across training starts.

## Replay

Use a full clone, the [science environment](../../swarm/README.md), GCC,
AVX-512 and libmvec. Set CUDA_VISIBLE_DEVICES='' and OPENBLAS_NUM_THREADS=1.
The fixed clock files let a replay use the original prices.

```sh
out=$(mktemp -d)
"$SCIENCE" -m experiments.arc.run smoke
parts=$("$SCIENCE" -m experiments.arc.run list)
"$SCIENCE" -m experiments.arc.run forecast "$out" $parts
"$SCIENCE" -m experiments.arc.run seal "$out" forecast
"$SCIENCE" -m experiments.arc.run reference "$out" $parts
"$SCIENCE" -m experiments.arc.run seal "$out" reference
"$SCIENCE" -m experiments.arc.tables "$out" "$out/report" results/experiments/arc/calibration-*.npz
```
