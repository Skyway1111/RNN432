# How far does integrating one input get us?

> The hybrid had 25.8% of sampling’s mean squared error at equal arithmetic. With prepared grids, weighted points won on CPU time.

[Protocol](../../experiments/arc/README.md) · [Simultaneous intervals](../../results/experiments/arc/report/bands.tsv) ·
[Accuracy and errors](../../results/experiments/arc/report/risk.tsv) · [Timing](../../results/experiments/arc/report/native.tsv)

For a fixed network, estimate how often it finds the second largest of ten
independent standard normals. The [hybrid](../angles/hybrid.md) conditions
on nine values. Vary the **last to arrive among the three largest**. For
arrivals 7–10, follow ReLU changes and intersect the correct logit’s winning
intervals against all nine rivals. Add their conditional Gaussian mass.
For earlier arrivals, where more recurrent steps remain, use weighted hits.
Late arrivals account for five sixths of placements.

This deduces one conditional probability. The distribution of outcomes
over the nine other inputs is still estimated by sampling histories. The
independent [review standard](../../experiments/arc/README.md) leaves the
full ten-input mechanistic challenge and surprise accounting open.

## Equal arithmetic

Each entry divides mean squared error by the risk of independent sampling
at the same budget, then averages over budgets and noise levels. Lower is
better. Give sampling one row per 2,880 scalar operations, with free inputs
and labels. Use 95% simultaneous intervals within each registered family.

| Panel | Hybrid, 13 budgets | Hybrid, four main budgets | New layouts, four budgets |
|---|---:|---:|---:|
| 192 new starts, clean | .264 [.240, .287] | .207 [.168, .246] | .285 [.229, .341] |
| Same starts, perturbed | .258 [.246, .270] | .235 [.214, .256] | .265 [.239, .291] |
| ARC example, perturbed | .211 [.201, .220] | .155 [.140, .170] | .239 [.214, .263] |
| Six named models, perturbed | .259 [.254, .265] | .220 [.209, .230] | .257 [.245, .269] |

Every one of the 26 noise-by-budget cells cleared parity for each of the
three noisy panels and the 48 altered-warmup starts. Individual bases can
be uncertain. Three cells across s0 and s4 included parity. On perturbed
ordinary starts, giving iid a fused or idealized active implementation
raised the 13-budget ratio to .314 or .356. Estimating the **change** from
clean to perturbed weights at the four main budgets gave .261 [.243, .279]
against paired iid using common inputs.

## What did integration buy?

On perturbed ordinary starts at the four main budgets, the points-only
method scored .332 versus .235 for the hybrid. The difference in iid risk
units was −.097 [−.129, −.065]. Replacing only the late integrals with
points cost .073 [.057, .089]. Another outer design using eight points
instead of integration cost .083 [.056, .110]. Changing the layout per
block cut the hybrid advantage over points to .048 [.010, .085], short of
the predicted .020 lower bound. Simpler equal subdivisions slightly beat
the hybrid’s chosen cuts here, by .009 [.001, .018].

Hold every history fixed and finish each grid without a cap. Write the
integral’s error as $e$ and point estimate minus integral as $d$. The
extra point risk is $E[d^2]+2E[ed]$. On these starts .056 came from the
squared difference and .009 from the cross term. On ARC’s perturbed example
those terms were .078 and .039. The second interval [.027, .052] refutes
the predicted ±.020 tolerance. Point errors can reinforce the error already
present in the histories. This [decomposition](../../results/experiments/arc/report/whole.tsv)
uses identical histories and unequal work.

## Equal CPU time

Single-thread AVX-512 on one Ryzen 7 7800X3D. These are four-budget averages
for perturbed ordinary starts with resident layouts. The bank uses the
faster measured ordering of precomputed independent inputs.

| Method | Relative to fresh iid | Relative to the bank |
|---|---:|---:|
| Hybrid H32 | .766 [.698, .833] | .954 [.870, 1.038] |
| Weighted points P32 | .378 [.351, .404] | .458 [.426, .490] |
| More weighted points Pwide | .320 [.293, .346] | .392 [.360, .424] |
| Shifted lattice Q32 | .400 [.365, .435] | .484 [.442, .526] |

Pwide beat both sampling baselines by the predicted margin across all
four panels. Its direct advantage over H32 was uncertain on the perturbed
ARC example. On ordinary starts the time times MSE difference between P32
and Q32 included zero. Both are sampling methods. H32 lost to fresh iid at
the lowest main budget and larger noise scale (1.184).

Building a new grid for **one query** reversed the result. H32 took 6.82
[6.18, 7.46] times the matched fresh risk and P32 took 8.97 [8.26, 9.67].
Sharing construction over 192 queries gave .896 [.821, .971] and .407
[.376, .438]. These are separate layout averages. Compilation is excluded.
See [direct trials](../../results/experiments/arc/report/clock.tsv) and
[wrapper timings](../../results/experiments/arc/report/interfaces.tsv).

## What was held out?

The ordinary and altered-warmup learners were unselected grouped float32
runs. [Rounding affects training](estimation.md), so these are distribution
tests. The six named bases include ARC’s example and were known throughout.
Only their 384 directions each were new. Pair .002 and .004 perturbations
along the same direction. Resample whole starts or directions within each
fixed base. Intervals condition on measured clocks.

All forecasts were sealed before reference hits. Two independent halves
gave 2²² rows per block, 2²⁶ for each named clean network. Subtract
$p(1-p)/(N-1)$ from squared error for reference noise. The opposite-half
product also gave .258 for noisy ordinary starts. The [clean example](../../results/experiments/arc/report/clean.tsv)
scored .953089 [.953021, .953157]. One accurate prediction of that number
cannot measure generalization. A separate calculation from the 52 pairs of
shards reproduced 100 pooled ratios and contrasts.

## Replay the sealed comparison

In a full clone with the [science environment](../../swarm/README.md#local-setup),
rebuild the tables without training or sampling. Use one BLAS thread.

```sh
out=$(mktemp -d)
git archive d8c25e75c4 registrations/arc-held | tar -x -C "$out"
r=results/experiments/arc
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$SCIENCE" -m experiments.arc.tables \
  "$out/registrations/arc-held" "$out/report" "$r"/calibration-{3,13}.npz
diff -qr "$r/report" "$out/report"
```
