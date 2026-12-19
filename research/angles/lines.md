# Integrating over straight gaps between the leaders

> Following all nine rivals as the top two inputs separate beats random sampling at nine budgets on 192 trained networks.

**Status:** active

[Estimator](../../az/estimators/line.py) · [Score intervals](../../az/estimators/line.cpp) ·
[Network](../../az/estimators/flow_kernel.h) · [Grid](../../az/estimators/placement.cpp) ·
[Experiment](../../experiments/gap_lines.py) · [Measurements](../../results/experiments/gap_lines.npz) ·
[Results](../../results/experiments/gap_lines.txt) · [Standard benchmark](../../results/bench/line_sigma0.002.json)

## What does a correct answer depend on?

Let $M>S>T$ be the largest three of ten independent standard normals. Keep their positions
and the eight values at or below $T$ fixed. Set $t=\min(M-S,S-T)$ and write
$M=m+2t, S=s+t$. At zero, either $s=T$ (a lower tie) or $m=s$ (an upper tie).
For each ordering, the runner-up position $q$ stays fixed along this line. Which logit wins can change.

The Jacobian in $t$ and the free tie value is one. Write $Q$ for the normal survival function,
$\phi$ for its density, and $\alpha=2m+s$. The conditional density on each side is

$$2\phi(m)\phi(s)\exp(-\alpha t-5t^2/2)/Q(T)^2.$$

The exponential integrates to $L=\sqrt{\pi/10}\,\mathrm{erfcx}(\alpha/\sqrt{10})$.
Use two lower ties for each upper tie. In the lower case draw $m$ above $T$. In the upper
case draw the lesser of two such normals for $s$. The importance weight on either side
is then $3L\phi(s)/Q(s)$. Average both orderings per tie and normalize the weights.

For each rival $j$, integrate the condition $z_q-z_j\ge 0$ between consecutive changes
of the ReLU masks, with first-index tie breaking. Within a fixed mask the logits are affine
in $t$. A crossing into a winning interval contributes the following probability, and an
exit subtracts it.

$$P(t>u\mid m,s)=
\frac{\mathrm{erfc}((\alpha+5u)/\sqrt{10})}{\mathrm{erfc}(\alpha/\sqrt{10})}.$$

## Where does approximation enter?

- At a tie, compute the whole trajectory once. As the gap opens, start at the earlier
  moving input and update only the affected suffix. Check a lead again if it is small,
  the maximum is last, or linear extrapolation puts a rival ahead soon.
- At adjacent test points with a possible crossing, find the first differing mask.
  The preactivation there is affine over the interval since the earlier masks agree.
  Interpolate it at the midpoint, then redo the remaining steps. Crossing zero on
  the first input requires a fresh pass. A small extrapolation of the refinement
  corrects part of the interpolation error.
- A rival can win between two apparently safe points or beyond the last check.
  The [earlier gap rule](integration.md) has a curved input path and does less checking.
  Neither method certifies the tails.
- Stratify the other inputs using the third-largest CDF law, Beta(8,3), and conditional
  uniform ranks. Of 128 grids, choose one by agreement among predictions on separate
  perturbations of the first 48 models. The seven-bit choice and design decisions
  are prior information. No measured accuracy enters a query.

Charge 2,048 operations for setup, 850 per planned tie even with a cached grid, 2,798
per evaluated tie, 528 per endpoint or midpoint, 288 per repeated recurrent layer and
16 per mask scan. Reserve the entire worst-case next tie before starting it. Between
the nine tested budgets use the largest affordable level. The minimum is 900,000.

## Fresh perturbations of ordinary networks

The [192 networks](../../data/terminals.npz) used every initialization from 2160000 through
2160191 after $2^{20}$ ordinary FP32 AdamW updates with batch size 1,024. The file contains
the weights, initialization seeds, training segment boundaries and grouped CUDA generator
keys. Each 96-model batch received distinct random inputs per network. This panel was available
during development. It tests new noise on known weights.

For each network use four independent directions at both noise levels. Subtract estimated
reference variance from squared residuals using $2^{22}$ fresh inputs per copy. The
denominator gives iid sampling the **full cap** at 2,880 operations per row. The
[standard benchmark](../../benchmarks.md) uses mean work spent and a different panel.

| Cap in millions | Line .002 | Line .004 | Earlier gap .002 | Earlier gap .004 | Rank refinement .002 | Rank refinement .004 |
|---:|---:|---:|---:|---:|---:|---:|
| .9 | .414 | .631 | .399 | .442 | .497 | .618 |
| 1.8 | .430 | .522 | .371 | .442 | .372 | .403 |
| 3.6 | .413 | .490 | .364 | .404 | .308 | .306 |
| 7.2 | .557 | .560 | .344 | .450 | .244 | .230 |
| 14.4 | .450 | .486 | .489 | .587 | .316 | .272 |
| 28.8 | .385 | .377 | .829 | .867 | .359 | .332 |
| 57.6 | .424 | .486 | 1.433 | 1.231 | .227 | .237 |
| 115.2 | .513 | .581 | 2.329 | 2.454 | .277 | .289 |
| 230.4 | .550 | .507 | 4.701 | 4.378 | .211 | .211 |

At the largest cap the ratio to the earlier gap method is .117 [.098,.140] at .002 and
.116 [.097,.138] at .004. Intervals are pointwise 95% over whole training starts. Rank
refinement uses a separate price for nonzero activations. Finite stratified points on
the same lines lose at 1.8, 3.6, 14.4 and 28.8M at both noise scales. The lattice sampler
wins at the largest cap with .333 and .319. Structured sampling remains a strong control.

Three interleaved warm native CPU timings per case include Gaussian generation and ranking
for sampling. Convert time ratios to affordable draws, rounding up to multiples of 16.
The line integral beats FP64 iid at every level and has no common win over FP32 iid at
both noise levels. At 230.4M it takes a median 8.04 ms. Timings describe the measured
host with resident geometry. Grid construction in this port uses equivalent scalar quantiles.

Run `python -m experiments.gap_lines` for paired intervals, `--quick` for four full
case checks or `--full` to regenerate all predictions, prices and reference counts.
Both checks use stored timings. The experiment reads raw arrays only for comparison and scoring.
