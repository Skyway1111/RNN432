# How two gates keep learning after they agree on the answer

> Two boundaries and their fluctuations predicted the next 4,096 updates of all ten weights after the comparison formed.
> Removing one source of noise in Adam's first moment reduced classification error 134-fold. Removing it in the second made errors worse.

[Geometry](../../az/overlap.py) · [Gradient edits](../../az/overlap.cpp) ·
[Recovery test](../../experiments/gate_overlap.py) · [Measurements](../../results/experiments/gate_overlap.txt)

[Forecast](../../az/centers.py) · [Noise edits](../../az/centers.cpp) ·
[Drift test](../../experiments/gate_noise.py) · [Measurements](../../results/experiments/gate_noise.txt)

## A change that preserves every choice

The smallest task selects the smaller of two independent standard normal inputs $x,y$.
The second logit minus the first is $d^\top[R[ax]_++ay]_+$.
Order the two units by positive then negative input weight and assume $a_i d_i<0$ for both.
For $x=su$, $s=\pm1$, $u>0$, just one unit $j$ is on after the first input.
Let $l,h$ be the two thresholds $-R_{ij}|a_j|/a_i$ in this order, and $A,B$ the two slopes $-a_i d_i$.
At $q=y/u$ the logit difference divided by $u$ is

$$B[h-q]_+ - A[q-l]_+.$$

For $l<h$ the choice changes at $c=(Al+Bh)/(A+B)$. The correct threshold is $s$.
Use $\lambda=A(c-l)=B(h-c)$ to measure how far the gates extend past each other.
Their shared width is $w=h-l=\lambda(1/A+1/B)$. Each input sign has its own $c,\lambda$.
Moving recurrent column $j$ by $\Delta\lambda\,T$ with $T_i=1/(|a_j|\,|d_i|)$
leaves $c$ unchanged. Even resetting both widths to zero preserves every strict decision.
Inside the shared interval, the slope is $S=A+B$. Outside, just one gate supplies the margin.

## What reopens the gates?

When $l\le s\le h$, increasing $\lambda$ improves the signed margin outside the interval by
$u$ per unit and leaves it fixed inside. The expected negative loss derivative in that direction is
$E[u\,\sigma(-|\mathrm{logit\ difference}|)\,1[q\notin[l,h],\mathrm{sign}(x)=s]]$.
For steep slopes, integrating in margin and radius gives

$$F \simeq \frac{3\zeta(3)}{8\pi w^2}(A^{-3}+B^{-3})=\frac{K}{\lambda^2}.$$

The approximation sets the Gaussian density to its peak inside the integral. This bounds the pressure
from above. The code also integrates the actual density and bounds the difference using $1-e^{-z}\le z$.
At update 8,192, median excess was 0.16%. Inputs in the smallest 1% by radius supplied 79.3%
of the pressure, missing the registered 80% threshold. The closest 1% by $|y-x|$ supplied 11.2%.
After resetting the same gates those shares became 1.2% and 33.9%.

Hold slopes and Adam's denominator fixed. Project a step onto $T$ before and after scaling by
$D=\mathrm{diag}(1/(\sqrt{\hat v}+\epsilon))$. The scalar time is
$\tau=\sum_t\eta_t\,(T^\top DT)/\|T\|^4$. Match the large-width pressure to the steep-slope
estimate at zero $F_0=\log(2)(1/A+1/B)/(2\pi(1+c^2))$.
Integrating $d\lambda/d\tau=K/(\lambda^2+K/F_0)$ predicts
$\lambda^3/3+(K/F_0)\lambda=K\tau$ after reset.

From update 8,192 this predicted width with relative squared error .0030 after 256 more updates
and .0208 after 1,024. At 4,096 it overpredicted mean recovery by 46%. On intact gates
the median width actually **fell** by .172. The scalar rule misses how the other weights move.

| Gradient after resetting at 8,192 | Mean width after 1,024 more updates |
|---|---:|
| Ordinary | .52686 |
| Delete the projection onto the current $T$ | .00338 |
| Delete only in Adam's first moment $m$ | .00026 |
| Delete only before squaring for $v$ | .52769 |
| Double the projection | .67187 |

Reversing it reduced width by 2.85 more than a matched rotation with the same gradient norm and edit size.
On intact gates, removing only the smallest 1% of examples' projected contributions accounted for
83% of the full deletion effect. Removing only the closest 1% accounted for 13%.

## Why the width can shrink

Near $c=s$, a displacement of a boundary produces a restoring gradient of slope
$H\simeq S/(8\sqrt\pi)$. A noisy batch keeps displacing the boundaries. The direction of the
restoring gradient itself depends on the weights, so its average over these excursions can move
the network along the surface of correct comparisons.

Sort the parameters by input sign, storing the readout difference once. Double its entry in $D$
because the two output rows move oppositely. Let $J$ be the two rows of boundary derivatives.
For each short block of updates we

1. Integrate the first two gradient moments at $c_s=s$ using the Gaussian inputs and real ReLU sectors.
2. Solve the discrete covariance equation for the two boundary errors and their momenta. Adjust the
   innovation variance for the moving boundary by integrating $2\log\cosh(Su(c_s-s)/2)$.
3. Include the covariance of the restoring gradient with the changing $J$ and the cost of increasing
   $S$ while $c$ fluctuates. Remove fast motion from the mean step with
   $I-DJ^\top(JDJ^\top)^{-1}J$. Update the squared-gradient estimate and repeat.

The initial transient uses the saved momentum. The two common readout components simply decay.
The calculation uses no future batches or fitted coefficients. It approximates a distribution of
trajectories, including the angular error $\sum_s E|c_s-s|/(4\pi)$ near the target.

| Start | Eligible of 384 | Mean width change over 4,096 steps | Forecast | Relative squared error, ten weights | Ridge |
|---|---:|---:|---:|---:|---:|
| 2,048 | 236 | +.44260 | +.44686 | .000030 | .001414 |
| 4,096 | 246 | +.01329 | +.01337 | .000108 | .001868 |
| 8,192 | 253 | −.17693 | −.17970 | .001072 | .006977 |

Relative squared error divides total squared residual by total squared movement.
Ridge learns from starts of opposite seed parity using sorted weights, geometry and moment features.
At 8,192 the full width forecast used 2.3% of the squared error of dropping curvature and
11.0% of the error of omitting the moving-boundary variance correction.

## Changing only the noise that moves the boundaries

Use a linear comparison with score $S(c_s u-y)$ on each first sign. Subtract the population
expectation from its batch gradient in $c$ to obtain $\xi$. Add $(r-1)J^\top\xi$ to the real
gradient entering either moment, before squaring for $v$. The conditional mean gradient is
unchanged up to quadrature. Every derivative along a constant-$c$ direction is unchanged per batch.
The experiment uses the known Gaussian distribution and labels.

At 8,192, average error over the last 2,048 of 4,096 further updates was .00107046.
Suppressing this noise only in $m$ lowered it to .00000800 in aggregate and improved all 253 starts.
The ratio was 134 [132, 136]. Suppressing it only in $v$ raised error 17.6%.
Halving or doubling the noise in both moments closely reproduced quadrupling or quartering
the batch size. Changing the slope split from 1:1 to 1:9 at fixed $S,c,\lambda$ multiplied
the pressure by 8.02 against an asymptotic 8.11. The reverse split did the same.

Across ten noise and batch interventions the forecast explained the signed changes relative
to ordinary training with relative squared error .00467 for weights and .0290 for widths.
For widths, ridge gave .0466 and a leave-one-out mean .312. After subtracting the average effect
of each intervention, predicted and observed width changes still correlated .956.

**Failure.** Suppressing noise in both moments made 239 of 253 forecasts fall back to persistence.
Predicted error was .000885 against .0000102 observed. The local stationary approximation breaks
as the denominator shrinks. Even the accurate mean error under suppression in $m$ alone hides an
underestimate of the residual boundary variance by a factor of 18.
The [stability test](stability.md) predicts the failure under joint suppression.

## Scope and checks

The recovery test used 256 starts (3300000–3300255), with 172 and 183 eligible at 2,048 and 8,192.
The drift test used 384 new starts (3310000–3310383). Eligibility requires the two signs and slopes
above and both true thresholds inside the overlap at the cut. Forks retain weights and both moments
except for the specified edits. Each start shares fresh Gaussian batches across treatments.
Signed widths are clipped to ±4 and ±32 respectively, with loss of orientation charged the minimum.
All eligible starts stay in the analysis. Forecasts preceded the outcomes. Independent checks used
autograd, angular integration and recounts of the saved states. Of the registered pointwise 95%
bootstrap criteria, 29/30 and 53/53 passed, resampling starts 20,000 times. These are dependent tests.
This accounts for growth after [formation](basins.md). It leaves initial sign choice, larger
networks and any saving in training time open.

Three of 38,855 saved states differed on replay, all from the batch-4,096 treatment of start
3310182. An independent PyTorch AdamW replay agreed with the rerun within $6\times10^{-14}$
per weight. The table and log use the rerun. The cause is unresolved. All 53 decisions agree.
