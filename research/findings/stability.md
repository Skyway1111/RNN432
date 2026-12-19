# Why a quieter comparison can start oscillating

> The ten-weight model can begin oscillating thousands of updates after a noise edit. Damping the predicted direction delayed it.

[Forecast](../../az/stability.py) · [Intervention](../../az/stability.cpp) ·
[Experiment](../../experiments/instability.py) · [Measurements](../../results/experiments/instability.txt) ·
[Independent check](../../experiments/stability_check.py) · [Residuals](../../results/experiments/stability_check.txt)

The [two decision thresholds](overlap.md) move when a minibatch has too many close calls on
one side of the boundary. We can subtract the random part of this force while preserving
the mean gradient. If we do this before both Adam moments are updated, the thresholds
grow very quiet. Then the two units start alternating between opposite errors.

The [earlier forecast](overlap.md#changing-only-the-noise-that-moves-the-boundaries) failed
on this intervention. It assumed stationary fluctuations. Here is a way to predict the
failure and use it to forecast the connections that grow afterwards.

## A clock inside Adam

Let $S=A+B$ be the slope of the active comparison. Write $J$ for the two rows of derivatives
of its decision thresholds $c$ with respect to the weights. For a small displacement $e$ from
the correct thresholds, the restoring gradient is approximately $H J^\top e$. In the steep
limit the probability density at $y=\pm u$ gives

$$H = S\int_0^\infty u^2 e^{-u^2}\frac{du}{2\pi}=\frac{S}{8\sqrt\pi}.$$

Let $D$ be the diagonal inverse Adam denominator. In the eight coordinates with readout
contrasts, double their entries of $D$. Freeze the slow variables for one step.
For a unit eigenvector $q$ of $JDJ^\top$ with eigenvalue $\lambda$, put
$d=\eta H\lambda$. Eliminating the momentum from the two update equations gives
the following recurrence for the displacement $z=q^\top e$.

$$z_{t+1} = [1+\beta_1-(1-\beta_1)d]z_t-\beta_1 z_{t-1}.$$

At $d_*=2(1+\beta_1)/(1-\beta_1)$ one root reaches $-1$. Further amplification makes
alternating errors grow. Removing noise lets the second moment decay. This increases $D$
until this threshold is reached. Alternation then supplies its own squared gradient.

Starting at update 8,192, integrate the slow drift in blocks of 16 using the exact Gaussian
sector geometry. For each block crossing the limit, add squared gradient
$E H^2 (J^\top q)_i^2$ to the target second moment of connection $i$. Increase $E$ from
zero until the predicted largest $d$ is back at the limit. Use the resulting covariance
$Eqq^\top$ to correct the next drift for curvature. This is a local approximation. It
neither simulates individual training inputs nor fits a delay.

## Forecast first, then intervene

Of 384 starts (3320000–3320383), 260 had both comparison boundaries in the overlap.
Each retained its weights and moments. The ten treatments shared fresh Gaussian batches
of size 1,024 for 6,144 more steps. All starts retained the required orientation.
The first visible burst was the first of four consecutive updates after step 1,024
with $\|c_{t+1}-c_t\|/2>0.0003$. This amplitude alone also fires on ordinary noisy training.
The predicted sign reversal and direction distinguish the two situations.

| Treatment after noise removal | Limit | Forecast crossing | Measured crossing | First burst |
|---|---:|---:|---:|---:|
| Standard rate and momentum | 38 | 3,963 | 3,966 | 3,987 |
| Rate × .75 | 38 | 4,441 | 4,443 | 4,465 |
| Rate × 1.30 | 38 | 3,534 | 3,539 | 3,559 |
| Momentum .80 | 18 | 3,029 | 3,030 | 3,053 |
| Momentum .95 | 78 | 4,847 | 4,858 | 4,879 |

Entries are mean elapsed updates. Across the five treatments mean absolute errors were
5.53 [4.97, 6.12] updates for the crossing and 25.83 [25.09, 26.59] for the visible burst.
Using a 20-step delay from development reduced the latter to 8.04. A ridge fit on starts
of opposite parity got 27.3. A common limit of 38 missed the two momentum conditions by
913 steps. Freezing the denominator prevented every burst.

* **Direction.** In the first 32 steps of each burst, the forecast direction accounted for
  99.35% of squared motion in the two thresholds and 79.94% in the ten weights.
  Successive changes reversed 91.3% of the time. In ordinary training this was 9.8%
  and no start reached the stability limit.
* **Causal test.** At each step subtract 40% of the proposed update along
  $D J^\top q/\lambda$, measured by $q^\top J\Delta w$. Damping the larger mode delayed
  the burst by 371 [354, 389] steps relative to damping the smaller one. The predicted
  delays had mean absolute error 7.49. Scaling the entire step to the length that damping
  would give at its own state left a 348-step difference.
* **Connection growth.** The ten-weight forecast's squared error was .0000701 of total
  squared movement. For the eight coordinates the ratio was .0000668, versus .00167
  for ridge and .0846 without the stability limit. All slope changes relative to standard
  rate and momentum had the predicted sign. Mean power in the final 1,024 steps was
  underestimated by 4.64%. Ridge predicted the individual RMS amplitudes more accurately.

## Checks and scope

All 31 registered bounds passed with pointwise 95% intervals from 20,000 whole-start
bootstrap resamples. They share data. Independent differentiation and numerical integration
at 1,070 selected steps agreed within $10^{-14}$ per coordinate. The main numbers use the
locked forecast. In that implementation, clearing the noise derivatives also cleared a view
used to project the curvature correction. The base drift was already projected.
Restoring this final projection left every predicted crossing unchanged. On the same data,
relative squared error for changes in width fell from .000597 to .000543. This second
calculation is a sensitivity check.

Run `python -m experiments.instability` to reproduce the experiment. Add `--quick` to use
the first 24 starts. Run `python -m experiments.stability_check` for the independent check. The intervention uses distributional information about the task.
These results concern a deliberately altered optimizer after the two gates have formed.
They leave open how to find comparable coordinates for all ten positions in the larger network.
