# Which differences between learners grow?

> At equal smooth response, larger predicted gradient jumps raised early separation from ordinary training by 25%.

[Experiment](../../experiments/gate_spread.py) · [Forecast](../../az/dispersion.py) · [Results](../../results/experiments/gate_spread.txt)

Run `python -m experiments.gate_spread` in the [science environment](../../swarm/README.md).

A perturbation can cross many ReLU thresholds and still have almost no
effect on learning. What matters is how far the gradient jumps at each
threshold, which weights it moves and how those weights affect later gates.

## Separate size from direction

Train 128 fresh 432-weight models to 2,048, 4,096 and 8,192 updates.
At each fork run one normal update A. Create six copies with the same
second moment and the same absolute displacement along each of the 80
leading directions of [linear response](momentum.md). Change signs in
the displacement and momentum together. The predicted squared separation
from A is then identical across the copies at **every** future step of
the smooth model. The ordinary weight and momentum norms match approximately.

Choose the signs before training continues. Pair j maximizes or minimizes
the [expected squared gradient jump](jumps.md) J while penalizing changes
in the expected crossing count C. Pair c interchanges these roles. Pair r
selects on J/C. Use new quadrature samples to forecast both quantities.
Check finite edits by integrating each changed gate's Gaussian interval,
sampling from those intervals and dividing by the number of gates that
changed on the sampled row. Also test on independent Gaussian examples.

| High divided by low | Pair j | Pair c | Pair r |
|---|---:|---:|---:|
| First C at 2,048 | 1.04 | 3.94 | .65 |
| First J at 2,048 | 6.30 | 1.05 | 6.87 |
| Separation from A at steps 2–4 | 1.254 | 1.050 | 1.269 |
| Same, copying all derivatives from A | 1.003 | 1.007 | 1.002 |
| Separation from the derivative copy at 2–4 | 3.07 | 1.09 | 3.34 |
| Allow different derivatives only at step 2, measure against copy at 2–16 | 6.18 | 1.04 | 5.89 |
| Allow all differences, measure against copy at 17–64 | 1.04 | 1.12 | 1.02 |

The last five rows are geometric means of three age-specific ratios.
All copies compute their own activations and losses. Four future streams
per fork share batches within each comparison. The j contrast at steps
2–4 is 1.254 [1.207, 1.305] with ordinary derivatives and 1.003
[.9997, 1.0058] when copied. The first J forecast's absolute error was
10.9% of the mean, 9.85% of the error using counts calibrated by age.

## Forecasting the spread

Let $P$ be Adam's diagonal multiplier at A, $s=\sqrt P$, and
$U\Lambda U^\top=sHs$ for the output Gauss–Newton matrix $H$ at A.
Use $z=U^\top s^{-1}\delta w$ and $u=U^\top s\,\delta m$. The squared
distance here is $\delta w^\top H\delta w$. With learning rate $\eta$
and optimizer age $t$ after the step, propagate

$$u'=.9u+.1(\Lambda z+\xi),\qquad
  z'=(1-.001\eta)z-\eta u'/(1-.9^t).$$

For a boundary with preactivation gradient $b$, downstream derivative
$\ell$ and root density $f=\phi(r)/|a_i|$, put $q=U^\top sb/\|sb\|$.
A crossing has probability about $f\|sb\|\,|q^\top z|$ and changes
the scaled gradient by $\pm\ell\|sb\|q$. Approximate the covariance
of the centered batch fluctuation $\xi$ by

$$\frac{1}{B}\sum_{\text{gates}}\mathbb E_{x_{-t}}
   [f\ell^2\|sb\|^3\,\mathbb E_z|q^\top z|\,qq^\top].$$

Use the current mean and covariance of $z$ to approximate each projection
by a Gaussian. Feed this covariance back into the next step. Keep all
432 mean directions and 80 for covariance. This omits joint crossings,
movement of boundaries and curvature, and changes in Adam's multiplier.

For a natural perturbation N replace 1/16 of the first gradient by the
gradient on an independent batch. Over steps 17–64 measured separation
was 120 [100, 144] times the smooth prediction. The covariance forecast
gave .717 [.650, .792] of measured separation, with age ratios .923,
.918 and .633. Its mean absolute error was .444 of the error when
evaluating crossings on the mean path alone and .901 of the error when
dropping off-diagonal covariance.

| After the first step at 4,096 | Forecast relative to N | Observed |
|---|---:|---:|
| Double batch size | .277 | .295 |
| Halve learning rate | .216 | .198 |
| Average only the derivative correction over four batches | .087 | .116 |
| Cancel or double each example's correction with equal probability | 3.814 | 3.903 |

The last two preserve the conditional mean gradient. They also change
which examples contribute to its covariance with the smooth part.

## Failures and limits

**Three of 51 primary bounds missed.** All three concern first C at
8,192. Six sign reversals of input weights in the designed edits each
flip a first-position gate on every example. The j, c and r ratios were
.62, 1.76 and 1.59. Subtracting just these flips after inspection gives
1.04, 4.15 and .46. Intervals use 20,000 paired resamples of whole starts,
pointwise and conditional on the evaluation panels.

A separate intervention on N tested this explanation after seeing the
misses. First-position gates accounted for 51.9% of changed gates, never
the first change in a trajectory. Copying just those derivatives retained
97.8% of late separation. Copying every other position retained 1.87%.
The first position still matters to the particular path. Comparing N to
its first-position copy gave squared distance 8.93% of N versus A.

At dose 1/4,096 the estimated chance of at least one switch by step 64
was .585 versus .630 observed. Across three small doses and five horizons,
the Brier score improved .0040 over using observed rates by age, dose
and horizon. For N, integrating the predicted motion of the top logit gap
gave .879 of the observed frequency of changed answers at step 64.
A simpler rule multiplied the square root of forecast separation by an
age-specific constant. In an exploratory comparison fitting both scales
without each test start, the detailed rule's error was .981 [.930, 1.036]
of that rule's. This tests how often answers change over 64 updates.
Which computation survives to the end of training remains open.
