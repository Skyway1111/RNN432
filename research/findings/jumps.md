# How one batch changes the next gradient

> In the 432-weight model, copying ten predicted ReLU derivatives cut the effect of a small batch change by 94% over updates 17–64.

[Experiment](../../experiments/gate_jumps.py) · [Results](../../results/experiments/gate_jumps.txt) · [Boundary integral](../../az/jumps.py)

Fork ordinary training at update 4,096. In one copy replace a fraction
$α$ of the first gradient by the gradient from an independent batch.
Give both copies the same next 63 batches. Keep all forward passes,
both Adam moments, the learning rate schedule and the weight decay live.

## Which connections get a different gradient?

A tiny change in the weights can move an example across a ReLU threshold.
The output varies continuously there. The gradient through the unit
changes by a finite amount. For neuron $i$ at time $t$, write

$$u=R_i h_{t-1}+a_i x_t,\quad b=\nabla_w u,\quad
\ell=\partial \mathrm{CE}/\partial h_{t,i}.$$

At a single crossing the gradient changes by $\pm\ell b$. The vector $b$
includes every earlier use of each shared weight. Set $x_t$ to
$r=-R_i h_{t-1}/a_i$ and compute $b$ and $\ell$ there. For displacement
$δ$, the interval of inputs swept out by this boundary has width
$|b^\top δ|/|a_i|$ to first order. Its probability is proportional to
the size of the displacement. The leading mean squared jump is

$$J(δ)=\sum_{t,i}\mathbb E_{x_{-t}}
  \left[\frac{\phi(r)}{|a_i|}|b^\top δ|\,\ell^2 b^\top P b\right],$$

where $\phi$ is the standard normal density and $P$ is Adam's diagonal
multiplier at the fork. This uses isolated crossings and nonzero input
weights. Holding the derivative masks fixed gives a smooth contribution
whose **square** scales quadratically. Cross terms can have either sign.

Evaluate at the first unperturbed update. For this local test scale the
actual full weight displacement by $α$. Measure the jump by switching
only the derivative masks at the perturbed weights. The smooth part is
the remaining gradient difference. Entries are ratios of means over
96 new starts per size.

| Weights | Measured jump / forecast at full dose | Jump at 1/16 vs full | Smooth at 1/16 vs full |
|---:|---:|---:|---:|
| 10 | 1.034 | .0606 | .00397 |
| 32 | 1.029 | .0565 | .00399 |
| 432 | 1.005 | .0632 | .00398 |
| Scaling prediction | 1 | .0625 | .00391 |

At 432 weights the mean absolute error was 5.05% of the mean jump.
Using only crossing counts, even after fitting the total to the answers,
gave 7.35 times the error. At ten weights, 28 runs with like signs on
the two input weights had slightly fewer crossings than the other 68
but far larger mean jumps, 3.29 versus .000133. Crossing frequency
alone misses how much error the unit sends back.

**One prediction failed.** The 432-weight network had .09329 crossings
per row against .08261 predicted. In one run a nearly zero input weight
changed sign, switching the first gate on every row. That finite event
is invisible to the local derivative. Counting first-token sign changes
after inspection gave .09303. Integrating the exact conditional
probabilities at both endpoints gave .09323. The failed test stands.

## Do these crossings cause later divergence?

Use [linear response](momentum.md) from the two known first updates.
Propagate the full difference in weights and first moment with common
$P$ and output feedback $H$, then scale the path by $α$. Sum the predicted
jump contributions by neuron and time across updates 1, 4, 8, 16, 32
and 64. Select the ten highest out of 160 before seeing any later batches.

In the training test $α=1/16$ scales the first **gradient** difference.
After that, copy selected backward masks from the unperturbed run at
each step. Measure squared separation $δ^\top Hδ$ averaged over steps
17–64, relative to ordinary training. Check choices on two independent
panels of 8,192 rows each at steps 16 and 64.

| Treatment at 432 weights | Relative separation | Choices differing from unperturbed |
|---|---:|---:|
| Ordinary | 1 | .538% |
| Copy ten random sites matched by time | .770 | .459% |
| Copy ten by crossing count | .202 | .253% |
| Copy all sixteen at the last time | .262 | .303% |
| Copy ten by predicted jump | .058 | .168% |
| Copy all 160 | .017 | .105% |
| Average the jump correction across four batches | .117 | .202% |
| Add an independently signed copy of each row's jump | 3.939 | .935% |

The last two treatments preserve the conditional expected gradient.
Averaging changes its covariance with the smooth part and costs extra
examples. The ten predicted sites gave .058 [.043, .081] of ordinary
separation. Copying all sites reduced separation by a factor of 60.3
[45.4, 77.6] and by 54.5 with a fresh continuation. At full dose the
factor was only 1.83. The 32-weight ratio at 1/16 was 156 pooled and
10.7 at the median. The ten-weight median was 1 across all starts.

Given the actual unperturbed endpoint, add the predicted displacement
and ask which choices change and to what. Exact-change F1 was .173
under ordinary training and .711 with all masks copied. Task accuracy
stayed near 47.2% throughout the 432-weight comparison. This isolates
a source of short-term variation. Whether it selects the final algorithm
remains open.

The prefixes used ordinary float32 training with batches of 1,024.
Continuations used float64. The local reference used angular quadrature
at two inputs and independent Gaussian rows otherwise. Of 36 registered
checks, 35 passed using pointwise 95% intervals from 20,000 paired
resamples of starts conditional on the panels. No starts were dropped.
