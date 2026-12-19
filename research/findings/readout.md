# How an output swap teaches two units to agree

> A swap of two output columns creates a gradient that penalizes differences between the units. This explains much of their next 64 updates.

[Analysis and PyTorch replay](../../experiments/feedback.py) · [Exchange](../../az/roles.py) ·
[Results](../../results/experiments/feedback.txt) · [Measurements](../../results/experiments/feedback.npz)

## Why the swap matters

The [assignment experiment](assignment.md) exchanged two columns of the readout,
leaving all current hidden states unchanged. That edit changes both the predicted
answer probabilities and how the error is sent back to the recurrent units.

Take two candidate record detectors $j,k$ with positive input weights $a_j,a_k$.
At each training step give the same recurrent network two readouts. $O_0$ starts
as the original. $O_1$ starts with the two columns exchanged in units of input
gain, with their Adam moments transformed. Each readout learns from the true
labels, given whatever the recurrent network currently does.

Write $p_i$ for the probabilities under $O_i$, $y$ for the one-hot label,
$V=O_1-O_0$ and $\Delta p=p_1-p_0$. With row-vector gradients, replacing
the original readout changes the gradient on the final hidden state by

$$\underbrace{\Delta p\,O_0}_{F}
+\underbrace{(p_0-y)V}_{B}
+\underbrace{\Delta p\,V}_{I}.$$

The interaction $I$ has a useful sign. At the instant of exchange $V=v e^T$,
where $v=a_k O_{0,:,k}-a_j O_{0,:,j}$ and $e$ has entries $1/a_j,-1/a_k$
at the two units and zero elsewhere. Write $D=h_j/a_j-h_k/a_k$ for their
normalized difference. The logit change is $Dv$, so

$$D\,\Delta p\,v=\mathrm{KL}(p_1\Vert p_0)+\mathrm{KL}(p_0\Vert p_1)\ge 0.$$

Descending this gradient directly in hidden space pushes the units together.
The network actually updates shared weights through ReLU gates and Adam.
Once the readouts adapt, their difference need no longer have rank one.
The sign calculation motivates an experiment. It does not guarantee the result.

## Change just the feedback

Use 96 new 432-weight starts, seeds 3460000–3460095, at ages 1,024, 4,096 and
8,192. Choose the two candidates from the weights at that age. For 64 steps add
selected terms to the original gradient, holding batches fixed across treatments.
The target is what happens under all three terms together, an ordinary exchange.
The reference for zero effect is training with the original readout.

Measure $L=\log(.001+E[D^2]/E[r^2])$ at the final position using the original
gains. Here $r$ is the positive record increment, with its second moment pooled
over positions. For each positive unit score the fit of its normalized activity
to $r$ over all positions as $1/(1+\mathrm{MSE}/E[r^2])$, using **current**
gains. Other units score zero. $J$ is the first candidate's score minus the
second's. The winner is the best-fitting positive unit anywhere in the network.

| Added term at ages 4,096 and 8,192 | Squared error on L / zero | Squared error on J / zero |
|---|---:|---:|
| Probability change F | 1.877 | .916 |
| Changed feedback weights B | .735 | .536 |
| Interaction I | .060 | .061 |
| F + I | .039 | .066 |
| F + B, extra gradient norm matched to the swap | .971 | .959 |
| Calibrated linear force proportional to $D e$ | .071 | .183 |

The full exchange changes $L$ by −4.04 on average. F alone changes it by
+.99. Using just I selects the same detector as the full exchange in 91.1%
of cases. It requires no explicit label **in that extra term**. The native
gradient, the two readouts and their history all depend on labels. A simpler
linear force is competitive for $L$. Keeping the initial rank-one rule fixed
instead gives relative error .150 on $L$ at the two later ages and 2.96 at
the earliest age.

**Forecast before the intervention.** Use independent future examples and
propagate both readouts for 64 steps. Across the two later ages and three
treatments (exchange, I and F + I), this identifies 569/576 winning detectors.
Copying the predicted unedited winner gets 474/576. The paired difference is
16.5 percentage points [11.6, 21.7], resampling the 96 starts. These are short
forecasts given the exact current weights and optimizer, with a full simulation
of an independent future. Reusing each gradient for four steps leaves .621 of
the squared change in $J$ unexplained, two steps .049 and one step .003.

## Where the memory resides

At update 8,192 + 64 cross the two bodies and readouts, including their
associated moments. Resume ordinary training. Count disagreements in detector
identity against continuing the complete swap.

| Keep from the swap | At +256 | At +1,024 |
|---|---:|---:|
| Neither | 29/96 | 35/96 |
| Body only | 25/96 | 30/96 |
| Readout only | 15/96 | 12/96 |

On the **continuous** score $J$, keeping just the body gives .177 [.107, .259]
of unedited squared error at +256. We predicted more than .55. Keeping just
the readout gives .070, but the ratio between the two errors has upper bound
.810, missing the required .55. The body retains more information than detector
identity alone suggests. Accuracy at +1,024 falls from .634 to .592 under a full
swap. Reassigning a role need not make the model better.

## Checks

All 288 forecasts were sealed before measuring interventions (#2033).
Both evaluation panels met the same 36 of 38 pointwise thresholds. The independent
panel gave 568/576 correct detector predictions. Extra gradient norm
matching for perpendicular and random-sign controls succeeded at every step.
Same-sign and direct quadratic controls had 91 and 32 unavailable steps out of
18,432 each. All were retained. The unstable unscaled F + B control reached
large second moments. At one audited endpoint their maximum absolute replay
difference was .000003, about $10^{-10}$ relative in norm, with the same winner.

Run `python -m experiments.feedback` to score. Add `--replay 95 8192` to reproduce
the six principal feedback conditions on both future streams, then all four
body/readout continuations to +1,024. Use `--replay 0 1024` for a shorter check.
