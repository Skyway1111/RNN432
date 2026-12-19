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

## Can withholding a comparison improve later accuracy?

[Recount](../../experiments/rebound.py) · [Paired effects](../../results/experiments/rebound.txt) ·
[Original studies](../evidence.md#record-detection-and-comparison)

The output-credit experiment found a delayed benefit from changing the gradient on
one recurrent row. Feedback-rebound repeated it on 160 new starts. Choose the unit
of either input sign whose threshold best tracks the previous nonnegative maximum.
Starting at update 8,192, for 1,024 updates suppress one part of the label gradient
through this row’s **final use**. Leave the forward pass and other gradients intact.

If the last value beats the previous runner-up, either it wins second place or it
promotes the old maximum to second. Replace that choice in this gradient by its
conditional probabilities given the prefix. Then return to ordinary training.
Against untreated learners with the same batches and step counts, accuracy changed by

| Steps after restoration | Difference in percentage points | Pointwise 95% interval |
|---:|---:|---:|
| 0 | −5.42 | [−6.33, −4.53] |
| 2,048 | +1.69 | [+1.13, +2.27] |
| 16,384 | +1.98 | [+1.36, +2.62] |

Restoring untreated Adam squared-gradient history at release cost 0.76 points by
+2,048. Matching its sum by a scalar cost 0.84. Restoring momentum cost 0.04. Matching
only step lengths during exposure changed accuracy by −0.01. Matching step lengths
during recovery on 64 fresh continuations still left a 1.63-point advantage.

A simpler update based on the live threshold and the mean readout contrast gained
1.85 points. It uses no ranks in the extra term. Transferring the full recurrent
matrix helped only negative-input detectors, and splicing it caused immediate
damage. The role of individual connections in the gain remains unresolved.

At onset 16,384 the effect at +2,048 was still negative. The predicted washout
after the earlier intervention failed. The primary tests passed 38/42 pointwise,
33/42 with joint bands. Terminal accuracy remains unknown. Run
`python -m experiments.rebound --verify` in a full clone to regrade the saved weights.
