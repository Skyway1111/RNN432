# What the next input teaches about earlier positions

> Revising the two earlier leaders accounts for 40.17 points of the 90-point gain from chance to perfect sorting at length ten.
> All five 432-weight runs initially recover much less of this component than the rest of the task.

[Calculation](../../experiments/teaching.py) · [Scores and controls](../../results/experiments/teaching.txt) · [Four-case reversal test](reversal.md)

## Split the target before looking at a network

Let Pₖ be the probabilities of each answer given the first k iid inputs. Transform values
to uniform quantiles. The largest and second-largest so far, at a and b, have quantiles
m and s. With u = n − k draws left their probabilities are u(1−m)mᵘ⁻¹ and sᵘ.
All other observed positions have probability zero. The unseen positions divide the rest equally.

After a new quantile x arrives, project Pₖ₊₁ − Pₖ onto the contrast between a and b.
This gives vₖ₊₁ = (eₐ − eᵦ)δ/2, with

$$\delta = A(\mathbf{1}_{x>m}-(1-m))-s^{u-1}(\mathbf{1}_{x<s}-s),\qquad
A=m^{u-2}(um-u+1).$$

For u = 1 take A = 1. A is the change in a's chance when the next input beats it
compared with when it stays ahead. With several draws left and m < 1 − 1/u, a new
record actually **lowers** a's chance of finishing second. At length two no previous
pair exists.

Each update and each projection has conditional mean zero given the past. Different times
are orthogonal in expectation. At one time the projection is orthogonal to the remaining
update by construction. The target one-hot vector is the uniform vector plus all updates.
For any choice c, accuracy above chance therefore splits exactly into E[Σ vₜ(c)] and a remainder.
The same split applies to the target part of a cross-entropy gradient by replacing the choice
vector with a logit derivative. The network's own softmax term still contributes to training.

For a perfect classifier the contribution at each step is E‖vₜ‖². Conditional on m,s it is

$$\tfrac12\big[A^2m(1-m)+s^{2u-1}(1-s)+2A s^u(1-m)\big].$$

Integrate with m and s/m independent, densities kmᵏ⁻¹ and (k−1)rᵏ⁻² respectively.
Divide each measured component by its perfect value to compare learning across steps.
These ratios can exceed one or be negative. They describe choices, without assuming
the network represents the posterior.

## What changes in training

Each estimate uses 65,536 Gaussian sequences. Times count sequences, with 1,024 per update.

| Quantity | Measured value |
|---|---|
| Perfect contribution of the pair, lengths 2 / 3 / 10 | 0 / .2500 / .4017 |
| Of the .4017, contribution of inputs 9 and 10 | .1003 and .1864 |
| Length 10 at 2²², pair recovery / other recovery across five seeds | .113–.234 / .559–.682 |
| Length 10 at 2³⁰, same comparison | .775–.918 / .936–.964 |
| Length 3 at 2³⁰, seed 1 vs seed 2 | .680 / .937 vs .912 / .475 |

The opposite imbalances in the two small runs rule out a universal ordering of these skills.
At length ten seed 2 gains 6.55 accuracy points from 2²⁶ to 2²⁷. Its last pair term gains
6.83 points while other changes partly cancel. Independent inputs give 6.27 and 6.97 points.
On that repeat, cases where the last input is largest contribute 3.93 accuracy points,
where it ranks second −0.03, and all lower ranks 2.37. The last pair term spans both
high and low inputs.

## Could this just be a preference for particular ranks?

At 2²² compare mean normalized pair recovery at inputs 3–6 with inputs 9–10. The early
advantage is .353–.667. Interpolating between Bayes classifiers that see only a recent
window to match accuracy gives the opposite sign. Matching chosen-rank frequencies alone
leaves .270–.571 unexplained. An oracle that fixes the prefix ranking after input seven
also has a large early advantage, so this pattern cannot establish when a register forms.

On fresh sequences keep the chosen value and its position, permuting all other inputs.
The observed advantage exceeds that control by .321–.574. Also fix the two largest
positions and the difference shrinks to .003–.034 (SE .005–.006), or −.0065 to .016
when fixing the top three. This conditions on the network's choice. A predictive rule
would have to supply that choice itself. To test whether training needs the signal,
alter the targets while preserving their prefix averages and compare to a matched edit
at a different position.

## How much of the gain actually switches a choice?

Let $q$ be +1 for choosing $a$, −1 for $b$ and zero for anyone else.
Replace just the next input by an independent draw, keeping the prefix and
all later inputs fixed. Denote the new contrast and choice by $\delta',q'$.
Since the conditional mean of $\delta$ vanishes, the cross terms vanish too.

$$E[\delta q]/2 = E[(\delta-\delta')(q-q')]/4.$$

Count the signed contribution when $qq'=-1$ separately. This requires an
actual switch between the two leaders. The rest involves one outside choice.

| From 16,384 to 1,048,576 updates | 192 starts | 128 other starts |
|---|---:|---:|
| Accuracy gain, percentage points | 17.36 | 17.49 |
| Pair contribution as a share of gain | 71.4% | 72.7% |
| After randomizing the chosen position given its rank | 54.8% | 54.8% |
| Switching between the leaders | 66.7% | 67.9% |
| Previously giving the same leader twice ↔ switching | 38.3% | 38.8% |

These are net changes in weighted contributions. An input can contribute
at several arrivals. The direction can be negative. Redrawing the entire
suffix instead gives 61.6% and 62.9% for switching. In a separate test
counting each net fix once, change only the latest of the top three inputs.
For 29.8% and 29.6% of the gain, the failing checkpoint picked the same
leader twice and its successful counterpart got both right. The chosen
counterfactual matters. These tests establish behavior, leaving the
[training cause](training.md#does-earlier-credit-help-the-final-decision) open.

A forecast from warmup tried to predict growth of the last pair contribution
over six doublings of training. On 96 archived learners excluded from fitting,
its mean squared error was 4.87 squared percentage points. A simple performance
regression scored 4.87 and a direct fit on the same six features scored 4.64.
Always predicting the first doubling identified more peak gains, 70 versus 66.
See [revision-audit and revision-clock](../evidence.md#record-detection-and-comparison).

## What will the next update change?

Hold a prefix fixed and let the last value $x$ vary. Within one ReLU pattern
each logit is a line. If winner $i$ gives way to $j$ at $c$, differentiate
$z_i(c)=z_j(c)$ while that crossing remains regular. With slopes $s_i,s_j$,
the Gaussian probability transferred from $j$ to $i$ is, to first order,

$$\phi(c)\,\frac{dz_i(c)-dz_j(c)}{s_j-s_i}.$$

Here $dz$ includes the change to the prefix state. Multiply the transfer by
the difference in payoffs to get a local change in accuracy or the pair term.
For a whole optimizer step, new crossings matter. On 128 archived starts at
16,384 updates, **10.37% of switches went to a position that previously won
nowhere on the entire real line** for that prefix.

Given the step, propagate the linear change of the prefix state, update the
final ReLUs and intersect all ten output lines again. Score a predicted switch
only if it gives the right new answer at the same input. Its probability-weighted
F1 was .965, versus .641 moving old boundaries, .862 keeping the top two
and .982 recomputing the prefix halfway through the step.

Before seeing the batch, averaging 32 independent AdamW steps gave .808 F1,
tied with stepping once on their average gradient. It got the sign of the
last pair change right on 113/128 starts. Yet the mean forecast was +.030
percentage points and the observed change was −.003. Gains and losses can
almost cancel even as one update switches 12.25% of decisions. See
[revision-flux](../evidence.md#record-detection-and-comparison).

## What carries the reversal?

At step 32,768, rotating one recurrent update improved revision by 0.22
points while costing 0.19 points of accuracy at matched batch loss.
Two ordinary steps later the revision gain was −0.10. Equalizing Adam’s
first moment after the first step prevented the reversal. Equalizing its
squared-gradient estimate did little. On 160 new starts the predicted
fraction of recurrent momentum difference needed to reverse the mean gain
was 0.518, observed 0.496. Interpolating between predicted endpoints tied
the full forecast on individual starts. See [both studies](../evidence.md#record-detection-and-comparison).
