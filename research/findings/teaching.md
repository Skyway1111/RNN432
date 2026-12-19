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
