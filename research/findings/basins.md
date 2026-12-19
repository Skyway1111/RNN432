# Predicting which comparison the smallest network learns

> From initialization alone, 24 gradient calculations predicted the strict winner set after 16,384 updates in 957 of 1,024 new runs.
> The gradient through the first hidden state matters to this prediction. Whether it causes the forecast switches needs an intervention.

[Analytic field and training loop](../../az/tiny.py) · [CPU kernel](../../az/tiny.cpp) · [Exact scoring](../../experiments/tiny_sectors.py) · [ARC recipe](sizes.md)

## Why an input sign can decide which answer survives

For two inputs x,y the correct position is the minimum. Let a be the input weights, R the
recurrence and d the second readout row minus the first. The logit difference is
z = dᵀ[R[ax]₊ + ay]₊. A one-sided network has exactly one class that ever wins *strictly*.
Either class can win in a two-sided network. [Ties](sizes.md) make accuracy alone ambiguous.

When both entries of a have sign q, the last preactivation is
R|a| [qx]₊ + |a| qy. If R|a| ≤ 0, every loss gradient vanishes on qy < 0 and every
recurrent gradient vanishes on qx < 0. If qd < 0 componentwise too, only class 0 can
win strictly for q = +1, only class 1 for q = −1. A tie occurs exactly when
qy ≤ r [qx]₊, with r = minᵢ −(R|a|)ᵢ/|aᵢ|. Its Gaussian mass is

$$\tfrac12 + \frac{\arctan r}{2\pi}.$$

All 316 one-sided endpoints across the three arms below satisfied these conditions.
Gradient silence on part of input space still allows updates elsewhere.

## First prediction and controlled edits

[Rotation experiment](../../experiments/tiny_rescue.py) · [Counts and intervals](../../results/experiments/tiny_rescue.txt)

Write t = sign(y−x). Cross-entropy is log 2 + tz/2 + log cosh(z/2).
At small logits, ignoring recurrence, the expected linear term is aᵀd/(4√π).
An Adam step with steady gradients moves a by −sign(d) and d by −2 sign(a)
in learning-rate units. If the signs agree, whichever of |a| and |d|/2 is smaller
reaches zero first. This gives the predictor qᵢ = sign(aᵢ − dᵢ/2). Equal signs predict
one-sided support with that polarity, opposite signs predict both classes.

On 512 new initializations this got 399 outcomes right versus 366 always guessing both.
It identified the surviving side in 137 of 146 one-sided runs but made 104 false alarms.
The predicted gradient silence appeared by update 2,048 for 148 of 241 flagged starts
(61.4%, below the 65% prediction). Only 142 were in that region at update 2,048.

For each flagged start rotate one (aᵢ, dᵢ/√2) pair by ±90° at fixed readout mean.
Choose the unit maximizing the smaller absolute post-edit score. One direction flips qᵢ and
the other preserves it. Both preserve total parameter norm and move the same distance.
They can change the initial logits. Each triple sees identical batches.

| Start | Both classes win strictly | Mean tie mass | Accuracy |
|---|---|---|---|
| Original | 104/241 | 35.70% | 81.99% |
| Flip one sign | 238/241 | 0.78% | 99.57% |
| Preserve signs | 74/241 | 43.52% | 79.05% |

The paired lift over the sham is 68.05 percentage points (95% interval 62.24–73.86).

## Adding the two uses of the input weights

[Forecast experiment](../../experiments/tiny_forecast.py) · [Held-out results](../../results/experiments/tiny_forecast.txt)

Keep the recurrence. On the half-plane sign(x) = s set c = R[sa]₊. Each final unit sees
aᵢy + cᵢ|x|. For each unit suppress its index and set r = √(a²+c²), h = 1[c+sa > 0].
The expected linear term is Σₛ Σᵢ dᵢ I(aᵢ,cᵢ,s)/(4√(2π)), where

$$I=\int_{-\infty}^\infty \frac{\operatorname{sign}(v-s)[av+c]_+}{(1+v^2)^{3/2}}\,dv
=\operatorname{sign}(a)\{c+(1-2h)r\}+\sqrt2\,h(a-sc).$$

Here v = y/|x|. Integrating the Gaussian radius leaves the displayed density factor.
Split at v = s and the gate root and use the primitive (cv−a)/√(1+v²).
Differentiate I, including the route from a through c. This is an exact expectation for
the linear term. The approximation discards the confidence term log cosh(z/2), batch noise
and changes within each block of 64 updates.

Hold this gradient fixed per block, advance Adam's two moments with decay factors .9⁶⁴
and .999⁶⁴, then use the bias-corrected direction once with the block's summed rate.
After 24 blocks use the two signs of a to predict which classes can win at warmup's end.
Block size and horizon were selected on the 512 runs above. The next 1,024 starts were
scored once with the prediction fixed. The forecast samples no training inputs.

| Predictor | Correct support including side |
|---|---|
| Always both / initial input signs / initial sign rule | 69.53% / 64.65% / 78.13% |
| Analytic field | **93.46%** (95% interval 91.89–94.92%) |
| Omit the gradient through the first state in the forecast | 84.86% |
| Suppress recurrent gradient updates in the forecast, retain decay | 85.64% |
| Sign rule with access to 512 / 1,024 real updates | 84.86% / 97.75% |

At update 512, eight blocks predict 97.05% of recurrent weight signs versus 84.64%
keeping initial signs, and 93.65% of change directions versus 79.61% following the
initial gradient. Intervals resample independent starts with all four edges together.

The forecast gets 309/312 one-sided outcomes right, including the side. In 64 of its
67 misses the network learns both sides despite a one-sided prediction. The controls
remove paths from the forecast only. They cannot by themselves establish what would
happen if training lost those paths.

[Rescaling a hidden unit](scaling.md) tests the forecast under edits that preserve all initial logits.

## Scope

CPU float64 replay with Gaussian batches of 1,024, the full [ARC learning rate schedule](sizes.md)
through update 16,384 and first-index ties. The endpoint is the end of warmup. Training runs
another 1,032,192 updates in the published recipe. Support can change later or under different
batches and precision. Run both experiments as Python modules with the [science interpreter](../../swarm/README.md),
two CPU threads and g++ for the vectorized loop. Each compares initializations to all five
archive seeds and the first 128 updates of seed 0 to PyTorch.
