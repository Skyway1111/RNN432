# Same initial function, different learned comparisons

> A forecast picked small rescalings that switched the comparison in 156 of 244 tiny models. Equally sized nearby rescalings switched 25.
> Each pair started with identical logits and gates. The simple sign rule predicted no change on either interval.

[Experiment](../../experiments/tiny_scale.py) · [Results and intervals](../../results/experiments/tiny_scale.txt) · [Gradient](../../az/tiny.py) · [Two-input setup](basins.md)

## A controlled change to training

Let a, R, O be the input, recurrent and output weights. For any positive diagonal D use

$$a'=Da,\qquad R'=DRD^{-1},\qquad O'=OD^{-1}.$$

ReLU commutes with D. Starting at zero, all hidden states become Dh, all activation
signs stay fixed, and the output logits are identical for **every** input. Yet AdamW
is sensitive to this choice of coordinates. If H is a weight's multiplier, its gradient
in the new coordinates is divided by H. Back in the original coordinates the normalized
step has learning rate η/H and denominator offset Hε, with unchanged multiplicative
weight decay. This follows by transforming the first moment by 1/H and the second
by 1/H² along corresponding paths. The edit changes which connections can move fastest
relative to each other.

Scale a single hidden unit by c. With d = O₁ − O₀, the [simple sign rule](basins.md)
for unit j now uses sign(caⱼ − dⱼ/(2c)). Its prediction changes between c = ½ and 2
if ¼ < dⱼ/(2aⱼ) < 4 and the other unit's sign is defined. Of 1,024 new initializations,
574 permit this comparison. Where either unit works, choose the one with the larger
minimum absolute score across the extremes. Each start sees the same batches at all
nine scales c = 2ᵏ for k from −1 to 1 in steps of ¼.

Across these 574 starts the extreme predicted to allow both strict winners does so
96.86% of the time. The other extreme does so 43.21% of the time. The accuracy
difference is 17.56 points (paired 95% interval 15.81 to 19.33). Each extreme changes
several weights together. This isolates parameterization at fixed initial computation,
without separating the individual rate changes.

## Forecasting the location of a switch

The [label-gradient model](basins.md) omits the confidence cost log cosh(z/2) in
binary cross-entropy, where z is the logit difference. On a sector of constant gates,
write x = s r cos(t), y = r sin(t). Then z = rb with b = C cos(t) + A sin(t).
The radius r is Rayleigh, independent of the angle. The missing gradient integrates

$$\frac1{4\pi}\,\mathbb E_r[r\tanh(rb/2)]\,\nabla b\,dt.$$

Use four Gauss–Legendre nodes between successive gate roots on each half-plane.
Approximate the expectation by b/√(1+2b²/π). It has the correct slope at zero and
limits ±√(π/2). The quadratic approximation uses b alone. A simpler alternative
uses A²+C² in place of b² in the denominator, giving one attenuation per sector.

After 24 blocks of 64 predicted updates, use the two input signs to forecast
the strict winner set at update 16,384. A clean switch means one change across
the nine outcomes, between the two extreme sets in the direction predicted by
the simple rule. The last column conditions on the 313 observed clean switches.

| Prediction | Seven interior scales | All nine correct | Exact interval on clean switches |
|---|---:|---:|---:|
| Simple sign rule | 70.66% | 13.41% | 24.60% |
| Copy actual unscaled outcome | 85.49% | 40.94% | 0% |
| Label term alone | 92.46% | 57.14% | 45.37% |
| Add quadratic cost | 93.16% | 67.07% | 54.95% |
| One attenuation per sector | **95.72%** | **74.74%** | 64.54% |
| Radial approximation | 95.22% | 74.56% | **66.77%** |
| Radial, omit gradient through first state | 81.91% | 42.16% | 47.28% |
| Radial, suppress recurrent gradient | 73.05% | 26.48% | 12.78% |

The radial forecast found 209 of the 313 intervals. Its advantage over the label term
is 21.41 points (15.97 to 27.16), over the sector approximation 2.24 (−1.28 to 5.75).
The latter wins on individual interior predictions. At update 1,024 the radial forecast
gets 94.31% of recurrent weight displacement signs right versus 84.56% for the label
term and 92.20% for the sector approximation.

## Choosing an intervention before observing any outcomes

The radial model predicted a clean switch for 320 starts. For 244 the simple rule is
constant over that predicted interval. For each, compare it with the nearest interval
on the same grid where both forecasts predict no change, breaking distance ties toward
smaller scales. Each edit multiplies c by 2¹ᐟ⁴. This matches the relative rescaling and
initial function, but the absolute parameter distances can differ.

The target switched in **156/244** cases, each in the predicted direction. The control
switched in **25/244**. The paired lift is 53.69 points (45.08 to 61.90). Selection here
depends only on forecasts from initialization. It covers 23.83% of all starts.
It does not show that the optimizer commits irrevocably to a side by update 1,536.

The models and criteria were developed on earlier runs. All forecasts and selection rules
were fixed before training these fresh starts. A second data stream changed four of
576 outcomes on the first 64 feasible starts. Intervals resample independent starts.
Reproduce with the [science interpreter](../../swarm/README.md), g++ and
`python -m experiments.tiny_scale`. CPU float64, first-index ties, original warmup schedule.
