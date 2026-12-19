# Predicting which 432 connections move and which decisions change

> From initialization, a forecast matched 63.0% of choices and 70.4% of the signs of weight changes caused by smoothing at update 4,096.
> Balancing just the runner-up's position came close. Repeating training with new batches matched 73.3% of choices.

[Forecast and training](../../experiments/balanced_field.py) · [Gradient](../../az/field.py) · [Results](../../results/experiments/balanced_field.txt)

## A forecast that can predict mistakes

The [earlier forecast](formation.md) got many individual weight directions
right while missing most of the model's choices. A batch of ten-input
examples has random counts of each correct output. A small integration grid
can amplify this imbalance. To suppress it, allocate two examples to each
of the 90 ordered positions of the largest and second-largest inputs.

For independent uniforms u and v the largest Gaussian quantile is
M = u^(1/10), the next is S = M v^(1/9), and the other eight are independent
uniforms below S. Apply the inverse Gaussian CDF. This samples the conditional
distribution exactly in the continuous law. Use one scrambled Sobol sequence
per ordered pair to fill successive batches.

Starting from each model's initial weights, compute a batch mean descent g
every two updates. Hold it fixed for the two Adam moment recurrences, use g²
for the squared gradient and take one step with the sum of the scheduled
rates and the resulting moments. This approximates the trajectory, including
its sampling noise. Each forecast uses 368,640 examples, 8.79% of the
4,194,304 seen by the actual network. All forecasts were frozen before
training any of the 64 new starts.

## Ordinary training

At update 4,096 the models are one quarter through warmup. Their mean
accuracy is 47.81%, so a perfect runner-up rule would agree on 47.81%.
The first two columns count matching signs across the 432 weights from
initialization and from update 2,048 respectively. The last column counts
matching choices among each trained model's errors, then averages over starts.

| Forecast | From start | From 2,048 | Same choice | Same mistake |
|---|---:|---:|---:|---:|
| P, balanced pair | 82.17% | 69.01% | 62.95% | 55.48% |
| W, balanced runner-up | 81.67% | 68.55% | 62.45% | 55.81% |
| S, unstratified Sobol | 79.62% | 65.05% | 61.07% | 53.58% |
| B, balanced pair with iid draws | 80.84% | 66.77% | 59.97% | 53.31% |
| I, iid | 78.27% | 63.27% | 56.48% | 49.02% |
| P1, balanced pair every update | 79.56% | 64.47% | 60.87% | 54.94% |
| A, iid every update | 77.43% | 61.33% | 55.15% | 49.46% |
| F, earlier forecast | 74.82% | 58.43% | 48.46% | 44.38% |
| R, actual repeat | 91.14% | 82.49% | 73.31% | 67.10% |

The four primary predictions passed. P agreed on 62.95% of choices
(paired 95% interval 60.92–64.94, target 55%). Its advantage over I was
6.47 points (4.42–8.46, target 3), and over F was 14.50 (12.34–16.63,
target 5). Recent signs reached 69.01% (66.84–71.18, target 63%).
For changes since initialization P got 84.47% of input signs, 81.66% of
recurrent signs and 82.75% of readout signs right.

P beat B by 2.98 choice points (.94–5.04). The .50-point advantage over W
(−1.44 to 2.51) is unresolved. W is also slightly better on mistakes. P1
and A use 90 examples per update and the same total rows as P through I.
F uses 262,144 rows, eight-step blocks and an extra backward calculation
for its noise estimate. P versus F changes several things at once.

## Change the teaching signal

Run the same forecasts and matched training batches with either hard labels N
or [fixed smoothing K](utility.md), which gives the correct class .30863 and
divides the rest equally. Compare the predicted and measured K−N differences
for each weight, including all runs. Half credit goes to a zero on either side.

| At 4,096 | Predicted K−N | Measured K−N |
|---|---:|---:|
| Accuracy | +14.33 points | +15.24 points |
| Mean (Y−Q)·logits | −.293 | −.346 |
| Mean signed promotion | −.00165 | +.00200 |
| Strict four-way wins | +.87 points | +1.49 points |

P got 91.59% of K−N signs at 512 and 70.44% at 4,096 (68.74–72.19,
target 64%). W got 71.13% at 4,096. P beat the mean difference from the
other 63 starts by 18.36 points, the predicted K movement alone by 11.28,
the negative of predicted N movement by 9.45 and the iid forecast by 3.53.
Cosine fell from .937 at 512 to .559 at 4,096.

P forecast a positive accuracy change on every start, missing the single
negative case. Its mean absolute error was 4.54 points, .83 better than the other starts
(−.25 to 1.93). The advantage is uncertain. Q is the [calibrated scalar
target](utility.md). For [last-input quartets](reversal.md), signed promotion
is half the sum of the four correct-versus-rival margins, weighted by the
smaller branch probability. Its mean change is unresolved. The strict
four-way rate improved, and its size was underpredicted.

Run `"$SCIENCE" -m experiments.balanced_field` in the [protocol environment](../../swarm/README.md).
Seeds 858000–858063, two shared panels of 8,192 Gaussian inputs and 4,096 quartets.
Intervals resample paired starts 20,000 times, conditional on these panels
and one fixed integration design per method. Both panels agree on the main comparisons.
