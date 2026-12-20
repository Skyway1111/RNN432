# Why the scale changes the story of the final comparison

> When the last input is largest, some models push its score far below all competitors. This can dominate score variance.

[Experiment](../../experiments/veto.py) · [Measurements](../../results/experiments/veto.npz) · [Intervals](../../results/experiments/veto.txt) · [Registrations](../registrations.md)

## How much did the interaction improve?

The [four-case comparison](training.md#why-can-the-right-comparison-still-lose)
succeeds when an interaction $D$ beats a threshold $T$. Dividing both by
the same positive scale leaves that decision unchanged. The scale matters
when substituting one term from a different checkpoint.

Suppose we measure logits in units of the gap between first and second
place. This gap divided by $\sqrt{2}$ is the Euclidean distance to the
closest change of winner in score space. Use its RMS over independent
Gaussian inputs at each checkpoint. This assigns **68.3% [66.3, 70.4]**
of postwarmup improvement to $D$ on 176 starts. The pooled RMS of all
centered scores in the four cases assigns **34.9% [27.9, 42.0]** on the
same panel. Moving the second endpoint of the gap down the ranking leaves
the share at 62–69% through ninth place. Including tenth gives 44.9%.

Now compute every scale on an independent input panel. Keep all competitors
in the decision itself. The two groups are 176 ordinary starts from
pulse-growth and 128 from paired-ranks. Each cell gives the share of
postwarmup gain from substituting $D$, averaging the two orders of substitution.

| Scores used for calibration | First group | Second group |
|---|---:|---:|
| All ten | 44.7% | 45.8% |
| Omit the lowest | 62.9% | 65.7% |
| Omit the position holding the largest input | 60.6% | 63.8% |
| Omit the last position | 62.2% | 64.8% |
| First to second gap | 68.1% | 68.6% |

We expected the largest input to matter more than the last position.
That failed for pooled variance and was unresolved for the share.

## Why the last position?

Let $X$ be the last input, $M$ the earlier maximum and $L$ the mean of
the first nine logits minus the last logit. With population variances,

$$\operatorname{Var}_{10}(z)=0.9\operatorname{Var}_9(z_{0:9})+0.09L^2.$$

On 8,192 independent inputs per learner, $X>M$ and the last score was
lowest on 3.53% and 3.58% of cases. Yet $0.09L^2$ on these cases alone
accounted for **67.6% and 75.1%** of total variance pooled across learners.
The median individual shares were just **0.37% and 0.27%**. The ten
learners with most variance supplied 39% and 50% of the respective totals.

With input weights $a$ and output matrix $O$, define

$$c_i=\frac19\sum_{j<9}O_{ji}-O_{9i},\qquad
s=\max_i [a_i]_+[c_i]_+.$$

A unit with positive gain contributes $a_i c_i[X-T_i]_+$ to $L$, where
$T_i$ is its threshold given the prefix. If the strongest such gate has
$T_i\approx M$, try $s[X-M]_+$. On records its pooled squared error is
1.14% and 0.87% of predicting zero. Median learner ratios are 1.20 and
1.19. The signed sum $\sum_i [a_i]_+c_i$ does even better in aggregate,
at 0.73% and 0.55%. A good pooled fit gives weak evidence for a unique unit.

An exploratory cut at $s\ge100$ isolates 65/176 and 48/128 learners,
including all 83 for which this term accounts for most of the variance.
In the high group, omitting the last score raises the interaction's share
from 22% to 64% and 22% to 67%. In the low group it changes by less than
one point. This cut uses the trained output scale. It is invariant to
positive hidden-unit rescaling but sensitive to global readout temperature.

## Is the penalty needed?

Change just $O_{9i}$ toward the mean of the other nine entries in the
selected column. A fraction $f$ of the edit adds $f c_i h_i$ to the
last logit. A full edit costs 7.8 and 11.5 points of ordinary accuracy.
Slope barely correlates with this cost across learners ($\rho=-.009,.019$).
Halfway retains 84.2% and 82.5% of correct record responses. Neither
simultaneous lower bound clears the predicted 80%. In the high group
alone it retains 97.4% and 97.7%.

Compare with $E$, the gate whose threshold best tracks $\max(0,M)$ by
RMS error on 2,048 separate prefixes. Call it positive if $a_E>0$.
Use the 64 remaining ordinary starts and three training variants of all
192 starts from paired-ranks. These are development models. Score 4,096
new inputs per start, sharing inputs and resampling starts across variants.

| Outcome | 64 ordinary | 576 variants |
|---|---:|---:|
| High slope selects $E$ | 25/25 | 225/226 |
| High slope and positive $E$ agree as binary labels | 70% | 72% |
| High group retains correct records after half edit | 97.3% | 97.5% |
| High minus low retention, points | 21.9 [7.6, 36.1] | 25.3 [19.9, 30.7] |
| Mean individual variance share difference, points | 58.9 [38.5, 79.2] | 66.1 [59.5, 72.6] |

The predicted 80% agreement fails. In 19 ordinary cases $E$ is positive
but the slope is small. Predicting individual shares by a linear fit to
$\log(1+s)$ gives 24% and 23% of the held-fold squared error using polarity
alone. The log of one plus the positive part of the signed sum ties or
slightly improves the point estimates. Training and test starts alternate.

**Where the edit changes meaning.** With low slope and a negative $E$,
the selected positive-input gate activates on 41% and 37% of inputs.
The full edit loses 11.6 and 10.5 accuracy points on nonrecords alone.
In the other groups those losses are under 0.01 point. The same edit can
target a dedicated record response or interfere with a broader calculation.

## Why does the penalty keep growing?

On a new record, position 9 is wrong. Its softmax probability $p_9$ times
the activation $h_i$ is the loss gradient on $O_{9i}$. If its score trails
by $b$, this is at most $h_i e^{-b}$. Close calls can still train the same
weight that multiplies a much larger activation on a clear record.

In the [veto-origin intervention](../evidence.md#record-detection-and-comparison),
62 of 192 learners had $s\ge100$ at update 131,072. Records within 0.10 of
$M$ supplied 98.77% of the record gradient on this weight on average.
Wider gaps supplied 99.58% of the squared penalty $L^2$ on records.
Follow the signed slope of the selected unit for 8,192 updates. It grew
by 12.43 on average. Cutting all record feedback there instead reduced it
by 175.58 and cost 1.57 accuracy points.

Late in training, 51 of the first 128 starts passed the same threshold.
Over the final 8,192 updates, the slope grew by 1.92. Cutting near-record
feedback reduced it by 7.88. Cutting only wider gaps left growth of 1.90.
The full cut changed ordinary accuracy by just +0.0084 points.
Forecasts of which individual learners would stop growing remained weak.

Run `python -m experiments.veto --verify-all` to reproduce the four scale panels.
Each registered family uses 20,000 start resamples and simultaneous
95% bands. The 25/25 subgroup has zero bootstrap variation, so it gives
no such interval. The substitution shares describe how two scores compare.
They cannot establish how training allocates credit.
