# How the circuit forms during training

> Several core quantities decode well at 2²⁴ sequences. Reliable reversals of earlier rankings take much longer.
> The five runs reach 73–77% accuracy at warmup’s end and gain another 14–22 points over the remaining 98% of training.

[Forecasts from initialization](formation.md) · [Changing the labels](utility.md) · [Which comparison emerges at length two](basins.md)

## Evidence
Zoo seeds s0–s4, 12 checkpoints each; batch 1024, so 2^20 sequences = 1024 steps; LR warmup ends at 2^24. "Decode" = R² of reading the quantity linearly from all 16 neurons; "single" = best one-neuron fit ([role_probe](../../experiments/role_probe.py) method). Raw output: [core_emergence](../../results/experiments/core_emergence.txt).

| Phase | Fact | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|
| 1 | Accuracy at 2^22 (chance 0.1) | 0.421 | 0.533 | 0.441 | 0.455 | 0.496 |
| 1→2 | Running max, decode R² at 2^22 → 2^24 | .76→.97 | .80→.98 | .86→.99 | .71→.99 | .83→.98 |
| 2 | New-record, single R² at 2^22 → 2^23 | −.60→.90 | .75→.88 | −.52→.86 | never > .62 | .42→.89 |
| 2 | Accuracy at 2^24 | 0.752 | 0.744 | 0.726 | 0.765 | 0.741 |
| 3 | Accuracy at 2^30 | 0.910 | 0.881 | 0.949 | 0.932 | 0.890 |
| 3 | Largest change in core decode R² from 2^24 to 2^30 | .00 | .02 | .17 (switch) | .01 | .01 |

- **Seed 2 changes what decodes best at 2^25.** "max − last" decode drops 0.97 → 0.80 while "2nd max" rises 0.68 → 0.91. Its accuracy when the last input sets a record only jumps later, from 40% at 2²⁶ to 77% at 2²⁷ ([reversal](reversal.md)).
- **Single neurons sharpen through phase 3 in s0:** "max − last" 0.73 → 0.91 and "max\x[-2] − last" 0.59 → 0.86.

## What phase 3 changes
- **No part can be swapped.** Splicing any 2^30 block (W_hi, W_hh, W_oh), or a single neuron's 17 incoming weights, into the 2^24 model drops accuracy far below both endpoints, and the same holds in reverse. Neuron-scale normalization doesn't change this. Raw output: [phase3_splice](../../results/experiments/phase3_splice.txt).
- **No fair straight path either.** Even between adjacent checkpoints the straight line rises 0.3–1.2 in loss above both ends, so gradient-path attribution is withheld. With neuron scales normalized, phase 3 moves W_hi by 0.15–0.7 of its norm, W_hh by 1.2–10.7, and W_oh by 3.2–8.4. Raw output: [phase3_path](../../results/experiments/phase3_path.txt).
- **It fixes order logic and magnitude handling both.** Exact accuracy over all orderings of the mean magnitude set ([orderings.md](orderings.md)), 2^24 → 2^30, against Gaussian accuracy. Raw output: [permutation_exact](../../results/experiments/permutation_exact.txt).

| | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| Ordering-exact at mean magnitudes | .885→.992 | .921→.959 | .875→.999 | .923→.999 | .872→.979 |
| Gaussian accuracy | .752→.910 | .744→.881 | .726→.949 | .765→.932 | .741→.890 |

Phase 3 changes the recurrence and readout together. The input layer moves less.
Localizing the changes needs checkpoints close enough to join by low-loss paths
([dense retraining](../../parked/research/angles/training-dynamics.md)).

See [the target split](teaching.md) for the part of accuracy that comes from updating the relative chances of the two prefix leaders.

## Why can the right comparison still lose?

[Calculation](../../experiments/quartet.py) · [Per-start measurements](../../results/experiments/quartet.npz) · [Intervals and controls](../../results/experiments/quartet.txt)

Take a prefix of nine inputs. Its leaders have values $M>S$ at positions $a,b$.
Either keep them in place or swap them ($s=+1,-1$). Give both orders the same
high final input $H>M$ and low one $L<S$ ($t=+1,-1$). The answer is $a$ for
$st=+1$ and $b$ otherwise. Write the four differences between their logits as

$$z_a-z_b=m+s\,o+t\,v+st\,D.$$

The interaction $D$ must be positive for all four choices to be correct.
We can calculate it directly from the switches of the final ReLUs. For unit $i$
let $r_i^s$ be its recurrent drive after each prefix order and $g_i$ its input
weight. Let $I_i$ span $r_i^+,r_i^-$ and $J_i$ span $-g_i H,-g_i L$. Then

$$D=\frac14\sum_i (O_{ai}-O_{bi})\,
  \operatorname{sign}\!\left(g_i(r_i^+-r_i^-)\right)|I_i\cap J_i|.$$

To see why, integrate the slope of ReLU between the two recurrent drives.
Changing the last input changes that slope only between the two thresholds.
Disjoint intervals contribute exactly zero. Subtracting the four logits directly
can give spurious tiny signs, especially at 4,096 updates.

| Updates | No overlap in any unit | $D>0$ | Right leader in all four | Right answer in all four |
|---:|---:|---:|---:|---:|
| 4,096 | 31.60% | 48.89% | 1.52% | 0.26% |
| 8,192 | 9.00% | 72.84% | 5.67% | 2.52% |
| 16,384 | 0.93% | 91.78% | 28.06% | 17.66% |
| 65,536 | 0.07% | 97.72% | 59.12% | 46.39% |
| 1,048,576 | 0.04% | 98.79% | 73.93% | 64.67% |

These are [four-case tests](reversal.md) on 176 archived starts, with 8,192
new Gaussian prefixes per start. Draw $H,L$ from their conditional Gaussian
laws and weight each prefix by $\min(\Phi(-M),\Phi(S))$. The first 16 starts
were used for development. A second independent input panel gave 91.76% and
17.69% at warmup. The table measures joint success on this intervention.

[Which direction is missing?](order.md) Even an oracle adjusting every position’s
score by a constant could fix only 35–39% of the warmup failures later won.
A new record often fails to reverse how swapping the leaders moves their scores.

### What improves after warmup?

Hold the other terms, the sum of the two logits and all rivals fixed. In each
case let $J_{st}$ be the positive part of twice the largest outside logit
minus $z_a+z_b$. The right leader beats the other leader and all outsiders
strictly in all four cases precisely when

$$D>T=\max_{s,t}\{J_{st}-st\,m-t\,o-s\,v\}.$$

To separate an increase in $D$ from a decrease in $T$, divide both by the
same positive scale at each age. Swap the normalized terms between checkpoints
on the same inputs. Average the gain from changing $D$ first and changing it last.

| Scale | Share from $D$ after warmup, joint 95% interval | Share from $D$ after 65,536 |
|---|---:|---:|
| Sum of absolute unit bounds, using $|I_i|$ in place of overlap | 29% [25, 33] | −8% |
| RMS of centered logits in each quartet | 41% [34, 48] | −17% |
| Same RMS pooled within a learner | 35% [27, 43] | −30% |
| RMS gap between two highest scores on independent inputs | 68% [66, 70] | 67% |
| Raw logits | 122% | 171% |

Raw scores grow in scale. Multiplying all logits by any positive factor
preserves choices, yet changes the raw substitution. Even invariant scales
disagree on which term deserves most credit. The gap row uses a separate
[replication panel](veto.md). Some models push the last score far below
the other nine on a new record. This increases the spread even when it leaves
the gap unchanged. Which terms move together matters too.
Splitting the threshold into its four terms gives a further check. With local
RMS and all 120 orders of exchanging five terms, 15.1 points come from $D$,
9.8 from position, 10.2 from order, 5.8 from the high input alone and 6.1 from
the other competitors. This decomposition alone cannot tell us which training updates caused the changes.

**A misleading shortcut.** At the end, replacing each overlap by its maximum
$|I_i|$ in $D$ alone yields 65.26% joint success, close to 64.67%. But 28.89%
of individual joint outcomes change. Using a separate calibration panel for the
mean overlap fraction of each unit gives 62.90% and changes 7.80% of outcomes.
Neither substitution is equivalent to editing the actual gates.

Run `python -m experiments.quartet --verify-all` to reproduce both panels,
including the SIMD check of all labels and choices. The simultaneous intervals
resample training starts 20,000 times over eleven registered quantities.

## Does earlier credit help the final decision?

Give the last use of the recurrent matrix its own copy. Starting at update
8,192, change which gradients reach each copy over the next 4,096 updates.
If both receive both gradients they stay tied. When one direction is cut,
the two copies can adapt to different roles. Measure strict four-way reversals.

| Effect of cutting earlier credit to the last copy | Change, percentage points |
|---|---:|
| Last-step credit still reaches the earlier copy | −2.08 |
| Last-step credit already withheld from the earlier copy | +2.58 |
| Difference on 192 starts, 95% interval | +4.66 [3.73, 5.64] |
| Difference after redrawing training batches | +4.76 [3.90, 5.68] |

With both directions cut, matching gradient and step lengths to ordinary
training raised reversals by just 0.28 points [−0.30, 0.84]. The forecast
of over 2.5 points failed. Ordinary accuracy rose 1.77 points. Normalizing
each batch changes which gradients Adam remembers. At length three the same
split helped by 11.85 points at width four and gave −0.32 points at width
16, where ordinary reversal was already 97.65%. This interaction depends
on the intervention and stage of learning.
See [sharing-pressure](../evidence.md#record-detection-and-comparison).

## Open
- At 4,096 updates the running maximum already decodes with R² of .71–.86.
  Which connections turn that information into correct choices on 42–53% of inputs?
