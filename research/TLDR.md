# What we can predict about the runner-up networks

> We can predict how a comparison grows once it forms. Predicting the whole 432-weight circuit from initialization remains open.

[Experiment index](evidence.md) · [Findings](README.md) · [Benchmarks](../benchmarks.md)

ARC’s networks read independent standard normals and report the position of the
second largest. With two inputs this is the minimum, with three the median.

**Start with the receiving unit.** A recurrent row $R_i$ turns the previous state $h$
into a threshold $T=-R_i h/a_i$ for nonzero input weight $a_i$. The unit emits
$[a_i(x-T)]_+$. Moving the threshold changes which examples activate the unit and
send gradients through it. A [positive pulse](findings/gate_memory.md) reveals
how long a record shifts the threshold.

## How training builds a comparison

**10 weights.** Some starts silence gradients on half the input space. From initial weights,
24 analytic gradient calculations predicted which answers could win strictly after
16,384 updates in 957/1,024 runs. A sign rule got 78%.
[Ties and failures](findings/basins.md)

- **Adam helps assign roles early.** Swap the units’ squared-gradient estimates for
  input and output weights at step 2,048. This switched which unit contributed
  more of the score slope 16,384 steps later in 113/164 eligible runs. Swapping
  momentum switched none. At 8,192 the scale swap switched 1/176. [Slope split](evidence.md#two-inputs)
- **Batch noise keeps shaping weights.** Model how batches disturb the decision
  boundaries and later updates restore them. For the 68/96 starts with both gates
  oriented and overlapping at step 8,192, this predicted all ten weights at 1,048,576 with
  0.032% of the squared error of freezing them. Copying two input gains between
  schedules left 72% of the final squared weight difference. Copying the slope
  split too left 3.3%. [Equations](findings/overlap.md) · [Transfer](findings/schedule.md)

**32 to 432 weights.** Two [teachers](findings/teachers.md) always disagree yet match
label probabilities given any single input. At step 512 their learners agreed on
56% of weight-change directions at length three and 98% at length ten. In the
32-weight model, changing only the [recurrent matrix’s teacher](findings/paths.md)
reversed rule preference in 82% of pairs, versus 17% for inputs and 12% for outputs.
[Pairing examples differently](evidence.md#what-supervision-teaches) also redirected
learning at fixed mean gradient. A simple forecast using gradient variance in each row was competitive.

**Starting from 432 weights.** The [forecast](evidence/curricula.md) uses a
quarter as many examples per update. At 4,096 steps its mean weights cut
squared error by 60% relative to freezing the initialization. At 32,768 the
gain was 26% and the choice forecast barely beat ignoring the start.
[Reordering](evidence/curricula.md#which-comparisons-to-practice) one Gaussian
pool to postpone predicted difficult cases delayed sustained 75% by 1,451
updates on average. Advancing them failed to establish a speedup. For two
inputs we can [solve a finite design problem](evidence/curricula.md#exact-extremes-for-two-inputs)
exhaustively, including the worst successful course.

Across [64 RNN432 starts](evidence/training_sets.md), choosing the higher
true-class probability in each pair reached sustained 75% 4,576 updates
sooner than choosing the lower one. Reordering the same pool to put hard
examples first delayed learning by 2,976 updates versus random order. The
best rule varied by start. The [saved courses](../experiments/lessons/README.md)
let you replay the first start or search from another initialization.
With [fresh batches after 8,192 updates](evidence/training_sets.md#does-the-chosen-course-survive-a-different-continuation),
the previously fastest course remained fastest or tied on 55/64 starts.
Selecting it required trying the courses first.
In ordinary training the [finish time is mostly decided by update 2,048](findings/clock.md),
when accuracy still says almost nothing about it.
Between twins from one start, [64% of the difference](findings/clock.md#which-part-carries-it) moves with the recurrent matrix and 6% with Adam’s moments.
What a random start contributes sits in [no single part](findings/clock.md#what-must-be-kept-for-the-fate-to-survive). Redrawing one weight of 432 loses a fifth of it.
By 4,096 most small pushes heal. [Why some starts do better](findings/fate.md) is open. Nine named traits have little or no effect.
Splits where one unit takes either of two roles can be read early and [carry about 15%](findings/fate.md#do-such-splits-add-up-to-the-gap) of the variance between networks.

## What the 432 weights do

A new maximum promotes the old leader to runner-up. Of 16 units in [ARC’s example](findings/circuit.md),
six track the maximum, detect increases and compare positions. The other ten carry
the decision. Other seeds distribute these roles. Recurrence can also [store position
groupings](findings/position.md) through a readout reset.

1. **Separate receiver from source.** A pulse at step 4,096 identified the detector
   at 65,536 in 106/128 models. Largest input weight got 100. Even given the detector,
   the pulse found its strongest source in just 15. Reversing opposed input and recurrent
   learning-rate changes switched the detector in 111/128. [Assignment](findings/assignment.md)
2. **Match the threshold shift.** Equal weight edits made the strongest delayed
   sender look 1.73 times as disruptive as weak senders. Matching the RMS threshold
   shift reduced that ratio to 0.99. [Control](findings/assignment.md#does-the-largest-delayed-signal-deserve-special-protection)
3. **Trace output feedback.** Swapping two output columns creates a gradient pulling
   normalized activities together. Simulating 64 steps from current weights and Adam
   state with independent data predicted 569/576 detector identities across three
   treatments. The unedited forecast got 474. [Derivation](findings/readout.md)
4. **Check behavior separately.** A [designed edit](findings/connections.md) reversed
   the target weight difference in 85/96 pairs versus 7/96 controls. On single-edge
   edits the same calculation underestimated output divergence 243-fold.
   [Withholding a comparison gradient](findings/readout.md#can-withholding-a-comparison-improve-later-accuracy)
   cost 5.42 accuracy points at release but gained 1.69 after 2,048 ordinary updates.
   A simpler threshold rule also worked.
5. **Separate direction from winning.** Swap the earlier leaders and append either a
   high or low final value. At warmup, the [interaction](findings/training.md#why-can-the-right-comparison-still-lose)
   had the right sign on 91.8% of weighted cases, but only 17.7% got all four answers
   right. That rose to 64.7%. How much credit goes to a stronger interaction
   depends on the score scale. Using the gap between the two highest scores gives
   68%, versus 35% using all scores. A [large penalty on the final position](findings/veto.md)
   explains much of the difference. It can keep growing after that position has lost.
   Even giving each position its own [constant offset](findings/order.md)
   at warmup can repair only 35–39% of the failures later fixed by training.
   A new record often moves the earlier scores in the wrong direction.

[Redrawing one input](findings/teaching.md#how-much-of-the-gain-actually-switches-a-choice)
shows that switching earlier leaders contributed 67–68% of postwarmup accuracy
growth. Only 38–39% came from switching after previously giving the same answer
twice. During training, [cutting earlier credit](findings/training.md#does-earlier-credit-help-the-final-decision)
helped or hurt depending on where the last-step gradient went.

## Can we estimate accuracy faster than sampling?

With **four inputs** a [decision-region integral](evidence/symbolic.md)
beat every raw hit fraction within a specified arithmetic budget on 40 new
edits. With ten, integrating just the last three inputs and the prefix length
cost far more than the variance saved.

**With ten inputs, the [held comparison](evidence/arc.md) found a clear
numerical advantage.** On perturbations of 192 new models, [integrating
late arrivals](angles/hybrid.md) gave **25.8% of independent sampling’s mean
squared error** at equal arithmetic across 13 budgets. At equal warm CPU
time, [sharing prefixes](angles/strata.md) over more weighted points gave
32.0% versus fresh sampling and 39.2% versus a precomputed bank. Building
a grid for one use lost the advantage.

Weighted hits are sampling. The hybrid deduces one conditional probability
for late arrivals but samples histories for the other nine inputs.
[The mechanistic part of ARC’s challenge remains open](angles/strata.md#what-does-this-establish-on-arcs-example).

[Why does integration help?](findings/variance.md) Averaging one input removes
almost the same absolute variance before and after training. The part arising
within a fixed label grows from 12% to 66% of that variance on five clean zoo
models. A changed response of the recurrent gates predicts individual switches
better than treating prefix and last input as additive.
