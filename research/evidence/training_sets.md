# How quickly can a training set teach RNN432?

> Showing a learner its hardest examples first reliably delays it. No single rule reliably wins at sustained 75%.

[Protocol](../../experiments/lessons/README.md) · [Full results](../../results/experiments/lessons/report.txt) ·
[Measurements](../../results/experiments/lessons/panel.npz) · [First start](../../results/experiments/lessons/start32.npz)

The target is the position of the runner-up among ten new independent
standard normals. Two fresh panels of 16,384 rows per check measure accuracy.
Require three consecutive passes at 512-update intervals. Report the first
pass of the three. Keep a miss through 24,576 in the restricted mean at
24,064, the first step with too little follow-up to test. There are 32 pairs
of initializations, each pair sharing a training stream and evaluation rows.

## A fast and a slow course from the same start

At the preselected initialization 5620032 all ten **selection** rules succeeded.
For 8,192 updates form 1,024 pairs of candidate examples per batch. The network
assigns both members a probability of the true answer. Pick the higher one
for easy or the lower one for hard. Always train on the true answer. Then
continue on the same ordinary examples. Easy reached the target at **8,704**,
random at **17,920**, and hard at **23,552**.

For **permutation**, give each network the unchosen examples next, in the same
pair order. All arms have now seen the same multiset at step 16,384. Finish
with the common ordinary tail. Larger true-class margin won at **10,240**.
Highest confidence took **21,504**, the latest success. Larger input gap
missed the target. A miss is separate from the set of finite crossing times.

These are hindsight extrema among the ten policies. To replay their actual
training rows and check every saved weight, moment and score, run

```sh
"$SCIENCE" -m experiments.lessons.courses results/experiments/lessons/start32.npz --verify
```

[Search from another initialization](../../experiments/lessons/README.md#search-from-one-initialization)
with any target in (0, 1]. Searching costs substantially more than a single
course. The study used the stock CPU optimizer with correctly labelled rows.

## What generalizes across starts?

| Choose by | Selection updates | Misses | Permutation updates | Misses |
|---|---:|---:|---:|---:|
| Random | 16,256 | 8 | 16,392 | 8 |
| Easy | 14,168 | 6 | 15,712 | 5 |
| Hard | 18,744 | 10 | 19,368 | 8 |
| Larger true margin | 14,024 | 6 | 15,464 | 5 |
| Correct | 15,128 | 7 | 15,976 | 3 |
| Higher confidence | 17,344 | 13 | 17,840 | 16 |
| Larger input gap | 16,464 | 12 | 16,944 | 15 |
| Closer top two | 16,848 | 8 | 17,496 | 8 |
| Other start’s easy | 13,992 | 5 | 15,240 | 6 |
| Easy learner’s rejects | 14,928 | 4 | 17,104 | 7 |

Each interval below is simultaneous across all 90 comparisons at 75%.
Resample the 32 independent streams, keeping both initializations together.

* Hard delayed learning versus random by 2,488 [219, 4,757] updates with
  selection and 2,976 [1,059, 4,893] with permutation. The latter rules out
  the final composition of the pool as a sufficient explanation.
* Easy beat hard by 4,576 [2,283, 6,869] with selection. Easy’s estimated
  savings against random were 2,088 [−163, 4,339] with selection and
  680 [−1,378, 2,738] with permutation. Both missed the registered thresholds.
* Taking the examples rejected by a **separate** easy learner with the same
  initialization beat picking one’s **own** current hard examples by 3,816
  [1,276, 6,356] with selection. That misses the predicted lower bound 1,536.
  After their first different update the two selectors face different models.
* If told every outcome, the mean earliest and latest successful times would
  be 9,744 and 20,416 for selection, 10,784 and 20,960 for permutation.
  All 64 starts have a success. Only 19 per schedule succeed under every rule.

Saving updates can still cost more compute. Including the selector, reaching
the restricted clock cost 3.97 CPU seconds for easy selection against 2.85
for random. Using the other start’s easy choices cost 5.46 including the
teacher. These machine-specific measurements exclude input draws, evaluation
and searching over rules.

## Confidence and accuracy separate

Confidence minus accuracy rose 13.85 [12.80, 14.89] percentage points for
easy relative to random at release. After 512 ordinary updates the difference
was 0.24 [−0.62, 1.09] points. At release, scaling each model’s logits by a
single nonnegative factor fitted on separate rows reduced the excess
cross-entropy from 0.285 to 0.043. A positive multiplier preserves every
choice. This isolates a large scale error but cannot explain how long the
choice differences last.

For the registered clocks, controls and calibration checks see
[events by question](../registrations.md). The [manifest](../../results/experiments/lessons/raw.sha256)
records the original 96 input files, including machine-dependent timings.
The compact panel stores all scores, costs and hashes of masks and trajectories.

## Where does the difference persist?

An independent study (`gate-curriculum`) compared easy, hard and ordinary
selection on 80 fresh starts. After 2,048 ordinary updates, easy retained
6.82 [4.31, 9.33] percentage points over ordinary and 15.56 [13.16, 17.96]
over hard. Average restricted times were 14,355, 19,123 and 17,491 for
easy, hard and ordinary, with 6, 20 and 13 misses. The easy advantage over
ordinary was 3,136 [1,869, 4,371] updates with a pointwise interval.
The earlier panel used a wider simultaneous family across ten policies.
Easy still consumed more CPU time.

Refit a fresh output layer using independent labelled examples. Reset Adam
history, match response scales and constrain the length of the recurrent
update to the ordinary value. After 2,048 updates, easy beat hard on all
80 starts, by 18.67 points [16.28, 21.06] on average. The learned input and
recurrent weights still supported different performance. The intervention
also damaged hard more, so the size of this gap cannot be attributed solely
to recurrence. Native accuracy before release predicted the subsequent
easy–hard gap better than refit accuracy did (correlations 0.731 and 0.629).
An additional control matching the gap between the top two logits only
reached a pilot.

## Does the chosen course survive a different continuation?

Keep the first 8,192 updates of each selection course. Freeze the choices
from the original experiment, replace every subsequent batch and refresh
all evaluation panels. The [continuation](../../results/experiments/lessons/continuation.txt)
covers all 640 trajectories. Intervals are simultaneous over eight contrasts.

| Original choice per start | New restricted mean | Misses | Mean if swapped within pair |
|---|---:|---:|---:|
| Earliest sustained 75% | 9,992 | 0 | 14,776 |
| Latest successful 75% | 20,184 | 9 | 16,616 |
| Highest accuracy at 8,192 | 11,408 | 2 | 15,728 |
| Lowest accuracy at 8,192 | 19,296 | 13 | 17,936 |

The earliest course saved 4,784 [2,868, 6,700] updates versus applying
the policy selected for the other start on the **same stream**. It saved
4,056 [2,512, 5,600] versus always using the other learner’s easy choices.
It was still earliest on 55/64 starts, counting ties. The latest successful
course stayed latest among successes on 33/64. It delayed learning 3,568
[1,952, 5,184] versus swapping but only 1,040 [−234, 2,314] versus hard.
The latter misses the predicted 512-update lower bound.

The fast and slow choices separated by 10,192 [9,029, 11,355] updates.
Using only accuracy at release yielded 7,888 [6,347, 9,429]. Both choices
require training multiple candidates. The test isolates persistence within
an initialization and its first batches. It leaves prediction from initial
weights alone open. [Replay the scores](../../experiments/lessons/README.md#fresh-continuations).
