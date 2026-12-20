# Which training set reaches the target first?

Each batch contains 1,024 pairs of independent Gaussian rows. Choose one
member of each pair for 8,192 updates. Always teach the true runner-up.
Two starts see the same stream. Each learner uses its own weights unless
the rule names another source. Resolve ties by taking the first member.

| Rule | Prefer |
|---|---|
| iid | First member |
| easy | Higher probability on the true class |
| -easy | Lower probability on the true class |
| correct | Correct choice |
| margin | Larger logit advantage over the strongest wrong answer |
| confident | Higher largest probability, ignoring labels |
| gap | Greater distance from the runner-up to its closest neighbor, divided by input norm |
| -upper | Smaller gap between the two largest values, divided by input norm |
| other | The easy choices made from the other initialization |
| rejected | The rows declined by a separate easy learner from the same initialization |

**Selection** continues with 16,384 fresh ordinary batches.
**Permutation** instead uses the declined rows in the same pair order for
8,192 updates, then the last 8,192 ordinary batches. By update 16,384 all
permutation arms have seen exactly the same examples. The iid control here
presents all first members, then all second members.

The [native trainer](../../az/learner.py) uses float32 AdamW with ARC’s
learning-rate schedule. The input stream and floating-point arithmetic
differ from upstream CUDA. The saved bits specify a fixed training set
without calling a selector on replay. A fresh easy or hard run needs
two scored rows per trained row during selection. Charge the teacher run
for transferred and rejected sets. Report design, data and replay costs
separately from the number of updates.

## Locked comparison

Data indices 32–63 pair starts 5620000 + index and 5620200 + index.
Use PCG64 with 5620000 + index plus 1000 for candidate pairs, 3000 for
ordinary continuation, 4000 and 5000 for evaluation. Development used
indices 0–15. Use every start. Check every 512 updates on two fresh
panels of 16,384 Gaussian rows, pooled and shared across treatments.
Take the first of three consecutive checks at or above 75%. A miss has
restricted time 24,064, the first untestable start. Report the count of
misses as well as restricted means. Repeat descriptively by panel.

Predict that easy beats iid by at least 1,536 updates on selection and
1,024 on permutation. On selection expect easy to beat -easy by 2,048
and rejected to beat -easy by 1,536. Compare all 45 pairs in both
schedules as one simultaneous family. Repeat for 60% and 80% as separate
secondary families. Reserve the fastest or slowest designation for a
rule beating every other one in its schedule. Report empirical extrema
for individual starts separately. They use hindsight.

At update 8,192 predict easy increases confidence minus accuracy by over
0.10 versus iid. Predict the difference lies within ±0.02 after 512 fresh
updates. Predict that fitting one positive multiplier on the logits
removes over half the initial excess cross-entropy. Fit on 4,096 fresh
rows from one panel, score on 4,096 from the other. Treat the two gap
contrasts, excess loss and residual loss minus half the excess as a
separate family. For all families use 20,000 paired bootstrap draws,
PCG64 5629026, resampling whole data indices. Use the 95th percentile of
the maximum absolute deviation divided by its bootstrap standard deviation.
Only claim an effect beyond a threshold if the entire band clears it.

## Replay

Use the [science environment](../../swarm/README.md#local-setup). In a full
clone, recover the 96 original files and check the report against either
the compact panel or the raw measurements.

```sh
r=results/experiments/lessons
"$SCIENCE" -m experiments.lessons.report "$r/panel.npz" | diff -u "$r/report.txt" -
out=$(mktemp -d)
git archive c9bbf31854 registrations/lesson-cohort | tar -x -C "$out"
raw="$out/registrations/lesson-cohort"
(cd "$raw" && sha256sum --quiet -c raw.sha256)
"$SCIENCE" -m experiments.lessons.report "$raw" | diff -u "$r/report.txt" -
```

Training from scratch takes hours of CPU time with GCC, libmvec and AVX-512.
Split at any data index. Timings will vary.

```sh
out=$(mktemp -d)
"$SCIENCE" -m experiments.lessons.choose
"$SCIENCE" -m experiments.lessons.train "$out" --check
for stage in train measure permute; do
    "$SCIENCE" -m experiments.lessons.$stage "$out" $(seq 32 63)
done
```

To recover a data stream, use `batches(i, bits, permutation=True)` from
[train.py](train.py) with `bits` equal to one policy and start in the
saved training file. Leave out the flag for selection. Each chunk has
shape (128, 10, 1024) in update, position and batch order.

## Search from one initialization

Give [courses](courses.py) a flat array of 432 initial weights in input,
recurrent and readout order. Adam starts at zero. Choose a data index from
0 to 199. Only the `other` rule uses the separate start 5620200 + index.
The search trains all ten policies on both schedules. The resulting file
holds the initial weights, packed choices, validation scores and hashes.

```sh
"$SCIENCE" -m experiments.lessons.courses courses.npz --weights initial.npy --index 0
"$SCIENCE" -m experiments.lessons.courses courses.npz --target .75 --verify
```

The second command ranks the courses, verifies one example of each finite
extreme and reports misses separately. A miss could take longer than every
success or never achieve the target. The ranks describe this search on the
saved panels. They are selected in hindsight. Searching and verifying take
additional work beyond the number of training updates in a winning course.

To train directly from the saved inputs without a teacher, load the bundle
as `z`. Pass `int(z["index"])` and `z["bits"][j]` to `batches` for the
policy at `z["rules"][j]`. Use `permutation=True` to include the other half.
The learner computes the true labels as it trains.

## Fresh continuations

The [follow-up](../../research/evidence/training_sets.md#does-the-chosen-course-survive-a-different-continuation)
shares the first 8,192 updates and independently replaces the suffix and
assessment rows. Recompute the results from saved scores or collate the
original 32 files from the archive in a full clone.

```sh
r=results/experiments/lessons
"$SCIENCE" -m experiments.lessons.continuation report "$r/continuation.npz" | diff -u "$r/continuation.txt" -
out=$(mktemp -d)
git archive d8c25e75c4 registrations/lesson-tail | tar -x -C "$out"
taildir="$out/registrations/lesson-tail"
(cd "$taildir" && sha256sum --quiet -c continuation.sha256)
"$SCIENCE" -m experiments.lessons.continuation collect "$taildir" | diff -u "$r/continuation.txt" -
```
