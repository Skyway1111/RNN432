# When is the finish time decided?

> The time to sustained 75% is mostly decided by update 2,048, when accuracy explains under 1% of it.
> The recurrent matrix carries most of what early data decides. The initial advantage is in how the three matrices align.
> No part of a random start carries that advantage. Redrawing one weight of 432 loses a fifth of it.

Take one ordinary run at some step, continue it on two independent streams
and correlate the two times to sustained 75%. Raw output:
`git show 9e57642f:runs/9bb744c71df8eb74/result.txt`.

| Fork at step | Mean accuracy | 64 study starts | 128 fresh starts |
|---:|---:|---:|---:|
| 0 | 0.10 | .549 [.301, .750] | .467 [.312, .606] |
| 512 | 0.22 | | .559 [.409, .692] |
| 1,024 | 0.25 | .785 [.682, .865] | |
| 2,048 | 0.36 | .922 [.875, .957] | .857 [.789, .914] |
| 4,096 | 0.48 | .950 [.926, .970] | |
| 8,192 | 0.60 | .951 [.914, .981] | |

The registered forecast put the halfway point between 2,048 and 6,144 and
was refuted. The fresh panel met a second forecast, logged before it ran.
Typical runs finish near 16,900, yet at 2,048 accuracy explains 0.6%
[0, 7.2%] of the variation in finish time. Neither the seven
[four-case measures](training.md#why-can-the-right-comparison-still-lose)
nor 12 rescaling-invariant weight summaries recover it at that age. Misses
count as 24,064. Among pairs that both finish the fresh correlation at 2,048
is .824.

## Which part carries it?

Train one initialization on two early streams, then at 2,048 move one part
between these twins in both directions. The share is how much of their
difference in finish time follows the part, scored on a separate future.
Raw output: `git show 7dbd5ea0:runs/668da8273421f287/result.txt`.

| Part moved, 128 twins | Share |
|---|---:|
| Recurrent matrix and its moments | .640 [.496, .796] |
| Output matrix and its moments | .245 [.105, .361] |
| Input matrix and its moments | .093 [−.005, .191] |
| Both Adam moments, all matrices | .060 [−.029, .144] |

The matrices sum to .978 [.816, 1.116]. Chimeras finish 92 to 264 updates
after their parents on average, unresolved from zero.

At step 0 the matrices are independent draws, so any mixture is an ordinary
start. The share is the part of all variance in finish time that two starts
have in common.

| Shared at step 0, 192 starts | Share |
|---|---:|
| Everything | .494 [.377, .609] |
| Any one matrix | −.125 to .009 |
| Any two matrices | −.028 to .074 |
| Everything, hidden units relabeled in all three | .463 [.346, .577] |
| Everything, hidden units relabeled in the recurrent matrix only | −.102 [−.207, .003] |

Relabeling only the recurrent matrix keeps every entry, norm and eigenvalue.
The initial advantage is therefore in the alignment between matrices. We had
predicted that the recurrent matrix alone would carry the most. Intervals
still allow a share near .19 for some pairs. Which aligned paths matter is open.

## Can we read it early?

Not across starts. On 1,536 timed starts, 20 descriptions that ignore unit
labels explain at most 10% of finish time at 2,048 and nothing at 0. They
cover loss, lone-pulse responses, loop spectra, firing rates and what the
state encodes. Within one initialization units keep their identity. Grow
512 twins to 2,048 on separate data and predict mean accuracy over
12,288–16,384 with ridge on the raw weights. The three starts were selected
for large twin differences. Raw output: `git show 79108449:runs/99bc2c6a96e4b5be/result.txt`.

| Start | Held-out R² | Steering beyond random, accuracy |
|---|---:|---:|
| 5724059 | .657 [.594, .709] | +.0145 [.0070, .0221] |
| 5724098 | .671 [.608, .728] | +.0190 [.0115, .0263] |
| 5724108 | .147 [.076, .202] | +.0167 [.0069, .0275] |

Steering moves 48 unseen twins two standard deviations along the frozen
direction and trains them on a new future. It works in all three but misses
the registered .02 margin.

Twins fall into clumps. Units with small initial input weights settle on
either sign, and those signs alone reach R² .532, .305 and .013. Exchanging
one whole unit between twins on opposite sides moves .697 [.588, .850] of
the gap for unit 9 of 5724059 but .195 [.052, .323] for unit 2 of 5724098.
Control units moved .416 and .316. The input weight alone moves nothing.
These exchanges had no same-side control. In [fresh networks with one](fate.md#do-such-splits-add-up-to-the-gap)
the exchange alone moves .120 for a single unit, so some of each share may be disruption.
The side marks a coordinated change in several units. What sets the better
arrangement, in terms that carry across starts, is open.

## What must be kept for the fate to survive?

Keep one aspect of 1,024 random starts, redraw the rest and compare mean
accuracy over 12,288–16,384 with the intact start on other data. An intact
copy shares .599 [.555, .640] of the variance. The table gives each share as
a fraction of that. Raw output: `git show e859cf82:runs/b1ab5dc16900f0ee/result.txt`.

| Kept | Fraction | Redrawn | Fraction |
|---|---:|---|---:|
| All signs | .08 | One weight | .80 [.72, .88] |
| All magnitudes | −.09 | 0.1% of the variance of all | .78 [.69, .88] |
| 8 strongest units | .01 | Four weights | .48 [.38, .58] |
| 8 weakest units | −.06 | 1% of all | .39 [.30, .49] |
| All but 16 self loops | .25 | 5% of all | .20 [.11, .29] |

We had predicted that signs keep at least half and that a 5% change barely
matters. Redrawing 16 weights keeps .01 to .16 wherever they sit. Small
changes grow. A 0.1% change is 9.8 times further from the intact copy by
2,048 on identical data. Across all 17 kinds of change, including other
data alone, the distance reached by 2,048 and the share kept have rank
correlation −.97. This pattern was noticed after both rounds.

So the search for one early feature shared across starts was looking for
something this test does not find. In two of the three families above,
70% of the late gap is failing to promote the old leader when a new maximum
arrives. That skill is where slow runs differ later. Its strength at 2,048
barely ranks finish times across starts (.07). [Why some
starts do better](fate.md) is a separate question.
