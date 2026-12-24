# When is the finish time decided?

> The time to sustained 75% is mostly decided by update 2,048, when accuracy explains under 1% of it.
> The recurrent matrix carries most of what early data decides. The initial advantage is in how the three matrices align.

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
