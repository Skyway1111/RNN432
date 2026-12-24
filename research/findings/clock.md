# When is the finish time decided?

> The time to sustained 75% is mostly decided by update 2,048, when accuracy explains under 1% of it.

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
is .824. What carries the time, and whether it sits in the weights or the
Adam moments at 2,048, is open.
