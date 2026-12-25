# Why do some starts do better?

> Open. Each network has a measurable direction to later accuracy, but none of nine traits we named describes it or causes the gap.
> Fate forms early, then heals. One redrawn weight matters at birth. Pushes of one natural spread at 4,096 mostly vanish.

[When the finish is decided](clock.md) shows that random starts share later
accuracy only as wholes. That is sensitivity, not an explanation. Here we
look for what successful networks have and test whether it causes success.
Later accuracy is the mean over 12,288–16,384. Between starts it has a
standard deviation of .058. Raw outputs: `git show 4dfff473:runs/7733d158f375c081/result.txt`
and `git show 4dfff473:runs/8b1a0958aae58f03/result.txt`.

## What do better networks look like?

A census of 4,096 new lives, correlations only. Slow is mostly late. In the
192 archived full-length runs the poorest fifth at 16,384 rises from 67% to
91% and the richest from 83% to 95%.

| Mean of poorest / richest tenth | 1,024 | 4,096 | 8,192 | 16,384 |
|---|---:|---:|---:|---:|
| Always-on units, share of readout | .78 / .73 | .77 / .63 | .65 / .40 | .41 / .31 |
| Switching units, negative input | 0.6 / 0.8 | 1.0 / 1.3 | 1.2 / 3.0 | 2.6 / 4.4 |
| Switching units, positive input | 1.0 / 1.2 | 1.1 / 1.9 | 1.3 / 2.6 | 2.0 / 2.6 |

Nearly every network loses most of its switching units between 512 and
1,024. Better ones regain them sooner. Raw memory of all ten inputs
correlates −.30 with later accuracy among networks equally accurate at
4,096. No single stage holds the delay. Past 50% accuracy, time spent so far
barely predicts the time a run needs for the next five points.

## Do those traits cause it?

| Intervention | Predicted | Observed |
|---|---|---:|
| Give a unit computing leader minus input, against the same unit with the input sign flipped | ≥ +.010 | −.0189 [−.0215, −.0163] |
| Make single values a worse clue to rank before 4,096 | > +.005 | −.0090 [−.0134, −.0045] |
| Make them a better clue | < −.005 | +.0003 [−.0039, .0043] |

Both guesses failed. The second barely changed how many units stay on, so it
does not clear that state. We then pushed nine traits up and down by about
one natural spread at 4,096 with the loss nearly fixed. They cover loss,
weight length, memory of inputs and leaders, silence, nonlinearity,
dethroning and signal count.

* The largest effect is −.0033 [−.0042, −.0023], for larger weights. Place of
  the runner-up gives +.0008 [.0002, .0013]. The other seven and the random
  control include zero. The registered repeat on fresh starts was not run.
* By 8,192 at most .08 of a spread of any push is left. Pushed copies keep
  their fate, with correlations of .93 or more to the intact copy.

## Can a network tell us?

Shake 8 unselected networks 2,048 ways each at 4,096 and regress later
accuracy on the shake. The direction fitted on one data stream predicts the
value of shakes on another (r .29 to .83), and the two fitted directions
agree (cosine .37 to .84). All nine trait gradients together span 0 to .03 of
it, where chance is .02. One unit's incoming recurrent weights hold .09 to .32
of the recurrent part. A random direction would give .11, and at most .135 in
95% of draws.

So the cause is there to be measured in each network, and our vocabulary
misses it. The next test follows one network along its own direction and
records what changes, unit by unit.
