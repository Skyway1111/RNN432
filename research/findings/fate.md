# Why do some starts do better?

> Open. Splits of single units decide some outcomes, but carry about 15% of the variance between networks. Nine named traits carry little.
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

These directions describe little of the gap between networks. The 4% shakes
spread later accuracy by .044 of the variance between starts in these eight
networks, and by .028 [.016, .042] in 24 fresh ones. An earlier version of this
page said the cause of the gap was there to be measured. That went too far.

## What does one direction do?

Exploratory. Network 5 was picked because its shaken copies fell in two groups.
Raw output: `git show ac862413:runs/b65ca7f530483140/pilot/network5.txt`.

* The groups end near .78 and .82 and look the same until about 9,000. On a new
  stream the frozen direction picks the group with AUC .95 (96 shakes).
* Moving .2% of the weight length along the direction sends unit 1's input
  weight to 1.87 or .94 by 8,192. In the better group the unit stops being on
  for nearly every input: 32% of inputs at 10,240, against 80%.
* Exchanging unit 1 at 6,144 moves .56 [.49, .65] of the later gap. The same
  unit from a copy on the same side moves −.08 [−.19, −.01] and a random other
  unit .01 [−.02, .05] (14 pairs). Unit 1 and the other 390 weights have about
  equal say, since either half of a chimera wins about half the time.
* Two copies 7e-8 of the weight length apart stay close until about 6,400, then
  separate at a doubling time near 490 updates, mostly in unit 1.

Network 0 lost its two groups on the new stream.

## Do such splits add up to the gap?

Registered, and no. Take 24 fresh starts with 32 siblings each. A sibling has
1% of its birth variance redrawn and its own data to 4,096, so units still
match. Siblings cover .859 [.796, .943] of the variance between networks. Two
siblings disagree on a unit when it is on for shares of inputs more than .1
apart at 6,144. Exchange those units between 144 random pairs, choosing
units, pairs and donors from weights alone. Raw output:
`git show ac862413:runs/b65ca7f530483140/result.txt`.

| Exchanged at 6,144 | Share of the pair's later gap that follows |
|---|---:|
| All units they disagree on, on average 2.7 units and a quarter of the weights | .415 [.340, .479] |
| The same units from a sibling that agrees with the host | .241 [.154, .324] |
| As many units they agree on | .261 [.185, .348] |
| The one unit they disagree on most | .247 [.194, .297] |
| The same unit from a sibling that agrees with the host | .120 [.070, .172] |

An exchange that only scrambles both networks scores .5 here, so the evidence is
the excess over the agreeing sibling. It is .173 [.096, .249], or .149 [.084,
.216] of the variance between networks. The registered bar was half. With
nothing subtracted it is .356 [.291, .412], still below the bar.

* The unit's side is readable early. On-share at 4,096 ranks siblings by their
  side at 8,192 with mean AUC .932 over 154 divided units.
* The rule misses splits that have not shown yet, including unit 1 of network 5.
  A follow-up, logged before it ran, counts units that disagree by 8,192. It
  gives .219 [.114, .320], and .447 [.359, .532] with nothing subtracted.
* All six registered predictions held. Twelve development pairs had already
  suggested the answer, so they were not blind.

So splits of single units are real, readable and causal, and most of the gap is
elsewhere. Exchanging units is blunt, since any foreign unit costs a network part
of its fate. The next test should follow what the other 85% has in common.
