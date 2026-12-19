# How training writes position into recurrence

> Training on three position groupings set the dominant frequency in 192/192 cases. Rotating a recurrent mode changed the grouping.

[Original plans and results](../evidence.md#where-the-follow-up-tests-live) · [ARC’s example](circuit.md#the-phase-wheel)

## Teach a different grouping of the ten positions

Suppose a teacher reports only which half of the positions contains the runner-up.
The halves need not be contiguous. Alternating odd and even positions, for example,
produces five cycles per sequence. Can the teacher set the frequency of the
network’s response to an input?

For each of 48 new starts, train the 432 weights on five balanced groupings
with dominant frequencies from one to five cycles. The target spreads probability
uniformly over positions in the correct group. At 1,024 updates, measure how
each input position correlates with the final hidden units, divide by their
standard deviations, and add the Fourier power across units. All 240 responses
peaked at the frequency taught. With the recurrent matrix from one grouping
and input weights from another, 470/480 followed the recurrent donor on an
independent panel. For irregular groups the forecast from initialization
failed to improve on the teacher’s spectrum alone (#952, #985, #991).

## Change the frequency after training

Use 64 new starts and three frequencies, two through four. Map each input group
to **the same output group across teachers** for a given start. Each teacher
uses the same ten output positions, probability distribution and label entropy
on average. Only the input grouping changes.

At update 1,024 the hidden responses followed the teacher in 192/192 cases.
The angle of the largest complex eigenvalue pair of the recurrent matrix
matched the taught frequency in 190. Change this angle by ±36° while keeping
its magnitude and eigenvectors fixed. This is a large intervention, about
45% of the matrix norm. It changed the apparent group of 44% of positions.
A forecast using Gaussian moments and learned gate probabilities got 94.8%
of individual positions and 74.7% of entire groupings right. A simpler
linear forecast got 94.7% and 74.2%.

Clear the readout and Adam history, keep the learning-rate schedule and train
on the ordinary task for 64 updates. Score whether the predicted and correct
positions share a group under each neighboring frequency. Measure the preference
for the lower frequency after rotating down, and for the higher after rotating up.
Average the two differences across starts.

| Recurrent edit | Preference in percentage points |
|---|---:|
| ±36° | 8.81 [8.55, 9.06] |
| ±18° | 5.58 [5.26, 5.89] |
| Randomize signs, match every absolute change | 1.30 [0.97, 1.65] |
| Change magnitude along the same mode, match norm | −0.01 [−0.02, 0.00] |

These are pointwise 95% intervals over starts. Freezing the recurrent matrix
during retraining preserved most of the preference but changed 49.7% of
individual choices. The ordinary task accuracy was only 18.4% after 64 steps.
The experiment shows that recurrence carries a learned grouping. How the
timing in the mature ARC model arises under ordinary labels remains open.

## Check the evidence

Run `python -m az.swarm event 1029 1058 1061` after `init`. The [archive](../evidence.md#archive)
contains the training records, predictions, controls and independent check in
`registrations/conductor/rhythm/`. Follow the two scoring commands in
`registrations/README.txt` to rebuild both reports.
