# Can pairwise scores reproduce the learned choices?

> Perfect runner-up selection needs only pairwise scores. Matching the decisions of any final 432-weight model requires at least three inputs.
> Exact witnesses also work on one 32-weight model. They establish a difference on sets of positive probability, with no useful estimate of their size.

[Integer certificates](../../experiments/choice_order.py) · [All results](../../results/experiments/choice_order.txt) · [Exact arithmetic](../../az/model.py) · [A pairwise solver](records.md)

## Eight inputs that separate the explanations

For ARC's example use the following ten positions, switching the three bracketed
entries independently. Multiply every value by the same positive scale, e.g. 1/184,
without changing the choice.

```text
170  [-36 or 93]  [-497 or 25]  169  134  129  -24  [184 or -139]  -115  -74
```

With an even number of switches the network chooses position 0. With an odd number
it chooses 3. Here and throughout the code, positions count from zero. The correct
answer only depends on the last switch. The first two varied inputs always lie below
both candidates.

Suppose scores are sums of arbitrary functions of at most two inputs. Consider the
score of position 0 minus that of position 3. Its sum over even corners equals its
sum over odd corners, since each term misses at least one switch. The observed
choices require the first sum to be positive and the second negative. Even allowing
ties under a fixed priority, at least one inequality must be strict. Thus every
such classifier disagrees with the network on at least one corner.

The network has a strict winner at all eight corners. By continuity the result
holds for entire boxes around the values. Couple the eight sequences by using the
same draw from each interval wherever its value appears. The argument still forces
at least one disagreement. All boxes have positive Gaussian probability, ruling out
almost-sure equality even for discontinuous pairwise scores.

## Where the witnesses transfer

The other models have their own switches. Entries are the positions chosen with
even and odd parity, then the smallest winning margin in the original integer scale.

| Network | Even | Odd | Minimum margin |
|---|---:|---:|---:|
| Example | 0 | 3 | .667 |
| s0 | 6 | 2 | .683 |
| s1 | 6 | 0 | .490 |
| s2 | 8 | 0 | 2.401 |
| s3 | 7 | 4 | .815 |
| s4 | 4 | 7 | .329 |
| 32 weights, s1 | 0 | 1 | .479 |

Search optimized a smooth minimum of signed classification margins, then rounded
scaled inputs to integers. The proof only needs the resulting small tables. Every
stored weight is a dyadic rational. Choose a common denominator b, propagate
integer states scaled by bᵗ after t inputs, and compare integers at the output.
A separate PyTorch forward pass agrees on all 56 winners.

The eight choices in each 432-weight zoo row first all match at the final saved
checkpoint. The smaller model first matches at 262,144 updates. These cases were
selected at the endpoint. Earlier models may violate the same limit elsewhere.
Failure to find witnesses on the other four small models leaves their case open.

## Exact logit order is already high at initialization

For any network of length n, sum its vector of logits over all 2ⁿ sequences in
{−1,1}ⁿ with alternating signs. A sum of functions each missing even one input gives
zero. A common input-dependent logit shift leaves the range across outputs unchanged.
All 180 checkpoints and the example have a strictly positive range by exact arithmetic.

This forces order n for reproducing the logit differences. It holds even for
[the tiny models stuck at chance](sizes.md). The decision test above concerns a
different question. The task itself admits perfect classification with a sum of
pairwise terms, regardless of the interaction order in the learned margins.
