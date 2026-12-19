# When does the network start revising earlier scores?

> By warmup's end all five 432-weight runs gain from revising the two earlier leaders. Their total loss clears the additive limit later.
> At least 8.35% of the example's answers differ from every scale-invariant additive rule at the seven-input cut.

[Decision experiment](../../experiments/reversal_distance.py) · [All checkpoints tested](../../results/experiments/reversal_distance.txt) · [Loss experiment](../../experiments/reversal_loss.py) · [Losses and quadrature](../../results/experiments/reversal_loss.txt)

## Detecting an interaction even when the answer is wrong

Split the input after seven numbers. An additive rule scores each earlier position i with
Fᵢ(prefix) + Gᵢ(suffix). Allow arbitrary suffix-position scores and a fixed priority for ties.
The [accuracy bound](reversal.md) concerns the task. To bound disagreement with the **network**,
take a prefix p and its copy p′ with its largest two values swapped. Append the same suffix to
both. If the network chooses different earlier positions i and j, matching both requires

$$F_i(p)-F_i(p') > F_j(p)-F_j(p').$$

Subtract the two winning inequalities. At least one is strict under fixed priority. A different
suffix producing j and i demands the reverse inequality. For each unordered pair count the less
frequent direction and divide the sum by twice the suffix count. Every additive rule must miss
at least this fraction. A rule with fixed earlier ranking also misses all but one earlier
winner per orientation. An arbitrary choice based on the whole tied set could encode an answer
by tying a suffix position selectively. That convention is excluded.

**Pooling scales.** Multiplying all ten inputs by a positive number preserves a bias-free
ReLU network's answer. Suppose the competing rule also has this invariance. Write p = Rθ,
with θ uniform on the sphere and R an independent chi radius. An ordered pair produced at
one radius can be produced at any other by scaling the suffix too. The conflicting directions
can now be counted across radii at fixed θ, strengthening the test.

| 432 weights | Warmup, 2²⁴ | End, 2³⁰ | End, both predictions correct only |
|---|---|---|---|
| s0 | 2.66% | 7.02% | 6.88% |
| s1 | 2.73% | 5.87% | 5.66% |
| s2 | 2.54% | 8.25% | 8.18% |
| s3 | 4.23% | 8.09% | 7.92% |
| s4 | 3.06% | 5.93% | 5.79% |
| Example | — | 8.35% | 8.30% |

Entries are simultaneous one-sided 95% lower limits on disagreement for invariant decisions.
The last column counts only conflicts where both prefix orders have the true answer.
Without pooling, the example's estimate is 8.21%, with a lower limit of 7.93%.
These are lower bounds. Finite suffix samples can miss conflicts.

Use 32,768 independent directions and 64 Latin hypercube draws per direction. Each suffix
and radius has the right marginal law. The empirical minimum lower-bounds the errors of
each candidate on the same samples, so its expectation lower-bounds their population errors.
Hoeffding over directions uses ranges [0, 1/4] for opposite pairs and [0, 6/7] for fixed
rankings, with a union over 192 entries. The numerical computations use float64.

## How much loss does the interaction save?

Let H and L be the two conditional probabilities from [the reversal test](reversal.md).
Discard competitors other than the two leaders a,b when an earlier position is correct.
For each suffix average the two orders. By convexity their binary loss is at least the
loss at the mean correct margin. Additive scores make this margin c on H and −c on L
because the suffix cancels. Minimizing H log(1+exp(−c)) + L log(1+exp(c)) gives
c = log(H/L). Averaging gives a sharp cross-entropy infimum in nats,

$$B=E[(H+L)\log(H+L)-H\log H-L\log L] = 0.36331635.$$

Use the optimal margin on the earlier pair. Send irrelevant logits to −∞ and a correct
suffix logit to +∞. Equality in the limit does not need any suffix help for earlier logits.

**Pair gain** is B minus the actual binary loss weighted by H,L. Total loss equals B minus
this gain plus the cost of the other eight classes when an earlier leader wins and the cost
on examples whose correct position is in the suffix. The tangent to binary loss at the
optimal additive margin also bounds the gain above by E[HL I / (2(H+L))], where I is the
four-margin interaction. This linear quantity alone greatly overstates the gain.

| Seed | First positive pair gain | Gain at 2²⁴ | First total loss below B | Final loss ± SE |
|---|---|---|---|---|
| s0 | 2²³ | .096 | 2²⁸ | .265 ± .003 |
| s1 | 2²⁴ | .105 | 2²⁸ | .329 ± .003 |
| s2 | 2²⁴ | .064 | 2²⁷ | .167 ± .002 |
| s3 | 2²³ | .141 | 2²⁶ | .196 ± .003 |
| s4 | 2²³ | .101 | 2²⁸ | .302 ± .003 |

Times give the first saved checkpoint by point estimate. The s1 crossing at 2²⁸ is only
1.5 standard errors below B. For s2 from 2²⁶ to 2²⁷, pair gain rises by .124 nats while
total loss falls by .155. Inputs are 32,768 independent prefix quartets and 32,768 independent
ordinary draws for suffix-label losses. This identifies when the behavior helped. It does
not establish which training gradients caused it.

## Stronger limits under scaling

At any one prefix, an additive rule must sacrifice one order on all H suffixes or one
order on all L suffixes. With invariant decisions the same branch must be sacrificed
at every radius of a ray. This makes the accuracy ceiling
1 − Eθ[min(EᵣH, EᵣL)]/2 ≈ **90.2155%**. The [attaining construction](reversal.md) works
with the preferred branch chosen per direction and a crossing at the raw prefix midpoint.
Apply a bounded increasing function to both midpoint and suffix maximum before comparing.

If the logits are homogeneous of degree one, the mean margin is Rλ(θ). Minimize the radial
average of the binary loss by solving Eᵣ[R((H+L) sigmoid(Rλ) − H)] = 0 for each direction.
This raises the loss infimum to **.3775433 nats**. The construction for B works with these
margins and arbitrarily large penalties proportional to the input norm.

Both numbers use numerical quadrature. On the unit sphere write the largest coordinate as
sin(t). The remaining coordinates have length cos(t) and their maximum must be at most
sin(t). Recursing with this truncation gives the two largest coordinates' joint density.
The raw output compares 128, 256 and 512 angular nodes per dimension, each with 64 radial
nodes. The displayed precision is a numerical check, without a certified integration error.
