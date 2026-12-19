# What the second new record does to an earlier comparison

> In every 432-weight model the first new record promotes the old leader. A second high input adds little to its lead over the old runner-up.
> A sum of arbitrary pairwise scores can solve the task perfectly. It cannot reproduce these logit differences.

[Eight sequences](../../experiments/two_records.py) · [Exact witnesses and checkpoints](../../results/experiments/two_records.txt) · [Gate edits](../../experiments/record_paths.py) · [Edit results](../../results/experiments/record_paths.txt)

## One promotion or two?

Among the first eight inputs let a hold the maximum M and b the runner-up S. Give
each of the last two slots a low value below S and a high value above M. For each
of the four endings ij, with 1 meaning high, compute

$$ F_{ij}=\tfrac12[(z_a-z_b)(M,S,i,j)-(z_a-z_b)(S,M,i,j)]. $$

Only the values at a and b swap. Define D = F₁₁−F₁₀−F₀₁+F₀₀. Suppose each logit is a sum
of arbitrary functions of up to two inputs. A term missing either suffix slot
cancels in the mixed difference. A term using both suffix slots cancels in the swap.
So **D must be zero**, including with position-specific functions and a common offset.

Three exact classifiers make different predictions. Write g = M−S, and let s and t
be the second and third largest of all ten. Each gives (F₀₀,F₀₁,F₁₀) = (−g,g,g).
Use r = E[D] / E[F₁₀+F₀₁−2F₀₀] for the relative change.

| Score for position i | F₁₁ | r |
|---|---:|---:|
| −3xᵢ − 2 Σⱼ (xⱼ−xᵢ)₊ | 3g | 0 |
| xᵢ − 2(xᵢ−s)₊ | g | −.50 |
| xᵢ − 2(xᵢ−s)₊ + (t−xᵢ)₊ | 0 | −.75 |

The first score as a function of candidate value has slope twice the number
above it minus three. It peaks at the runner-up. The second reflects the maximum
around the runner-up. The third also raises every lower score to at least t.

A single exact witness works on all six models. Use prefix (5,−3,2,−2,0,4,−4,1),
ninth values −1 or 6 and tenth values 3 or 7. Evaluating the stored dyadic
weights by integer arithmetic gives D between −237 and −55 in every case.
Continuity extends each violation to a neighborhood of positive Gaussian probability.

## How typical is the effect?

Two independent panels of 16,384 iid Gaussian prefixes, with independent truncated
Gaussian draws in each slot and branch. Weight by min(H,L)², the smallest probability
of any ending, where H = Φ(−M), L = Φ(S). To predict F₁₁ compare adding both rises
(F₁₀+F₀₁−F₀₀) with averaging the single highs ((F₁₀+F₀₁)/2).

| Model | r at update 4,096 | 16,384 | 65,536 | Final | Final RMSE adding | Averaging |
|---|---:|---:|---:|---:|---:|---:|
| s0 | −.103 | −.366 | −.422 | −.478 | 16.34 | 1.68 |
| s1 | −.199 | −.377 | −.477 | −.511 | 17.47 | 2.25 |
| s2 | −.091 | −.208 | −.219 | −.478 | 22.09 | 2.14 |
| s3 | −.010 | −.503 | −.508 | −.532 | 20.89 | 2.61 |
| s4 | −.020 | −.447 | −.460 | −.491 | 15.66 | 1.88 |
| Example | | | | −.493 | 35.63 | 4.46 |

Final ratio standard errors are .00046–.00077 conditional on each model. The
prediction that s2 would be below −.50 failed. At initialization the denominator
can be tiny or negative. In the example the four final means are −5.85, 18.62,
20.58 and 19.93. With both suffix values high, neither old candidate wins the
true task. This diagnostic measures the relative treatment of two losing positions.
A separate [test of the actual choices](choices.md) also rules out all pairwise scores.

The raw output also bounds the population squared distance to any pairwise logits.
Let B be the output-centered vector difference across orientations, summed over
endings with signs (+,−,−,+). For pairwise p this is unchanged if z is replaced by
z−p. Each orientation has weight 1/2 by exchangeability. The four ending masses
are L², LH, HL and H². Weighted Cauchy–Schwarz on the eight errors gives

$$\mathbb E\|z-p\|^2 \ge
\mathbb E\left[\left(\frac{HL}{2(H+L)}\right)^2 \|B\|^2\right].$$

This expectation uses ordinary Gaussian prefixes. The sample estimate for the
example is 26.57 ± .23 standard error in squared logit units.

## Which connections stop a second promotion?

Let d be half the difference between ninth hidden states across prefix orders,
and u the difference of readout rows a and b. For each final unit, measure the
slope of ReLU between the two orders at a fixed final input. Let k be its change
from low to high at step ten. The response of F to that change is exactly

$$G = (u\odot k)^\top W_{hh}d.$$

Compute this for both ninth inputs. Their difference G₀−G₁ = −D. Split it into
the contribution of changing d at average k and changing k at average d.
The first term measures which ninth gates still transmit the old comparison.
On two new panels of 4,096 prefixes its signed share was .81, .84, .41, .86,
.73 and .90 respectively. In the example, neurons 1, 6, 7 and 8 account for .86
of the total. These are the [four comparators](circuit.md). In s2 the first
term accounts for only .057 at 65,536 steps and .337 by 131,072.

## Test the attribution with replacements

With a high ninth input replace four ninth activations with the corresponding
low-input values, then replay step ten. Report the fraction of G₀−G₁ restored,
using a ratio of weighted means. Every replacement value comes from a real
trajectory. The combined state can still be unusual. Select four units on
1,024 separate prefixes and evaluate on two new panels of 8,192.

| Selection | Example | s0 | s1 | s2 | s3 | s4 |
|---|---:|---:|---:|---:|---:|---:|
| S, largest signed ninth contributions above | .805 | .614 | .410 | .011 | .799 | .735 |
| I, final secants between ninth inputs | .632 | .614 | .765 | .848 | .799 | .744 |
| R, input weight² × readout variance over positions 0–7 | .805 | .579 | .618 | .018 | .799 | .937 |
| B, four best individual replacements | .632 | .614 | .410 | .848 | .799 | .937 |
| U, best of 1,820 subsets on development | .805 | .614 | .765 | .848 | .799 | .937 |
| E, largest standardized activation change | .641 | .614 | .410 | .853 | .736 | .776 |
| Mean of 64 random subsets | .158 | .146 | .102 | .045 | .213 | .196 |

I attributes the complete high-to-low state change to the sixteen sending units
by integrating the final gate along the straight line, separately at each order
and tenth input. It beats random by over .15 in four of six models at matched
length, missing the predicted five. Match by shortening the two changes to the
smaller joint length across both orders in units of development RMS. Uniformly
shortening the full change beats I on the example, s0 and s4.

For the example S, R and U all pick the same four comparators. The reverse edit
removes .928 of the response. Restoring the comparison this way costs 75.0
accuracy points on high-low and 41.8 on high-high. The group also carries
information needed to choose correctly when a new record arrives.
