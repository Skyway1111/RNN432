# Where two disjoint teachers agree

> Pairwise signals align negatively at four inputs and positively at five. Three-input signals still oppose each other at ten.

[Calculation](../../experiments/teacher_orders.py) · [Exact results](../../results/experiments/teacher_orders.txt) · [Projection](../../az/orders.cpp)

## What an order measures

Represent the [runner-up N and disjoint teacher Z](teachers.md) as one-hot
vectors. Let $F$ be either vector minus the uniform distribution, or their
difference $\Delta=N-Z$. Reveal a subset $S$ of independent inputs. From
$E[F\mid X_S]$ subtract all effects already attributed to strict subsets.
Write $F_k$ for the sum of these residuals over all subsets of size $k$.
This is the Hoeffding decomposition. Different subsets are orthogonal in
expectation because integrating out any one of their own inputs gives zero.

For each order, the table gives the cosine
$E[N_k^T Z_k]/\sqrt{E\|N_k\|^2 E\|Z_k\|^2}$ and the fraction
$E\|\Delta_k\|^2/2$ of the squared label difference.

| Inputs | Pair cosine | Triple cosine | Pair fraction | Triple fraction |
|---:|---:|---:|---:|---:|
| 3 | −.667 | −.875 | .500 | .500 |
| 4 | −.271 | −.637 | .158 | .417 |
| 5 | +.077 | −.634 | .106 | .279 |
| 10 | +.442 | −.393 | .061 | .158 |

The single-input terms coincide exactly. At ten inputs orders two through
five account for 64.51% of the squared label difference. Whether the network
responds to an order depends on its derivatives. At fixed weights the difference
of cross-entropy descent directions is $\sum_k E[J^T\Delta_k]$, where $J$
is the logit Jacobian. Orthogonality between orders need not survive this map.

## Compute each posterior

Use independent uniform quantiles. With $k$ observed inputs and $L=n-k>0$
unseen, call the largest observed values $a>b>c>d$, padding missing values
with zero. For N, the observed positions have probabilities $L(1-a)a^{L-1}$
and $b^L$ for the top two, zero for the rest. Only the first term applies
at $k=1$. In each posterior, the unseen positions divide the remaining mass
equally.

For $k\ge 2$ set $u=1-a$, $s=b-u$, $h=\max(s,c)$, and

$$p=L(a-b)\mathbf{1}_{s>c}s^{L-1},\qquad g=\mathbf{1}_{c-u>d}(c-u)^L.$$

The nonzero observed entries of $E[\Delta\mid X_S]$ are

| Observed rank | Conditional difference |
|---|---|
| First | $(L-1)b^L-L(2a-1)b^{L-1}+h^L-c^L+p+g$ |
| Second | $h^L-p$ |
| Third | $-g$ |

For the third observed position to win Z, all lower observations and unseen
values must lie below $c-u$. For the second to win Z, exactly one unseen
value exceeds $b$. If it falls below $a$, the probability of the whole event
is $p$. Integrating above $a$ gives $b^L-h^L$.

For the first position start with $P(N=a)-P(a\text{ is largest})$.
Add back cases where $a$ is largest but Z picks third, then subtract cases
where $a$ is itself third and Z picks it. The add-back cases with overall
third value $c$, $b$ or an unseen value below $b$ give $g$, $p$ and
$h^L-c^L$. The remaining add-back and subtraction combine in a signed
integral $L(L-1)\int_b^a (2a-1-t)t^{L-2}\,dt$. Here $t$ is the third value
minus $u$ in the add-back, and the maximum minus $u$ in the subtraction.
Combining this with the starting term yields the first two terms of the
first row. The integral vanishes when $L=1$.

## Integrate and check

Sum each conditional second moment or cross product over $k$-subsets.
An order $j$ occurs $\binom{n-j}{k-j}$ times, so subtraction from low to
high orders recovers its power. The same triangular inversion applied to
the posterior vectors returns the individual [teaching signals](../../az/orders.py).

For the exact calculation, sort the three gaps $1-a,b-c,c$ and integrate
over their six possible orders. The smaller observations contribute a volume
factor proportional to $c^{k-3}$, or $(c-u)^{k-3}$ in the third-place event.
All terms are polynomials on each resulting simplex. Two observations need
only two gaps. The [calculation](../../experiments/teacher_orders.py) uses
rational arithmetic and checks that the powers sum to $(n-1)/n$ for each
teacher and to 2 for their difference.

For a separate check, integrate the next revealed input between every rank
and gap boundary. This must recover the preceding posterior. At ten inputs
the maximum discrepancy was $2.8\times10^{-15}$. Comparing grouped sums to
all subsets on the same 64 examples gave $3.9\times10^{-13}$ or less.
