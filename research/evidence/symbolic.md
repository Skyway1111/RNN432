# Integrating an entire decision region

> Four Gaussian inputs admit an accurate deduction from the weights. At ten inputs the unsolved part is the prefix law.

## What is being integrated?

Split the input into a prefix $Rv$ and three independent standard normals.
The unit vector $v$ is uniform and $R$ has a chi distribution with $n-3$
degrees of freedom. They are independent. The network has no biases, so the
prefix state equals $R h(v)$. Its two largest records and their positions
suffice for computing the true label after any continuation.

Normalize the vector $(R,X,Y,Z)$ to the unit sphere. Scaling preserves both
the correct label and the network decision. Write $r$ for the new first
coordinate. The joint density on the positive hemisphere is proportional
to $r^{n-4}$ from the polar Jacobian. With four inputs the only remaining
choices for $v$ are the two equally probable signs.

On each cell the current hidden state is a linear map $B$. Split on each
gate plane with normal $R_i B + a_i e_t$, where $R_i$ is the receiving row
of the recurrent matrix and $a_i$ the input gain. Retain the positive
piece. Also split where the two leading records change. For the resulting
true class $y$, intersect all margins $(O_y-O_j)B \geq 0$. Handle an
identically zero margin by first-index tie breaking. Integrate the resulting
regions, without querying representative suffixes.

For a unit pole $c$ let $u=c\cdot x$. On a sphere embedded in $m$ dimensions
the tangential divergence of $-f(u)\nabla u$ equals
$(m-1)u f(u)-(1-u^2)f'(u)$. Choose a polynomial giving the desired density
up to a bounded Chebyshev residual. The divergence theorem then reduces
each integral to lower-dimensional face moments and ultimately arc lengths.
The independent verifier clips with integer signs and bounds all arithmetic
and truncation errors with outward rounding.

## When does this win?

* **Four inputs.** For 16 new width-four models with eight edits each,
  degree 12 cost 7.89 million nominal multiply-adds on average. The largest
  absolute error bound was $5.36\times10^{-11}$. The RMS bound was
  $2.47\times10^{-11}$, versus nominal iid RMS 0.001785. These relatively
  weak models had 35–57% accuracy. Verification cost is separate.
* **A stronger finite comparison.** For 40 more edits at widths four and
  eight, any raw hit fraction using at most $M$ inputs has denominator at
  most $M$. Bound its error below by the distance from the midpoint of the
  certified interval to the nearest such rational, minus half the interval
  width. Degree 16 beat this bound for every case. Degree 22 still won when
  $M$ was multiplied by five. The allowance skips the recurrent multiply
  at the first step. Geometry costs use an operation model. The result does
  not bound arbitrary weighted, postprocessed or cheaper shared estimators.
* **Ten inputs.** On one noisy copy of each of six known models, integrating
  the radius and three arrivals left 19.4% [17.3, 21.5] of indicator variance
  between prefix directions. Multiplying by the cost ratio gave 6,460
  [5,711, 7,210] times iid MSE. Computing an exact conditional probability
  can be a very poor deal. The ten-input check uses numerical controls,
  without the end-to-end certificates available at four.

The order of the remaining seven numbers matters. Permute the five smallest
with the top two values and their positions unchanged. The true answer stays
the same for every continuation, yet in one selected pair the probability
of success moved from 0.123 to 0.880. Over 384 directions per copy this
unobserved order accounted for an estimated 32.7% [27.0, 38.4] of the
variance between directions. A prefix estimator that only keeps the sorted
values and the two leading positions cannot reproduce those conditional
differences. It could still get their average right.

## Reproduce

Use a full clone and the [protocol interpreter](../../swarm/README.md#local-setup)
with a C++17 compiler and GMP headers. Run from the repository root.
The archive includes the solver, verification code, recorded intervals
and [registered comparisons](../registrations.md).

```sh
out=$(mktemp -d)
git archive 90474428 | tar -x -C "$out"
(
    cd "$out" || exit
    r=runs/117dc29811e93a15
    bash "$r/run.sh" quick
    bash "$r/run.sh" estimate 4 "$r/learners.npy" --row 0
    bash "$r/run.sh" tables
)
```

Use `estimate 4 weights.npy` for flat row-major input, recurrent and readout
weights. For ten inputs supply `estimate 10 weights.npy --prefix` followed
by seven coordinates. Only their direction is conditioned upon. The reported
series bound alone omits floating-point error.
