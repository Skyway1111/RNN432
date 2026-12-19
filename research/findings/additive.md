# When training beats every sum of single-input scores

> All five 32-weight runs beat the single-input loss bound by update 1,024. Four 432-weight runs beat it by 4,096 and all five by 8,192.
> The bound is a rational certificate. Network losses are estimates on two independent Gaussian panels.

[Certificate](../../az/additive.py) · [Experiment](../../experiments/additive_loss.py) · [Bounds, losses and repeats](../../results/experiments/additive_loss.txt)

## What this rules out

Allow every logit to use an arbitrary function of every individual input, then add them,

$$z_i(x)=\sum_{j=1}^n f_{ij}(x_j).$$

There is no bound on function complexity. Scores can be position-dependent, discontinuous,
and include constants. The limit concerns the population cross-entropy in nats for the
position of the second largest of n iid continuous values. The result also applies when
a common input-dependent offset is added to all logits.

| Length | Certified minimum loss, rounded down | Update | Measured loss range across the five runs |
|---|---:|---:|---:|
| 3 | ≥ 0.9172857 | 1,024 | 0.648–0.907 |
| 10 | ≥ 1.2821246 | 2,048 | 1.345–1.449 |
| 10 | ≥ 1.2821246 | 4,096 | 1.145–1.302 |
| 10 | ≥ 1.2821246 | 8,192 | 0.736–0.999 |

The table uses the first panel. Each panel has 131,072 inputs per length, shared across
checkpoints. We report the first saved checkpoint whose mean plus four standard errors
falls below the bound on both panels. This is a descriptive sampling check. The networks
may use interactions earlier. Clearing the more permissive [seven-input cut bound](dependence.md)
takes longer because that rule can already combine inputs within each block.

## Give the scorer a pool

Draw m ≥ n iid values, sort them, then choose n distinct entries uniformly in order.
The sequence still has the original iid law. Give the scorer the whole sorted pool,
but keep the additive constraint on the sequence. Minimizing separately for each pool
can only help. The conditional task depends only on the ranks in the pool.

Average the logits over simultaneous permutations of positions and outputs. The loss
is convex in logits and the law is exchangeable, so this cannot raise the risk. Now
every position uses the same function of its own rank and a common function of each
other rank. Subtracting a common offset leaves a single score θⱼ for each pool rank j.
For a uniform n-subset S, the chance rank j is the target is

$$b_j = (m-j)\binom{j-1}{n-2}\big/\binom mn.$$

Ranks with bⱼ = 0 can be dropped from the denominator. Every S contains a possible
target. Take gⱼ = exp(θⱼ) on the remaining ranks and zero elsewhere. The finite risk is

$$R(\theta)=\mathbb E_S\log T_S - \sum_{j:b_j>0} b_j\theta_j,
\quad T_S=\sum_{j\in S}g_j.$$

The gradient is P−b with Pⱼ = E[1(j∈S)gⱼ/Tₛ]. A floating point search approximately
matches P to b. The certificate accepts any positive integer vector on the valid ranks,
regardless of how it was found.

## Bound the optimization error

Compress each adjacent gap above 48 in the sorted scores to 48. If the target is on
the low side, this helps. If on the high side, the additional loss is at most n exp(−48),
since every low term is at most exp(−48) times the target term. Thus restricting the
range to 48(m−1) costs at most n(m−1)2⁻⁶⁴.

Let R₀ be a lower bound on the candidate risk, Lⱼ lower bounds on Pⱼ, and
δ = Σⱼ max(0,bⱼ−Lⱼ). Then δ ≥ ‖P−b‖₁/2. The gradient sums to zero, so its inner
product with any displacement is at least −δ times that displacement's range.
The tangent plane at the candidate therefore gives the lower bound

$$R_0 - \delta\big[48(m-1)+\operatorname{bits}(\max g)\big] - n(m-1)2^{-64}.$$

## Positive sums with exact rounding

Put h = log(9/8), vₖ = exp(kh). For any finite set of integer k, positive t, and
c = h/(1+10⁻¹⁸),

$$c\sum_k v_k e^{-t v_k}\le 1/t.$$

To see this, apply Poisson summation to f(x) = exp(x−exp x) shifted by log t.
Its integral is 1. Shifting the Fourier contour by one imaginary unit toward decay
bounds the transform at angular frequency ω by exp(−|ω|)/cos(1). The vertical
edges vanish by exponential decay at the left and faster decay at the right. The total
nonzero-frequency contribution is bounded by
2/[cos(1)(exp(2π/h)−1)] < 10⁻¹⁸. Dropping positive terms is safe.

For integer weights Tₛ ≥ 1. Integrating the inequality from 1 to Tₛ gives the lower
sum c Σₖ [exp(−vₖ)−exp(−Tₛvₖ)] for log Tₛ. The original inequality gives Lⱼ.
Average over subsets using the degree n elementary symmetric polynomial in exp(−vₖgⱼ),
divided by the number of subsets. For Pⱼ use degree n−1 excluding j and multiply by
gⱼvₖ exp(−vₖgⱼ). All polynomials have nonnegative coefficients.

The code uses integers scaled by 2¹⁶⁰. For exp(−x) at x < 128 evaluate the alternating
series through degree 40 at x/256 by Horner's rule, then square eight times. Horner
roundoff is below two scaled units by contraction, the Taylor remainder below one
and flooring x contributes less than 1/256 before squaring. On [0,1] each square
at most doubles the error and adds one rounding unit. Padding by 1,024 units suffices.
For x ≥ 128 use [0,2⁻¹⁶⁰]. Logarithms use the positive atanh series after removing
powers of two, with a geometric remainder. All final bounds use rational arithmetic.

For m = 512, rounding the certified values down gives .917285729100 and 1.282124604611.
These are one-sided bounds. Run `python -m experiments.additive_loss` in the
[science environment](../../swarm/README.md) for the checks and smaller pools.
