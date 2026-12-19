# Refining the last-leader integral

[Estimator](refine.py) · [Sweep](sweep.cpp) · [Study](study.py) · [Controls](controls.py) · [Checks](check.py) · [Results](result.txt) · [Scores](scores.csv)

From the repository root with the protocol interpreter

```python
from importlib import import_module
from az.model import load
estimate = import_module("runs.84b05bf86be40271.refine").estimate
p, charged = estimate(load("example"), 7_200_000)
```

Only the supplied three float64 weight arrays and budget enter the estimate. The tested caps are 900,000 times powers of two from 1 to 256. Run `bash runs/84b05bf86be40271/run.sh quick` to audit the saved outputs or omit `quick` to repeat the full study. Reproduction of the old control uses the pinned Git object dcfc389c82b806cca71e2a63055c2959d7f1d622.

## Rank law

Let n = ⌊budget / 900000⌋ on the tested caps. First condition every normal on X < H where Φ(−H) = ε = 0.1/(900000n). Discarded probability is at most 10ε by a union bound. This bounds the truncation error alone. Use CDF coordinates Φ(X)/(1−ε), uniform on (0,1).

Among the three largest values, k is the latest slot, and A > B at i,j are the earlier two. U is fourth. Conditional on the top three positions and U, the top values before ordering are independent above U. Hence at k the three intervals (U,B), (B,A), (A,H) have true labels j,k,i. All 240 ordered placements (i,j,k) have the same mass.

* The normalized CDF coordinate F of U has the Beta(7,4) law. In the remaining unit interval, the two ordered uniforms for B,A have three uniform-simplex spacings (v,d,1−v−d). Write d = 1−√(1−s), v = (1−d)z. Here s and z are independent uniforms. Use s = u^(4/3) to resolve close earlier leaders and weight by the Jacobian proportional to u^(1/3).
* The six values below U have descending CDFs F times the successive products of t₁^(1/6), t₂^(1/5), …, t₆. This follows by conditioning successively on the maximum of independent uniforms. Decode another uniform in radix 7,6,…,2 for the 7! placements of U and those six ranks. Every marginal, including the minimum and its tail, refines.
* A line carries the exact conditional win mass for each of the three intervals. The pair and label calibration from rank-elimination shrinks the mass of each true (largest,second) pair toward 1/90 and restores 1/10 per answer. The plain control omits it.

## Conditional computation

Collapse the first step using positive homogeneity. Before k, propagate the actual states. From k on, represent each preactivation by its value and right derivative at U plus ordered slope jumps. A new ReLU crossing contributes its absolute slope times a single outgoing column. At an inherited knot pass the jump through active gates, taking the difference of one-sided slopes at an exact zero.

Split again at both true-label switches. Any rival ahead at both endpoints wins against the target on the entire affine piece. For every rival ahead at just one endpoint, clip to the other side of its zero. Break persistent ties by lowest slot. Coalesce adjacent winning intervals before differencing normal CDFs and divide by Φ(H)−Φ(U). No gate freezing or pointwise accuracy estimates enter this calculation.

## Positive projection and convergence

Use 110 lines per level. Each level visits all 100 triples with k ≥ 6 (zero based) and a pair-balanced half of the other 20 at double weight. Alternating halves and orientations gives every ordered placement equal total mass in four levels.

Decompose n into descending powers of two. For each part, early and late placements get separate grids. With 2^r visits to one placement, use blocks of 2^min(r,⌊(r+7)/2⌋) cells. Halve the axes in order d,F,d,F,z,F,d in their uniform coordinates, then cycle **all ten** coordinates. Each block visits every product cell once. Inside the coarse bins, assign every equal-width fine bin once per column. Pooling columns gives a two-point Gauss rule in each panel, exact through degree three on each uniform marginal. Fixed permutations couple these rules. Joint high-order moments are uncontrolled.

For any permutations, block size is O(√n) and maximum cell diameter tends to zero. Thus the projected measures converge weakly to product measure in every placement. Arbitrary n adds at most a geometrically decreasing sequence of smaller parts. Even if stopped, the accumulated full blocks suffice. For this fixed architecture the number of pieces per line is bounded by a constant (each layer multiplies the count by at most 17). The setup uses less than a fixed fraction of the budget asymptotically, so the completed prefix has Ω(n) lines, with O(√n) incomplete block rows. Small dyadic parts have vanishing mass.

The ideal rule uses exact scalar quantiles and real arithmetic. For a dyadic part of length $m$ the largest cell side $h$ is $O(m^{-1/20})$. Couple each point of the continuous product law to its cell's assigned node, retaining the same integrated uniform at k. Weighting by the Jacobian g of s changes by O(h) in L¹. Indeed, for any bounded increasing function of one coordinate the integral of the difference between its upper and lower translations by h is at most twice h times its range. Apply this to g, or telescope one coordinate at a time for a function monotone separately in every coordinate, reversing decreasing axes. The weight error can be bounded first, leaving the decision-change probability under the true truncated law.

The placement can change only within h of a permutation boundary. Ignoring those O(h) cases, each input value clipped to [−R,R] is separately monotone in the magnitude coordinates. Since g is bounded, the expected total clipped displacement is O(Rh). Set R = 1 + √(2 log(1/h)). True inputs outside [1−R,R−1] have probability O(h). For 0 < δ < 1, Markov bounds the chance of a clipped displacement above δ by O(Rh/δ). Off these exceptions, the real displacement is at most δ.

Gate regions, rank orders and logit comparisons use finitely many hyperplanes. Ignore identically zero comparisons, which have fixed tie behavior. A changed decision requires the true input to be within δ of one of those hyperplanes. Unit normal projections of a standard Gaussian have bounded density, and conditioning below H costs a bounded factor. Thus the error is O(h + Rh/δ + δ). Take δ = √(Rh). The same argument applies to the pair and label masses, so calibration preserves this rate as its denominators converge to positive constants. Summing over dyadic parts, including any unfinished block and the 10ε tail bound, gives absolute error $O(n^{-1/40}(\log n)^{1/4})$. The constants can be enormous. Finite precision and the numerical inverse CDFs limit the implementation. This proves consistency only, with no theoretical edge over iid or cumulative error guarantee.

## Design and accounting

The schedule, power and treatment of lower ranks were developed using earlier evidence, including 288 archived noisy copies. [Layout selection](layout.py) chose a single index, 2152021, out of 64 using Gaussian gap and sign masses globally and by position. This step reads no network. Outer balancing is quadrature. Only the conditional deduction from the recurrent gates is credited as mechanistic.

Every call charges 24,000 setup plus 650 per line even when geometry is cached. This covers the first-state projection, placement, marginal rules, three Halley iterations for F, ten normal quantiles, powers, weight calibration and reduction. The kernel charges active matrix columns plus 16 tests per multiply, knot and interval arithmetic, and 10 per normal CDF. On exhaustion it charges the cap and renormalizes completed mass. Compilation, memory traffic and control flow are outside this arithmetic convention. Timing measures them separately. The sparse iid sensitivity grants free active-set tests and the same first-state simplification.

The staggered and Gauss controls share the entire outer rule and prefixes. They use two points per true-label interval before slot 9 (one based), five at slots 9 and 10. Staggering independently assigns finite midpoint offsets across lines per node. Three-output, frozen and terminal-only exact controls reuse the old code on the new grid, with its affine extension above H. QMC is the repository family lattice evaluated with native inference. Secant uses the existing small-budget rule. All charge overruns remain visible. The dense and doubled setup sensitivities reprice completed forecasts, so any resulting overrun invalidates that alternative as a capped method.

## Interpreting the diagnostics

[Single-factor changes](diagnose.py) use the old 230.4M grid. F,d,z replace the upper coordinates, Y replaces the fifth rank, L replaces the five remaining spacings, and P replaces the restricted lower permutations. The m/M controls replace just the minimum/maximum among the five, conditional on their four neighbors. H extends the old sweep to 8. Replacements change both resolution and coupling. Additional layouts test sensitivity to that ambiguity.

The [reverse test](coarse.py) projects the new weights and layouts onto the old finite support. Each continuous upper coordinate is mapped to an atom through its marginal CDF. For the lower spacings, map the largest spacing to the enlarged corner. Exchangeability makes every corner equally likely. The old affine placement is determined by the first two free slots.

With independent reference r on N inputs, use v = Nr(1−r)/(N−1), loss (p−r)²−v/N and iid risk v/⌊C/2880⌋. Ratios divide mean loss by mean risk at cap or individual spend. The cross check multiplies the two half-reference residuals. Intervals resample whole noisy copies within each fixed base. They omit uncertainty from changing the six bases or the design. Timing-based iid ratios assume linear scaling near each measured workload.

The [old product sum](limit.py) uses the clean example only. Each archived marginal has a fixed finite support. Uniform independent permutations converge in probability to the product of their atom frequencies. The assignment weights cancel the oversampling of small gaps. Alternating triples, orientations and double weights give 240 equiprobable placements. Each placement carries 6 × 7 × 6 × 6 upper and fifth-rank choices, 6 corners and 42 affine permutations. Sum all 91,445,760 lines using the original kernel with its affine continuation from 4. Pair calibration depends only on the three mean interval masses and placement, so it can be applied after averaging over the other coordinates. Its shrinkage vanishes at infinite depth. This computes the ideal product limit, with no dependence on a particular finite shuffle. It is a diagnostic outside the prediction budget.

The [extended panel](extension.py) goes beyond the design budgets on the first 12 copies per base and noise plus clean models. [Rerating](repeat.py) uses a separate reference on those noisy copies, repeating the full recurrent calculation without collapsing the first step. The [crossed check](cross.py) compares kernels at the same end point and on the same grid.

[Post hoc analysis](forensics.py) examines the 3.6M miss on the example after seeing the first σ = 0.002 results. Each cell is a last-leader slot and incoming rank. Its estimated joint failure mass subtracted from the empirical mass gives d. These d sum to total accuracy error e. To decompose corrected MSE, average e·d minus the empirical joint failure mass times reference accuracy divided by N−1. Contributions may be negative. The 64-layout audit and single-group swaps do not change the selected forecast.

The [direct timing stress](wall.py) remeasures the frozen estimator against twice as many fresh iid examples, four times as many cached iid examples, and a lattice given four times the cap. Compare precomputed forecasts on the common first 12 copies per base and noise. These post hoc workloads have similar warm times at high budgets on this CPU. They differ in arithmetic cost.

## Saved arrays

Rows are ordered by noise, base, then copy. Clean rows come last unless omitted. Each row in `forecast.npz` includes the weight digest, 9 × 11 pairs of predictions and charges in `study.METHODS` order, counters and forward interventions. Exact counters give completed and planned lines, dense cost, roots, pieces and merged arcs. The final five entries repeat these counters for the old rule except merged arcs. Conditional arrays use `study.COND`. The first eight copies have alternate layouts and 720-family scores. In `observed.npz`, `hist` indexes reference half, totals or hits, then slot × incoming rank. `draw` contains cumulative iid hits and `sparse` contains the sample mean and standard deviation of operation counts. The supplementary arrays are written by their namesake scripts.
