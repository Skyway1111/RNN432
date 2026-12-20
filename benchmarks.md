# Benchmarks

## Accuracy
Ratios below 1 beat independent sampling on mean squared error. Match arithmetic unless a row specifies time. The standard suite uses 32 Gaussian perturbations (σ = 0.002) of six networks and 2²⁴ float64 reference inputs per copy.

- [Held ARC comparison](research/evidence/arc.md) on perturbations of 192 new learners. The hybrid scored .258 [.246, .270] at equal arithmetic over 13 budgets. With resident grids, [weighted points](research/angles/strata.md) scored .320 [.293, .346] against fresh iid and .392 [.360, .424] against banked iid at equal CPU time. Building a grid for a single query lost. [Exploratory results](results/experiments/strata.txt)
- [Sweeping the last arrival among the leaders](research/angles/integration.md#a-faster-sweep-over-all-nine-rivals) beat warm float32 sampling at seven of nine budgets on an expanded panel. [Timing and transfer](results/experiments/rival_sweep.txt) use 192 directions per base and two noise levels.
- [Following straight gaps](research/angles/lines.md) gives [standard ratios](results/bench/line_sigma0.002.json) from .220 to .503 over nine budgets. At 230.4M the ratio is .287.
- [Checking a lead as the smaller rank gap opens](research/angles/integration.md) gives [standard ratios](results/bench/flow_sigma0.002.json) .365, .343, .287 and .196 at 0.9–7.2M. Like the [earlier gap rule](research/angles/gap.md), it loses at high budgets.
- [Refining every rank](research/angles/integration.md) beats sampling at nine budgets on the [standard suite](results/bench/refine_sigma0.002.json) and two weight noise scales. At 230.4M, the [original rank rule](research/angles/rank.md) loses on every base.

### Competing gaps with local projection

[Derivation](research/angles/race.md) · [Benchmark](results/bench/race_local_sigma0.002.json) · [Replication and controls](results/experiments/race_local.txt)

The local version estimates the average slope of each gate in three successive gap intervals.
All eight mean ratios and their pointwise 95% bootstrap intervals fall below 1 on both suites.
The replication has 48 fresh copies of each base, with 2²¹ reference inputs per copy.
Each row uses the mean charged cost on its own suite. The secant column is the benchmark control
with the gate correction removed. It still updates the active gates and integrates the winning interval.

| n | Million ops | RMSE | Sampling RMSE | MSE ratio | Fresh ratio | Fresh 95% interval | Secant ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.85 | 0.01348 | 0.01994 | 0.457 | 0.559 | 0.45–0.68 | 0.417 |
| 2 | 1.65 | 0.01060 | 0.01429 | 0.550 | 0.561 | 0.46–0.69 | 0.500 |
| 3 | 2.39 | 0.00953 | 0.01188 | 0.643 | 0.771 | 0.62–0.94 | 0.576 |
| 4 | 3.16 | 0.00759 | 0.01033 | 0.540 | 0.473 | 0.39–0.56 | 0.528 |
| 5 | 3.91 | 0.00647 | 0.00928 | 0.486 | 0.483 | 0.40–0.57 | 0.472 |
| 6 | 4.67 | 0.00625 | 0.00850 | 0.541 | 0.534 | 0.44–0.64 | 0.533 |
| 7 | 5.43 | 0.00590 | 0.00787 | 0.562 | 0.561 | 0.46–0.67 | 0.552 |
| 8 | 6.19 | 0.00559 | 0.00737 | 0.575 | 0.526 | 0.43–0.64 | 0.543 |

Individual networks can lose. On the replication s1 and s4 exceed 1 at n = 3. On earlier checkpoints
the mean ratio exceeds 1 at n = 7. At σ = 0.004 only n = 2 wins. The family lattice beats the local
ratio at n = 3 and 6–8. At n = 8 warm CPU time was 2.47 ms per model vs 1.08 ms for sampling.
On the example's 864 single-weight edits at ±0.02 the accuracy RMSE is 0.00313 and the 30 recurrent
links with the largest mean damage are all identified at n = 8.

```sh
python -m az.bench race_local --budgets 9e5,1.8e6,2.7e6,3.6e6,4.5e6,5.4e6,6.3e6,7.2e6
python -m experiments.race_local
```

### Competing gaps with two scales

[Estimator and assumptions](research/angles/race.md) · [Scores by base](results/bench/race_sigma0.002.json) · [Controls and transfer](results/experiments/race_check.txt)

The interpreter projects each gate’s response as two contenders separate. It beats sampling on ARC’s
example at all eight settings. Across the suite the first five pointwise intervals exclude parity.
The sixth straddles parity and the last two lose. Intervals resample copies within the six fixed bases
10,000 times. They exclude uncertainty from design selection and from changing the base networks.

| n | Million ops | RMSE | Sampling RMSE | MSE ratio | 95% interval | Example ratio | Fresh suite ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.79 | 0.01259 | 0.02065 | 0.372 | 0.30–0.44 | 0.396 | 0.460 |
| 2 | 1.51 | 0.01052 | 0.01492 | 0.497 | 0.41–0.59 | 0.271 | 0.481 |
| 3 | 2.22 | 0.00935 | 0.01232 | 0.576 | 0.46–0.70 | 0.193 | 0.666 |
| 4 | 2.95 | 0.00859 | 0.01069 | 0.646 | 0.52–0.78 | 0.235 | 0.780 |
| 5 | 3.70 | 0.00821 | 0.00954 | 0.740 | 0.61–0.88 | 0.249 | 0.821 |
| 6 | 4.42 | 0.00812 | 0.00873 | 0.867 | 0.72–1.03 | 0.216 | 0.819 |
| 7 | 5.15 | 0.00941 | 0.00808 | 1.357 | 1.12–1.61 | 0.262 | 1.347 |
| 8 | 5.88 | 0.00827 | 0.00757 | 1.194 | 0.97–1.44 | 0.259 | 1.330 |

- On [256 more copies of the example](results/experiments/race_example.txt) the MSE ratio is 0.339–0.488.
  At n = 8 the RMSE is 0.00400, with mean bias +0.00005 across accuracies from 0.826 to 0.946.
- The fresh suite uses 16 new copies per base and 2²² reference inputs per copy. With the same noise
  directions at σ = 0.004 the ratios at n = 1 and 2 are 0.896 and 0.813. On 120 noisy checkpoints
  (five seeds after 2²⁵, 2²⁷ and 2²⁹ sequences) they are 0.289 and 0.889. Both tests lose at n = 3–8.
- Freezing the gates gives 13 times sampling’s MSE at n = 1. The secant and family lattice controls
  beat the projected estimator in MSE ratio at n = 4–8. The lattice spends less at each setting.
  Reassigning positions in the design 12 ways gives a mean ratio of 0.629 at n = 1 and 1.573 at n = 8.
- [Conditional tests](results/experiments/race_response.txt) show that context and gate errors partly cancel.
  On the clean example n = 8 gives 0.95329 against 0.95309 measured. That single difference understates
  the error on perturbed weights.
- Warm CPU time per model at n = 1 was 0.665 ms against 0.331 ms for sampling at the same arithmetic budget.
  At n = 8 it was 2.276 vs 1.088 ms. The estimator uses NumPy and sampling uses PyTorch, one model per call.

```sh
python -m az.bench race --budgets 8e5,1.6e6,2.4e6,3.2e6,4e6,4.8e6,5.6e6,6.4e6
python -m experiments.race_check
python -m experiments.race_response
python -m experiments.race_example
```

### Tie projection

In the [extended comparison](results/experiments/tie_controls.txt)
the family lattice achieves a lower MSE ratio at all eleven budgets, each time spending fewer operations.
At n = 7, tie projection’s strongest result, the lattice scores 0.323 at 518 million ops.
Tie projection beats sampling at n = 3–12, 14 and 16. It loses at 2, 13, 15, 17–20 and 24.
The table below covers the original nine budgets.

[**Tie projection**](research/angles/tie.md) integrates over the runner-up exactly with lattice-based outer integration.

| Grid n | Million ops | RMSE | Sampling RMSE | MSE ratio | 95% interval |
|---:|---:|---:|---:|---:|---:|
| 3 | 105 | 0.001522 | 0.001788 | 0.725 | 0.59–0.86 |
| 4 | 184 | 0.001014 | 0.001352 | 0.563 | 0.43–0.72 |
| 5 | 285 | 0.000709 | 0.001086 | 0.426 | 0.35–0.51 |
| 6 | 410 | 0.000630 | 0.000906 | 0.483 | 0.37–0.61 |
| 7 | 552 | 0.000471 | 0.000781 | 0.364 | 0.29–0.44 |
| 8 | 720 | 0.000498 | 0.000684 | 0.530 | 0.43–0.63 |
| 10 | 1120 | 0.000417 | 0.000548 | 0.579 | 0.48–0.69 |
| 12 | 1608 | 0.000413 | 0.000457 | 0.815 | 0.68–0.96 |
| 16 | 2865 | 0.000328 | 0.000343 | 0.916 | 0.74–1.10 |

[Full results by base](results/bench/tie_sigma0.002.json). Each interval uses 10,000 bootstrap resamples of copies
within the six fixed bases. They are pointwise intervals conditional on the chosen rule and six bases. Every base
beats sampling separately at n = 4 through 8. At n = 16 the interval includes parity. These are arithmetic costs.
On one warm RTX 5080 run at n = 7 the suite took 6.25 s, against 1.09 s for 191,755 float64 samples per
copy in batches of 16 models. The sampling implementation parallelizes across models. The estimator runs them serially.

[Independent checks](results/experiments/tie_check.txt) use eight fresh noise draws per base and 2²⁴ inputs per
copy, or 2²⁶ inputs per clean model. Individual clean-model errors are single observations.
Noise directions are shared across σ. At σ = 0.002, replacing exact
integration with five Gauss points at similar cost loses at every grid. Removing the gradient alone has mixed effects.

| MSE ratio | n = 4 | n = 6 | n = 8 | n = 12 |
|---|---:|---:|---:|---:|
| Six clean networks | 1.074 | 0.127 | 0.615 | 2.207 |
| Fresh σ = 0.001 | 0.506 | 0.505 | 0.489 | 1.163 |
| Fresh σ = 0.002 | 0.466 | 0.486 | 0.337 | 0.827 |
| Same, no gradient | 0.488 | 0.509 | 0.787 | 0.481 |
| Same, five Gauss points | 3.123 | 8.100 | 13.723 | 33.590 |
| Fresh σ = 0.003 | 0.477 | 0.458 | 0.290 | 0.776 |

Reproduce with NumPy, SciPy and PyTorch. The first run builds the reference caches. The estimator never reads them.

```sh
python -m az.bench tie --budgets 110e6,190e6,290e6,410e6,560e6,730e6,1130e6,1620e6,2870e6
python -m experiments.tie_check
python -m experiments.tie_controls
```

[Other accuracy estimators](parked/benchmarks.md) · [Protocol](parked/README.md)

## The rare-event yardstick
Event at level c: the best other logit beats the label's by at least c·|x| (`az/rare.py`, terms in `research/notation.md`). The score is the ops an estimator needs for 10% relative RMSE over the 192 bench copies, against sampling's; its advantage is sampling's ops over its own. Any importance sampler's advantage grows with c, so progress is an edge over `ce`, the structure-blind control row, that grows with c, paired by seed salt; the advantage over sampling gives the scale. Reproduce: `python -m az.rare NAME [--suite heldout]`; full rows per budget in `results/bench/NAME_rare_SUITE.json` ([sampling, bench](results/bench/sampling_rare_bench.json), [sampling, held-out](results/bench/sampling_rare_heldout.json)).
Truth is float32 counts on 2^31 inputs per copy; the rarest copy at c = 8 has 3,544 hits, a relative error of 1.7%.

| Estimator | Reads the model's structure | c = 0 | c = 2 | c = 4 | c = 6 | c = 8 |
|---|---|---|---|---|---|---|
| truth, median probability | — | 1.3e-1 | 4.8e-3 | 3.5e-4 | 5.8e-5 | 8.8e-6 |
| sampling, analytic: ops to 10% | no | 2.3e6 | 7.3e7 | 1.0e9 | 8.4e9 | 4.8e10 |
| sampling, measured: ops to 10%; advantage | no | 2.2e6; 1.02 | 7.6e7; 0.97 | 1.2e9; 0.82 | 8.9e9; 0.95 | 4.2e10; 1.14 |
| **modes**, advantage: geometric mean over five realizations (range) | yes: the failure modes per base, as order-statistic gap proposals fitted on fresh noisy copies, each copy's orders learned in a first stage | 0.35 (0.32–0.38) | **1.64** (1.31–1.89) | **7.28** (5.99–9.21) | **34.3** (26.1–45.7) | **92.4** (74.5–107) |
| ce, the control: same, five realizations | no: Gaussian mixtures fitted to the same fresh-copy events, weights learned in a first stage | 0.22 (0.21–0.24) | 0.45 (0.39–0.48) | 1.40 (1.14–1.72) | 6.48 (4.94–7.45) | 17.2 (13.0–22.5) |

Sampling's measured advantage is 1 up to noise at every level, which confirms the harness. modes (`az/estimators/modes.py`) is importance sampling from a mixture over each base's failure modes, with exact angular densities and each copy's orders learned in a first stage ([mode-mixture](research/angles/mode-mixture.md)). Its advantage rises from 1.64 at c = 2 to 92 at c = 8, above 1 and rising in every realization. One realization's score is a draw, so its row is the geometric mean over seed salts 0 to 4, fixed before the bench run ([modes_score](results/experiments/modes_score.txt)); salt 0's per-budget rows: [held-out](results/bench/modes_rare_heldout.json), [bench](results/bench/modes_rare_bench.json). On the held-out suite, where the design was settled, it scores 1.68, 8.02, 27.8 and 57.2.
ce (`az/estimators/ce.py`) is modes with full-covariance Gaussians, the cross-entropy method's family, in place of gap proposals; its design was chosen on the held-out suite. Its advantage grows with c too, so growth alone does not show that the structure pays. Paired by realization, modes beats it by 3.7 at c = 2 and about 5 from c = 4 to 8 ([ce_score](results/experiments/ce_score.txt)). A realization's c = 8 score rests on a few copies' single heavy draws, so the expectation is scored too, from each copy's exact mismatch with each estimator's mixtures ([expected_score](results/experiments/expected_score.txt)): modes' expected edge on the bench suite is 4.25, 4.70, 4.45 and 6.97 at c = 2, 4, 6, 8, flat through c = 6 and higher at c = 8 only because ce fails on s2, which holds 70% of its expected error there. So no estimator meets the bar yet ([mode-mixture](research/angles/mode-mixture.md)).
