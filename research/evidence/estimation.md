# Estimating accuracy from the weights

> Look up equal-compute tests, controls and approximation failures by topic.

[Held ARC comparison](arc.md) · [All experiments and replay instructions](../evidence.md) · [Variance](../findings/variance.md) · [Hybrid](../angles/hybrid.md)

| Topic | Verdict | Plan → result | Commit | Main observation |
|---|---|---:|---|---|
| `gap-control` | refuted | 27 → 102 | `63583711` | An extra gate correction failed to improve on a secant approximation at the same task. |
| `winner-recheck` | mixed | 123 → 244 | `f0f2677e` | Rechecking suspicious winners fixes many errors in a selected region. A lattice sampler remains stronger overall. |
| `gate-warning` | mixed | 260 → 425 | `fd09ca98` | A gate-based warning misses too many cases. A simpler five-point secant test is competitive. |
| `rank-elimination` | supported | 1383 → 1495 | `dcfc389c` | Integrate over the latest of the top three inputs through ReLU switches and all nine rival margins. |
| `gap-budget` | supported | 1380 → 1549 | `97e73445` | Following the narrower rank gap wins at low arithmetic budgets. Approximation error dominates later. |
| `rank-refinement` | supported | 1502 → 1675 | `a6194a12` | Refining every rank beats independent sampling at nine budgets on the six familiar networks. |
| `gap-time` | supported | 1560 → 1750 | `595ba83f` | A faster gap method beats warm float64 sampling at four budgets on every base. Precision and setup matter. |
| `strong-sampling` | mixed | 1683 → 1809 | `0aeafc66` | Rank refinement transfers to 192 ordinary models. Individual wins can reverse with budget. |
| `gap-bias` | mixed | 1814 → 1951 | `bcc1c82d` | Straight gaps reduce high-budget bias. The pooled arithmetic advantage does not guarantee a wall-time win. |
| `triangle-area` | supported | 1756 → 1974 | `3f841d90` | Integrating over two moving inputs helps near ties. Much of the low-budget gain on six bases is a mean offset. |
| `closing-rivals` | supported | 1960 → 2086 | `73f14dd2` | Tracking every rival beats warm float32 sampling at seven budgets on six known networks. One budget transfers to 192 new networks at both noise levels. |
| `centerline-transfer` | mixed | 1980 → 2100 | `6dcac19d` | Live integration lost on time. Sharing prefixes beat warm float32 iid at all four budgets on three cohorts. Equal-mass cuts stayed competitive. |
| `conditional-payoff` | supported | 2121 → 2168 | `853d9295` | [Variation at fixed label](../findings/variance.md) rose from 12% to 66% of variance removed by averaging the last of the three leaders. |
| `arc-starts` | mixed | 2213 → 2311 | `d6107e3f` | Prepared 192 unselected ordinary starts and 48 with a changed warmup. Some local optimizer checks missed an absolute tolerance. |
| `stock-drift` | mixed | 2574 → 2698 | `f1a333b8` | Adam moments matched for identical gradients in 128 checks. Rounding changes ReLU derivatives. After 16,384 updates stock and grouped training differed on 10.73% of choices across 16 starts. |
| `arc-audit` | supported | 2215 → 2322 | `e212b183` | An independent solver confirmed interval endpoints. A [hybrid](../angles/hybrid.md) improved on intervals at equal arithmetic on familiar learners. |
| `stochastic-shadow` | mixed | 2217 → 2323 | `4441b4c8` | Projecting individual input effects can beat sampling conditional on three values. Integrating over those values erased the gain. |
| `arc-cost` | supported | 2295 → 2410 | `e98d0172` | In the time used by the rival sweep at 115.2M operations, fresh and banked sampling processed 100,832 and 126,944 inputs. Arithmetic alone grants 40,000. |
| `arc-fast` | mixed | 2417 → 2538 | `32557d07` | The [accelerated hybrid](../angles/hybrid.md#what-wins-on-a-cpu) beat warm fresh sampling, tied the precomputed bank within uncertainty and lost to more shared points. |
| `fourth-threat` | supported | 2339 → 2427 | `5d7bddf3` | After compressing ranks below fourth, removing the fifth output accounted for 81–91% of the net bias. The fifth margin carried only 9–14% of gross switches. |
| `shadow-pairs` | supported | 2340 → 2445 | `8ee6c025` | Analytic pair projections reduced conditional MSE by 64–65%. The refined whole-model product still cost 118–140 times iid risk on 24 development copies. |
| `projection-nodes` | mixed | 2568 → 2685 | `97df273a` | Refining both upper gaps cut quadrature MSE 97% on 18 copies. State projection error barely changed. The best rule still had 58 times the MSE of equal-cost iid. |
| `latin-payoff` | mixed | 2443 → 2545 | `76450121` | Stratifying offsets retained 84% of within-cell variance on five final zoo models. The theoretical minimum at fixed groupings was 81%. |
| `arc-grid-risk` | mixed | 2544 → 2642 | `4255a803` | Measured response profiles predicted pooled variance within 1.6% for four grids. Upper coordinates carried 93% of the leading reduction. |
| `symbolic-suffix` | supported | 2656 → 2778 | `90474428` | [Integrating the entire decision region](symbolic.md) beat unweighted counts on 40 four-input edits. At ten inputs the remaining prefix cost overwhelmed the gain. |
| `adjoint-probit` | mixed | 2708 → 2826 | `b3cc5d38` | A local Gaussian margin explained only 10–15% of success variance at fixed leaders. A paired correction still cost 3.9 times iid risk at matched arithmetic. |
| `margin-backward` | mixed | 2810 → 2881 | `d172cce9` | Keeping two directions beat six by 2.96 times, but an earlier piecewise approximation was more accurate and sampling was cheaper. |

[Conditional predictions for each placement](competition.md) test which rival matters.
