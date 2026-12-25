# Experiment index

> Find a result, its registered predictions, review and raw evidence by question. Start with the [TLDR](TLDR.md).

In a full clone, read one verdict with reviews, its report or individual entries. [Replay at the study commit](../swarm/README.md#recover-a-study).

```sh
python -m az.swarm init
python -m az.swarm result pulse-growth
python -m az.swarm result pulse-growth --raw | less
python -m az.swarm event 1293 1932
```

**Mixed** includes effects that missed a registered bound. Some studies share starts.
The earlier `tiny-constant` proof predates the ledger. Use event 2047 and
`git show f93454a:runs/3e77420d2a2102b2/result.txt`.

## Two inputs

| Topic | Verdict | Plan → result | Commit | Main observation |
|---|---|---:|---|---|
| `tiny-constant` | certified | review 2047 | `f93454ab` | For two failed seeds, exact inequalities certify the first answer on every input at each saved checkpoint. |
| `tiny-basins` | mixed | 36 → 116 | `1c25ac7c` | Input signs miss escapes. Accounting for the initial pressure on the readout improves prediction. |
| `tiny-gauge` | supported | 129 → 236 | `c54e6bc9` | Rescaling hidden units can change the comparison learned from identical starting logits. |
| `tiny-feedback` | supported | 185 → 301 | `fbf31e67` | Removing the gradient through the first hidden state switches many of the comparisons predicted to be vulnerable. |
| `tiny-threshold` | mixed | 313 → 479 | `cb525118` | A unit self-weight of one cancels only part of the force. The other gate sets the remaining pressure. |
| `tiny-sensitivity` | supported | 488 → 628 | `e74303c3` | Tiny perturbations redirect selected runs with a detached gradient much more often than ordinary runs. |
| `tiny-reciprocal` | mixed | 1048 → 1191 | `5bc9a8fc` | Making a weak unit switch sign often fails to give both output positions a strict win. |
| `repeat-crossing` | mixed | 1336 → 1464 | `d28aa4de` | Most first sign crossings bounce back one step later. Predict the return path too. |
| `self-bifurcation` | mixed | 1608 → 1758 | `df2aecb6` | A state-dependent root predicts which way the self-weight moves. A simple regression remains competitive. |
| `self-noise` | mixed | 642 → 753 | `4143f321` | Changing variance near a decision boundary redirects which positions can win in selected fragile runs. |
| `self-covariance` | mixed | 916 → 1042 | `7466fa8a` | Decoupling the noise on one recurrent weight changes learning even with its individual gradient law fixed. |
| `noise-moments` | mixed | 1203 → 1327 | `51af5099` | At matched covariance, a proposed extra effect of rare, synchronized examples failed to replicate. |
| `tiny-moments` | mixed | 763 → 896 | `75a225bd` | Changing how much squared-gradient history each readout retains can change the winner set. |
| `square-persistence` | mixed | 1470 → 1598 | `549a93b3` | Sustained changes in how input and output updates pair up can rescue a missing winner. |
| `center-transfer` | mixed | 1754 → 1904 | `8bf01884` | After both gates form, removing boundary noise from momentum makes the classifier much more accurate. Removing it from Adam’s scale can hurt. |
| `radial-growth` | supported | 1769 → 1908 | `b79b76dd` | Input magnitude controls pressure to widen gate overlap. A single power law works only over part of training. |
| `slope-split` | mixed | 1914 → 2043 | `6899634f` | Which unit takes more of the slope is initially sensitive to Adam’s scale estimates. Later the weights reinforce the split. |
| `teaching-search` | supported | 2657 → 2782 | `9ce5e7be` | Across [46,080 courses](evidence/curricula.md#exact-extremes-for-two-inputs) at one initialization, every order reached 90%. Times ranged from 558 to 2,632. |

## What supervision teaches

| Topic | Verdict | Plan → result | Commit | Main observation |
|---|---|---:|---|---|
| `training-forecast` | mixed | 28 → 97 | `614d4709` | Sustained sensitivity to order usually appears before robustness to shifting the inputs together. |
| `width-bridge` | mixed | 281 → 462 | `f1851992` | Holding sequence length fixed, widening the model can raise or lower sensitivity to discarded inputs. |
| `marginal-release` | mixed | 242 → 411 | `421401e2` | Early weight directions survive scrambling comparisons better than later accuracy does. |
| `rank-exchange` | mixed | 434 → 564 | `82999797` | Preserving what individual inputs teach leaves room for major label changes. A predicted reversal failed. |
| `wrong-teacher` | mixed | 473 → 608 | `b004a24f` | Disjoint teachers with matching single-input probabilities move the large model in almost the same direction at first. |
| `teacher-cross` | mixed | 621 → 786 | `75140850` | The contrast between lengths three and ten survives crossing the two widths. |
| `confidence-growth` | mixed | 405 → 640 | `0db0fffe` | Soft labels improved early accuracy even after matching update length. Calibration changes the loss comparison. |
| `order-crossover` | mixed | 799 → 936 | `4d0d66e6` | Pairwise teaching signals start agreeing at length five. Their effect on recurrence changes sign a length later. |
| `triple-teachers` | mixed | 783 → 911 | `3411fdb2` | Two teachers can match every pair of conditional probabilities and still teach different rules. |
| `third-input` | mixed | 1174 → 1314 | `77024695` | Removing only a three-input part of the label changes alignment. The normalized score effect missed its target. |
| `triple-receiver` | mixed | 951 → 1085 | `21bd2aa5` | A strong three-input signal still has to beat the third candidate. Forecasts beat a width average, but steering gains were small. |
| `cube-growth` | mixed | 1275 → 1375 | `e7821411` | The first unit to receive a signal on a small fixed task is predictable. Steering it rarely solves the task. |
| `triple-response` | mixed | 1447 → 1599 | `d9995234` | Learning turns the early and final uses of shared recurrent weights against each other under a three-input lesson. |
| `additive-certificate` | mixed | 449 → 631 | `851ae097` | A bound on the best single-input loss detects interactions before it identifies a specific algorithm. |
| `paired-ranks` | mixed | 1806 → 2058 | `e446af86` | Changing shared noise at fixed mean gradient redirects learning. A row-variance forecast is competitive. |

## Record detection and comparison

| Topic | Verdict | Plan → result | Commit | Main observation |
|---|---|---:|---|---|
| `portable-state` | refuted | 29 → 111 | `f4d95968` | Matching a proposed compressed state still gives different choices on the same continuation. |
| `memory-rank` | mixed | 127 → 269 | `d2235b91` | An exact continuous description can require nine real coordinates. The lower bound allows approximate compression. |
| `reversal-null` | mixed | 75 → 176 | `7611d369` | A sum of separate prefix and suffix scores misses required reversals under a fixed tie rule. |
| `reversal-teaching` | mixed | 112 → 395 | `6b57daa1` | Removing the last input’s comparison signal nearly abolishes reversals of earlier candidates. |
| `causal-rescue` | refuted | 30 → 64 | `93cc1fcd` | Restoring four comparator signals usually moves the margin the right way and often overshoots. |
| `record-saturation` | supported | 576 → 711 | `0131793f` | Equalizing the strength of the earlier comparison removes most of the suppression after a second record. |
| `inhibition-formation` | mixed | 868 → 1107 | `fce6711d` | New positive records selectively strengthen recurrent pathways that suppress later false responses. |
| `adjacent-credit` | mixed | 1313 → 1514 | `817e8763` | A contrast between adjacent ranks at the final step teaches self-inhibition to a record detector. |
| `output-credit` | mixed | 1915 → 2032 | `be218b1c` | Final-position feedback shifts a detector threshold. A simpler gradient explains much of the recovery after release. |
| `feedback-rebound` | mixed | 2041 → 2095 | `76a40aa4` | Withholding one comparison briefly hurts accuracy, then improves it. A simpler threshold rule reproduces the gain. |
| `pulse-growth` | mixed | 1523 → 1800 | `144c9320` | A pulse identifies the eventual receiving unit much earlier than its eventual strongest source. |
| `interaction-cubes` | mixed | 645 → 769 | `62ca015b` | Removing higher-order score terms costs more accuracy than matched rotations on four trained networks. |
| `decision-fidelity` | mixed | 923 → 1053 | `da647576` | A pairwise fit reproduces many answers but fewer than half of the network’s specific errors. |
| `gate-rhythm` | mixed | 1096 → 1265 | `1663b34f` | Different lags rely on several signals. One leading recurrent pair misses most choices after a timing edit. |
| `gate-decoder` | mixed | 2542 → 2650 | `7c9745a6` | [Two live gates per side](findings/gate_memory.md#can-we-write-the-final-decision-before-the-last-input) reproduce 99.94% of choices given the true prefix. Freezing a single mask misses 3%. |
| `clock-persistence` | mixed | 1119 → 1299 | `7e2caa36` | Brief training on delay changes later behavior even as the units carrying the early signal change. |
| `revision-clock` | mixed | 2117 → 2182 | `4a731336` | [Forecasting the last pair gain](findings/teaching.md#how-much-of-the-gain-actually-switches-a-choice) showed no advantage over a performance regression. |
| `revision-audit` | supported | 2118 → 2188 | `eac884d3` | Switching earlier leaders contributed 67–68% of net improvement. Previously choosing the same leader twice accounts for 38–39%. |
| `sharing-pressure` | mixed | 2116 → 2192 | `4d365a7b` | [Cutting earlier credit](findings/training.md#does-earlier-credit-help-the-final-decision) cost 2.08 points when last-step gradients reached the earlier copy and gained 2.58 otherwise. |
| `threshold-audit` | mixed | 2214 → 2291 | `4a5d589d` | [Amplifying order](findings/veto.md) improved the interaction alone but lost four-way decisions when all scores changed. |
| `revision-flux` | supported | 2216 → 2330 | `4b127a9b` | [One update](findings/teaching.md#what-will-the-next-update-change) brought in a previously absent winner on 10.37% of switches. |
| `revision-retention` | mixed | 2448 → 2534 | `cffbc59b` | Rotating a recurrent update at matched batch loss improved revision while lowering accuracy. The gain reversed within two more updates. |
| `momentum-reversal` | mixed | 2550 → 2634 | `b47fd7b0` | [Recurrent momentum](findings/teaching.md#what-carries-the-reversal) explained 98% of the two-step rescue in a new cohort. The lasting accuracy gain failed to replicate. |
| `gate-polytope` | supported | 2335 → 2434 | `e49b194f` | An oracle moving the gates at fixed total interaction permits 55.7% of later four-case gains. [Constant offsets](findings/order.md) miss a third of those repairs. |
| `prefix-shift` | supported | 2453 → 2558 | `2b11ada4` | A [shift chosen before the last input](findings/order.md#can-the-prefix-alone-specify-a-repair) preserving the interaction for every ending can fix at most 3.58% within the tested bounds. |
| `veto-origin` | mixed | 2439 → 2566 | `779113b0` | [Near ties](findings/veto.md#why-does-the-penalty-keep-growing) teach the gate that drives the score down on clear records. A full cut early costs accuracy. |
| `threshold-origin` | mixed | 2325 → 2426 | `2f3cbf16` | Targeting the weakest margin gained 0.71 points on quartets and lost 0.34 points on ordinary accuracy. Refreshing the target mattered. |
| `init-future` | mixed | 2648 → 2764 | `f461ff87` | The [initialization forecast](evidence/curricula.md) cut squared weight error 60% at 4,096 and 26% at 32,768. Specific late errors remained elusive. |
| `training-chooser` | mixed | 2706 → 2795 | `820d5378` | [Postponing hard examples](evidence/curricula.md#which-comparisons-to-practice) delayed learning on one pool. Advancing them did not beat random order. |
| `forecast-ensemble` | mixed | 2773 → 2877 | `23d733a4` | Two half-size forecasts did not improve [late individual decisions](evidence/curricula.md#forecast-from-initial-weights) over a common prior. |
| `extreme-inhibitor` | inconclusive | 2830 → 2882 | `064fe775` | Among 57 completed starts, 56 very negative entries carried 71% of recurrent energy. Causal testing was interrupted. |
| `gate-curriculum` | mixed | 2794 → 2879 | `68ab99cd` | [The effect of early examples](evidence/training_sets.md#where-does-the-difference-persist) survived a fresh readout and an optimizer reset on 80 starts. |
| `finish-clock` | refuted | 2893 → 2897 | `9e57642f` | The time to 75% is [mostly decided by update 2,048](findings/clock.md), earlier than predicted and before accuracy shows it. |
| `clock-transplant` | mixed | 2900 → 2904 | `7dbd5ea0` | At 2,048 the [recurrent matrix carries 64%](findings/clock.md#which-part-carries-it) of what early data decided. At step 0 only the alignment of all three matrices carries the advantage. |
| `clock-direction` | mixed | 2907 → 2911 | `79108449` | Twins of one start [reveal their later accuracy](findings/clock.md#can-we-read-it-early) in raw weights at 2,048 for two of three selected starts. No description worked across starts. |
| `birth-cause` | refuted | 2914 → 2916 | `e859cf82` | [No part of a random start](findings/clock.md#what-must-be-kept-for-the-fate-to-survive) carries its advantage. Redrawing one weight loses a fifth, and drift by 2,048 ranks the loss. |
| `referees` | refuted | 2919 → 2931 | `4dfff473` | Better networks have more units that switch off for a new maximum. [Giving one](findings/fate.md#do-those-traits-cause-it) lowers later accuracy. |
| `trait-trial` | mixed | 2925 → 2932 | `4dfff473` | Pushes of nine traits heal and barely matter. Each network has [its own direction to accuracy](findings/fate.md#can-a-network-tell-us), which the traits do not describe. |
| `unit-forks` | refuted | 2938 → 2942 | `ac862413` | [Splits of single units](findings/fate.md#do-such-splits-add-up-to-the-gap) are readable at 4,096 and causal, but carry .149 [.084, .216] of the variance between networks, against a registered half. |
| `branch-transfer` | mixed | 2786 → 2878 | `b2d92b20` | The [two-branch decoder](findings/gate_memory.md) missed 852 of 983,040 decisions, but failed on cases selected to expose discarded sign changes. |

## How individual connections change

| Topic | Verdict | Plan → result | Commit | Main observation |
|---|---|---:|---|---|
| `promotion-force` | supported | 722 → 861 | `ddde78fe` | Accounting for how the predicted logits react improves forecasts after a change in the last comparison. |
| `reversal-memory` | mixed | 652 → 859 | `1e6e77ab` | Momentum carries a previous lesson across a switch. A good first-step forecast degrades within four steps. |
| `reversal-edges` | supported | 870 → 994 | `e969dde4` | A forecast selects recurrent entries whose reversal shifts the margin as predicted, with competition from other outputs. |
| `responder-memory` | mixed | 1060 → 1160 | `465cba0d` | While selected weights stay fixed, other connections can compensate for most of the immediate effect. |
| `fast-modes` | mixed | 1002 → 1154 | `c41a8a6f` | Most momentum energy lies in rapidly corrected directions. Slower components better predict lasting motion. |
| `shock-transfer` | mixed | 1161 → 1257 | `e30b6a7b` | Reordering adjacent minibatches using a predicted direction amplifies the effect of a small perturbation. |
| `first-repair` | mixed | 1266 → 1369 | `4b898355` | Given the future examples, the first changed ReLU is predictable in double precision. Transfer to float32 is weaker. |
| `teacher-force` | mixed | 1324 → 1438 | `19284b4f` | A linear forecast after a teacher switch works for a few steps and then misses changing probabilities and gates. |
| `update-coherence` | mixed | 1610 → 1743 | `336abd1c` | Coupled updates matter even when each weight has the same possible one-step outcomes. |
| `crossing-origin` | supported | 2119 → 2180 | `4edab68a` | [Opposite threshold shifts](findings/whatif.md#which-thresholds-move-a-decision-boundary) moved slot selection 4.13 times as much as same-direction shifts. Positions predict much of the effect. |

## Estimating accuracy from the weights

[Estimator studies and controls](evidence/estimation.md) cover arithmetic, wall time, model transfer and the sources of bias and variance.

## Where the follow-up tests live

[Look up the conductor’s tests](registrations.md) by question and event number.

## Archive

All original study commits are ancestors of `master`. The snapshot
`4e8ea835422a721b4fe0a033e656652cdbd575b9` holds the initial studies under `runs/`.
`1a5296f83e429dc223bec3cfaaaeb83364aa6672` holds the five follow-ups on comparisons and variance.
`493c6850def8c378782540a48b61d068c46ee2a0` holds the next five on training updates and estimator controls.
`8468b7edfc03e94aba0c5c3a9a814845f13e6dec` holds the gate, margin and timing studies.
`08bc30f41eb241e53c1c935690eeec13911aced8` holds the native CPU comparison. `6dba32738f1f48761bdd3bedccdc5846758ad7ed` holds the rank-five and projection studies. `549f985c77e37d2f1ef21a7b77451d9cd5215faf` holds the offset covariance study. `1529af7446d83845e441ffb7842d59437e2f8b6f` holds the prefix and record interventions.
`9568592479a7efd7d7510e01ddd26906641fad32` holds the momentum and grid variance tests. `c26239fc81b2c06cf21332e8344021b763707565` holds the decoder and analytic quadrature tests.
`d8d5e840a2123b71de7ca5f36b1b64716c15dde6` holds the paired training precision tests.
`0dbe8b75322d97302121f8bb7b7d69296ce85b72` holds the forecasts, training sets and symbolic integrals. `ec048087742f0158e296c2bfd647781664623725` holds the forecast, inhibition, curriculum and margin tests.
`6dc6118d6f069d6f62f7b3b46b2615b5837d68c7` holds [competitor forecasts and validation](evidence/competition.md).
`c9bbf318549ad2ec053e4c7d842c5ebd3425f0cc` holds the [64-start training measurements](../experiments/lessons/README.md#replay).
`d8c25e75c42b07591deff47a5b448c29451d3e75` holds the [ARC comparison](evidence/arc.md) and [fresh continuations](evidence/training_sets.md#does-the-chosen-course-survive-a-different-continuation).
To recover one study or the conductor’s original plans and sealed measurements,

```sh
out=$(mktemp -d)
git archive 4e8ea835422a runs/72f6010502896e30 | tar -x -C "$out"
git archive 4e8ea835422a registrations | tar -x -C "$out"
(cd "$out/registrations" && sha256sum --quiet -c SHA256SUMS && "$SCIENCE" verify.py | diff -u seals.tsv -)
```
