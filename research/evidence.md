# Experiment index

> Find a result, its registered predictions, review and raw evidence by question. Start with the [TLDR](TLDR.md).

In a full clone, read one verdict with reviews, its report or individual entries.
[Replay at the study commit](../swarm/README.md#recover-a-study).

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
| `clock-persistence` | mixed | 1119 → 1299 | `7e2caa36` | Brief training on delay changes later behavior even as the units carrying the early signal change. |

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

## Estimating accuracy from the weights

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

## Where the follow-up tests live

Use `python -m az.swarm event` with these entries from the conductor’s `emergence` topic.

| Question | Design and results |
|---|---|
| [Which way will early weights move?](findings/formation.md) | 194, 208, 229, 273 |
| [How far can one-input clues go?](findings/utility.md) | 323, 333, 391, 409, 445, 513 |
| [Which choices require interactions?](findings/choices.md) | 478, 484, 535, 545, 561 |
| [How does gradient noise change the answer?](findings/moments.md) | 458, 459, 466, 520, 605 |
| [Can we predict the effect of smoothing?](findings/balanced.md) | 579, 606, 609, 648, 654 |
| [Which connections transmit the lesson?](findings/paths.md) | 704, 709, 735, 762, 775 |
| [Why do connections move against their first gradient?](findings/redirect.md) | 790, 803, 817, 829, 871 |
| [What can momentum predict?](findings/momentum.md) | 844, 873, 890, 943 |
| [How do units learn position?](findings/position.md) | 952, 985, 991, 1029, 1058, 1061 |
| [How does a change of batch propagate?](findings/pulse.md) | 982, 1012, 1018, 1024, 1037, 1269 |
| [Which derivative changes matter?](findings/jumps.md) | 1083, 1103, 1125 |
| [Which perturbations spread?](findings/spread.md) | 1188, 1189, 1211, 1281 |
| [When do the two gates overlap?](findings/overlap.md) | 1636, 1644, 1654 |
| [What triggers oscillations?](findings/stability.md) | 1828, 1846, 1879 |
| [Can one pulse locate an incoming signal?](findings/gate_memory.md) | 1397, 1413 |
| [Which unit becomes the receiver?](findings/assignment.md) | 1293, 1306, 1434, 1932 |
| [What changes after exchanging the outputs?](findings/readout.md) | 1617, 1901, 2065, 2033, 2082 |
| [Does the strongest edge do the most damage?](findings/assignment.md#does-the-largest-delayed-signal-deserve-special-protection) | 1764, 1823, 1896, 1945 |
| [How does one weight affect another?](findings/connections.md) | 1504, 1596, 1941, 1985, 1994, 2068 |
| [Where does training history survive?](findings/schedule.md) | 1867, 1946, 1958, 2073 |

## Archive

All original study commits are ancestors of `master`. The snapshot
`4e8ea835422a721b4fe0a033e656652cdbd575b9` holds all study trees under `runs/`.
To recover one study or the conductor’s original plans and sealed measurements,

```sh
out=$(mktemp -d)
git archive 4e8ea835422a runs/72f6010502896e30 | tar -x -C "$out"
git archive 4e8ea835422a registrations | tar -x -C "$out"
(cd "$out/registrations" && sha256sum --quiet -c SHA256SUMS && "$SCIENCE" verify.py | diff -u seals.tsv -)
```
