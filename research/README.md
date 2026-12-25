# Research map

> Start with the [TLDR](TLDR.md), then use the [experiment index](evidence.md) to find the test behind a claim.

[Notation](notation.md) · [Prior work](prior-work.md) · [Benchmarks](../benchmarks.md) · [Parked work](../parked/README.md). Link raw outputs in `findings/` or `angles/`. Run `python -m az.check --fix` to index the opening summary and check links and sizes.

<!-- index:start -->
### Angles
| Doc | Status | Summary |
|---|---|---|
| [gap](angles/gap.md) | active | Following gate changes as two ranks separate beats sampling on six networks at four budgets. At 100M operations the approximation loses. |
| [hybrid](angles/hybrid.md) | active | Integrating late arrivals and using points for early arrivals gave 24–25% of iid error at equal arithmetic on familiar learners. |
| [integration](angles/integration.md) | active | Integrating the runner-up’s winning intervals beats warm float32 sampling at seven budgets on six familiar networks. One transfers. |
| [lines](angles/lines.md) | active | Following all nine rivals as the top two inputs separate beats random sampling at nine budgets on 192 trained networks. |
| [race](angles/race.md) | active | Local gate projections beat sampling on six networks in aggregate at all eight budgets. A secant control also wins at lower cost. |
| [rank](angles/rank.md) | active | Tracking changes in all ten scores beats independent sampling at four arithmetic budgets. A fixed rule for the other inputs limits accuracy. |
| [strata](angles/strata.md) | active | With cached grids, sharing prefixes gave 26–35% of warm float32 sampling’s MSE. Equal-mass cuts were competitive. |
| [mode-mixture](angles/mode-mixture.md) | parked | Gap proposals per base and level with exact angular densities, orders learned in a first stage: above sampling from c = 2, rising with c. |
| [tie](angles/tie.md) | parked | Exact ReLU intervals with lattice-based outer integration. The family lattice wins all eleven comparisons. |

### Findings
| Doc | Summary |
|---|---|
| [additive](findings/additive.md) | All five 32-weight runs beat the single-input loss bound by update 1,024. Four 432-weight runs beat it by 4,096 and all five by 8,192. |
| [assignment](findings/assignment.md) | Changing relative learning rates for the first 2,048 updates switched the eventual positive record detector in 111 of 128 networks. |
| [balanced](findings/balanced.md) | From initialization, a forecast matched 63.0% of choices and 70.4% of the signs of weight changes caused by smoothing at update 4,096. |
| [basins](findings/basins.md) | From initialization alone, 24 gradient calculations predicted the strict winner set after 16,384 updates in 957 of 1,024 new runs. |
| [choices](findings/choices.md) | Perfect runner-up selection needs only pairwise scores. Matching the decisions of any final 432-weight model requires at least three inputs. |
| [circuit](findings/circuit.md) | A six-neuron core (running max, increment, four phase-wheel comparators) drives ten satellites; the satellites carry the decision. |
| [clock](findings/clock.md) | The time to sustained 75% is mostly decided by update 2,048, when accuracy explains under 1% of it. |
| [connections](findings/connections.md) | In 85 of 96 new 432-weight models, training reversed a chosen connection’s response to a designed edit. Matched controls reversed it in 7. |
| [dependence](findings/dependence.md) | By warmup's end all five 432-weight runs gain from revising the two earlier leaders. Loss clears the cut limit later. |
| [errors](findings/errors.md) | Errors sit mostly near ties, yet depend on all ten inputs: low-dimensional features explain only about half of them. |
| [fate](findings/fate.md) | Open. Splits of single units decide some outcomes, but carry about 15% of the variance between networks. Nine named traits carry little. |
| [feedback](findings/feedback.md) | Removing an early gradient path changed the learned comparison in 142 of 258 predicted cases, versus 50 of 1,790 other starts. |
| [formation](findings/formation.md) | Starting at initialization, a forecast got the direction of 90.2% of the 432 weight changes right at update 1,024 and 75.0% at 4,096. |
| [gate_memory](findings/gate_memory.md) | One pulse identified the strongest input to a gate in all six models. Replaying two leaders at that gate preserved 94.3% of choices. |
| [jumps](findings/jumps.md) | In the 432-weight model, copying ten predicted ReLU derivatives cut the effect of a small batch change by 94% over updates 17–64. |
| [linearity](findings/linearity.md) | Locally linear, not low-dimensional: patterns stay diverse with the input ordering fixed, and no natural coordinates linearize margins. |
| [moments](findings/moments.md) | Changing only Adam's squared-gradient estimate reproduced 95.6% of the noisy network's choices at update 512. Changing momentum gave 75.5%. |
| [momentum](findings/momentum.md) | Without labels, Adam’s state and output feedback predicted 75.5% of recurrent directions but only 1.3% of changed answers. |
| [neurons](findings/neurons.md) | Every neuron is essential: silencing any one leaves 11–67% accuracy of 95.3%, and the 20 costliest links each cost 61–85 points cut. |
| [noise](findings/noise.md) | W_hh is the fragile matrix: N(0, 0.002²) noise costs 2–11 points of accuracy, while W_hi and W_oh shrug it off. |
| [order](findings/order.md) | At warmup, even an oracle adding constant score offsets can recover only 35–39% of the four-case failures that training later fixes. |
| [orderings](findings/orderings.md) | At typical magnitudes the example model is exactly right on 3,627,397 of 3,628,800 orderings; nearly all its error comes from magnitudes. |
| [orders](findings/orders.md) | Pairwise signals align negatively at four inputs and positively at five. Three-input signals still oppose each other at ten. |
| [overlap](findings/overlap.md) | Two boundaries and their fluctuations predicted the next 4,096 updates of all ten weights after the comparison formed. |
| [paths](findings/paths.md) | Changing the recurrent matrix’s teacher reversed the 32-weight model’s preference in 82.4% of paired trials at update 1,024. |
| [position](findings/position.md) | Training on three position groupings set the dominant frequency in 192/192 cases. Rotating a recurrent mode changed the grouping. |
| [pulse](findings/pulse.md) | After one batch changed, a forecast got 90.8% of recurrent weight directions right over the next 15 updates in the 432-weight model. |
| [readout](findings/readout.md) | A swap of two output columns creates a gradient that penalizes differences between the units. This explains much of their next 64 updates. |
| [records](findings/records.md) | In every 432-weight model the first new record promotes the old leader. A second high input adds little to its lead over the old runner-up. |
| [redirect](findings/redirect.md) | A calculation at update 4,096 predicted 84.1% of recurrent directions after a teacher switch. The initial gradient got 57.4%. |
| [rescue](findings/rescue.md) | Restoring four comparators moves the margin in the predicted direction on 99.98% of record swaps and overshoots on 82%. |
| [reversal](findings/reversal.md) | After seven inputs, adding separate prefix and suffix scores for earlier positions caps accuracy at 90.71%. ARC’s example gets 95.33%. |
| [scaling](findings/scaling.md) | A forecast picked small rescalings that switched the comparison in 156 of 244 tiny models. Equally sized nearby rescalings switched 25. |
| [schedule](findings/schedule.md) | From update 8,192 the two-gate equations predicted the final ten weights with 0.032% of the squared error of keeping them fixed. |
| [sign_memory](findings/sign_memory.md) | A three-way sign comparison needs three units at a single ordering and four at two orderings. One scalar can carry the history. |
| [sizes](findings/sizes.md) | Two tiny seeds stay at chance. The best 32-weight run changes its answer on 0.98% of reflected inputs, the best 432-weight run on 4.73%. |
| [spread](findings/spread.md) | At equal smooth response, larger predicted gradient jumps raised early separation from ordinary training by 25%. |
| [stability](findings/stability.md) | The ten-weight model can begin oscillating thousands of updates after a noise edit. Damping the predicted direction delayed it. |
| [tail](findings/tail.md) | The tail sits at ties: where inputs tie, the logits are fixed but the label is not, so one forward pass gives every label's margin. |
| [teachers](findings/teachers.md) | With disjoint labels, 432-weight runs agreed on 97.97% of weight directions at update 512. The 32-weight runs agreed on 56.05%. |
| [teaching](findings/teaching.md) | Revising the two earlier leaders accounts for 40.17 points of the 90-point gain from chance to perfect sorting at length ten. |
| [training](findings/training.md) | Several core quantities decode well at 2²⁴ sequences. Reliable reversals of earlier rankings take much longer. |
| [utility](findings/utility.md) | After 512 updates, preserving each input's label probabilities preserved 94.5% of weight directions at length ten and 72.9% at length three. |
| [variance](findings/variance.md) | In five clean zoo models, motion within a fixed label rose from 12% to 66% of the variance removed by integrating one input. |
| [veto](findings/veto.md) | When the last input is largest, some models push its score far below all competitors. This can dominate score variance. |
| [votes](findings/votes.md) | Per route the logits are exact sums of votes: each input votes for its own slot by its value, except the max, which votes against itself. |
| [whatif](findings/whatif.md) | Accuracy hangs on a few recurrent weights into the comparators and the running max: a step of 0.02 on W_hh[7,2] costs 20 points. |

### Notes
| Doc | Summary |
|---|---|
| [TLDR](TLDR.md) | We can predict how a comparison grows once it forms. Predicting the whole 432-weight circuit from initialization remains open. |
| [evidence](evidence.md) | Find a result, its registered predictions, review and raw evidence by question. Start with the [TLDR](TLDR.md). |
| [notation](notation.md) | Symbols and terms every research file uses without redefining them. |
| [prior-work](prior-work.md) | ARC reports progress on the 432-weight model and identifies the missing causal account of the correlations. |
| [registrations](registrations.md) | Use the original event numbers to find the predictions, measurements and checks behind each finding. |
<!-- index:end -->
