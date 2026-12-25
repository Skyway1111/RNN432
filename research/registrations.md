# Follow-up tests by question

> Use the original event numbers to find the predictions, measurements and checks behind each finding.

Use `python -m az.swarm event` with these entries from the [experiment index](evidence.md).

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
| [What must the last comparison overcome?](findings/training.md#why-can-the-right-comparison-still-lose) | 2190, 2191, 2193, 2194, 2197, 2200, 2202, 2225 |
| [How much transfers on ARC’s example?](angles/strata.md#what-does-this-establish-on-arcs-example) | 2123, 2124, 2129 |
| [What does exact integration add?](angles/strata.md#how-much-does-integrating-one-input-buy) | 2133, 2141, 2144, 2160, 2170 |
| [What does radial symmetry buy?](angles/rank.md#can-we-also-integrate-the-size-of-the-other-nine-inputs) | 2171, 2177, 2183, 2184, 2185, 2199 |
| [Which lower inputs cause bias?](findings/variance.md#what-can-we-discard-below-fourth-place) | 2229, 2243, 2249, 2252, 2261, 2264, 2269 |
| [Why does the scale matter?](findings/veto.md) | 2299, 2305, 2306, 2308, 2309, 2319, 2321, 2337, 2346, 2350, 2358 |
| [Which upper gaps need resolution?](findings/variance.md#which-gaps-need-resolution) | 2286, 2288, 2318 |
| [Can a constant preference explain the mistakes?](findings/order.md) | 2470, 2471, 2479, 2483 |
| [Would a higher record help?](findings/order.md#would-a-higher-record-fix-the-direction) | 2484, 2486, 2492, 2496, 2498 |
| [Do the gates have to match the prefix?](findings/order.md#do-the-gates-have-to-match-the-prefix) | 2499, 2500, 2501 |
| [When should we integrate the last leader?](angles/hybrid.md) | 2364, 2367, 2378, 2394 |
| [What do the public estimator calls cost?](../experiments/arc/README.md) | 2458, 2469 |
| [Which estimators beat sampling on new models and perturbations?](evidence/arc.md) | 2575, 2808, 2887, 2890 |
| [How much can initialization predict?](evidence/curricula.md) | 2648, 2693, 2764, 2783 |
| [Can training sets be optimized?](evidence/curricula.md#exact-extremes-for-two-inputs) | 2657, 2674, 2679, 2782, 2706, 2717, 2722, 2795 |
| [Can a decision integral beat every raw count?](evidence/symbolic.md) | 2656, 2671, 2677, 2728, 2733, 2778 |
| [Which of ten training rules teaches RNN432 fastest?](evidence/training_sets.md) | 2633, 2667, 2681, 2700, 2718, 2731, 2749, 2854 |
| [Do the chosen courses transfer to fresh continuations?](evidence/training_sets.md#does-the-chosen-course-survive-a-different-continuation) | 2865, 2870, 2873, 2888, 2889 |
| [How much does tracking the strongest rival explain?](evidence/competition.md) | 2761, 2771, 2777, 2825, 2838 |
| [When is the finish time decided?](findings/clock.md) | 2893, 2895, 2896, 2897 |
| [Which part carries the finish time?](findings/clock.md#which-part-carries-it) | 2900, 2901, 2902, 2903, 2904 |
| [Can we read the finish early?](findings/clock.md#can-we-read-it-early) | 2907, 2908, 2909, 2910, 2911 |
| [What must be kept for the fate to survive?](findings/clock.md#what-must-be-kept-for-the-fate-to-survive) | 2914, 2915, 2916 |
| [Do better networks owe it to units that switch off?](findings/fate.md#do-those-traits-cause-it) | 2919, 2920, 2921, 2922, 2929, 2931 |
| [Which traits cause later accuracy?](findings/fate.md#can-a-network-tell-us) | 2925, 2926, 2930, 2932 |
| [Do splits of single units add up to the gap?](findings/fate.md#do-such-splits-add-up-to-the-gap) | 2935, 2936, 2937, 2938, 2939, 2940, 2941, 2942 |
