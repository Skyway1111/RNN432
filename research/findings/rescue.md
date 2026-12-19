# Restoring a comparison overshoots

> Restoring four comparators moves the margin in the predicted direction on 99.98% of record swaps and overshoots on 82%.
> Other neurons oppose their effect. An average edit restores more choices but misses the model's distinctive mistakes.

[Experiment](../../experiments/record_rescue.py) · [Paired results and repeat](../../results/experiments/record_rescue.txt) · [Circuit](circuit.md)

## Change which input sets the record

In R, put the largest value M at a and the second S at t, both positive. In D swap M and S.
The correct answer changes from t to a. Both sequences then see the same lower inputs.
One input after t, replace just the four [comparators](circuit.md) in D with those from R
and replay the suffix. In a blocked control, put a larger value 2M − S before a so neither M
nor S sets a record. The target change then runs in the opposite direction.

Use Gaussian magnitudes conditioned on S > 0, uniform t from 3 through 7, uniform a from 1
through t−1 and a uniform earlier position for the blocker. Indices start at zero. The position
constraint and positive S restrict the claim. With m = logit a minus logit t and P the patch,

$$Q = 1 - \frac{\sum (m_P-m_R)^2}{\sum (m_D-m_R)^2}.$$

Q = 1 recovers the original margins. Q < 0 increases squared error. The prediction required
Q above .50 on the example and .25 on s1, both beating random equal-length patches by .10.
On s1 use the span of four linear decoders for the positive excess above the current input
of the maximum, maxima omitting one or two steps back, and the second maximum. Floor each
statistic at zero before subtracting the current input. Fit on 8,192 independent
sequences in units of each neuron's root mean square activation. Clip negative patched activations.

| 16,384 swaps, seed 432403 | Example | s1 |
|---|---|---|
| Predicted direction of margin movement | 99.98% | 38.93% |
| Q, paired 95% interval | −4.92 ± 0.22 | −4.10 ± 0.23 |
| Blocked Q | 0.15 | 0.05 |
| Best four coordinates chosen on separate data | 0.83 | 0.58 |
| Full state difference shortened to the patch length | 0.51 | 0.47 |
| Random direction at the same length | −3.34 | −23.97 |

All s1 patches need clipping. Omitting it still gives Q = −3.70. This transfer rule fails.
The coordinate control maximized Q over 1,820 sets on 1,024 development swaps, selecting
{0,2,7,9} and {2,8,12,14}. The sham averages 16 Gaussian directions per row in the four-dimensional
space, reflecting components that would go negative. Reflection preserves length and may leave
the decoder span. Intervals condition on the trained networks and fitted controls.

## Where the excess goes

For the two real sequences, propagate differences through the suffix using each ReLU's
[secant](reversal.md) between the two preactivations. This gives m_R − m_D exactly as a sum
over units at the intervention step. The signed share of a group is its contribution dotted
with that difference, divided by the squared norm of the difference.

On the example, units 7, 6, 1 and 8 together contribute 2.82 ± 0.03 times the net effect.
The rest contribute −1.82, including −0.64 from unit 5. Blocking the record reduces the four's
share to 0.12. This shows cancellation between actual trajectories. A patched trajectory
can also change downstream gates, so the decomposition need not equal the effect of the patch.

## A harder control

Average unit directions on the development swaps and apply that one direction at each matched
patch's length. On a fresh 16,384 swaps (seed 607306), this restores 92.2% of changed decisions
against 88.1% for the matched edit. But among 321 changed decisions where R itself is wrong,
the average direction reproduces **zero** of R's mistakes. The matched edit reproduces 90.
Its Q remains −5.14 ± 0.23. Successful steering alone gives weak evidence for the message's content.
