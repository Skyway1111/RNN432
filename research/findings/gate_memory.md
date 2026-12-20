# Which connection carries the maximum?

> One pulse identified the strongest input to a gate in all six models. Replaying two leaders at that gate preserved 94.3% of choices.

[Weights to thresholds](../../az/impulse.py) · [Experiment](../../experiments/gate_memory.py) · [Counts and controls](../../results/experiments/gate_memory.txt)

## What one gate remembers

For input weights $a$, recurrence $R$ and state $h$ just before the
next input, unit $c$ computes $[a_c(x-T_c)]_+$ with
$T_c=-R_c h/a_c$. The sign of $a_c$ determines which side opens.
Give the network one input of 1 followed by zeros. Define

$$u_0=[a]_+,\qquad u_{i+1}=[Ru_i]_+,\qquad
  \gamma_c(i)=-R_c u_i/a_c.$$

This is the [impulse response](votes.md) read at the next gate. By
homogeneity, a lone positive input of size $M$ followed by $i$ zeros
gives exactly $T_c=M\gamma_c(i)$. This curve also gives the limiting
ratio $T_c/M$ as $M$ grows with all other inputs fixed. Divide the
whole sequence by $M$ and use continuity.

Choose the nonzero-input unit with least mean squared deviation of
$\gamma$ from 1 over delays 0 through 8. This needs only the weights
and respects permutations and positive neuron rescalings when the
minimum is unique. In an arbitrary prefix let $M\ge S$ be its
two largest positives, padding with zeros. Predict

$$\widehat T_c=S+\gamma_c(i)(M-S),$$

where $i$ counts intervening inputs since $M$. When $M=S$ this
assumes the gate uses their common value. Substitute the prediction
for **all 16 incoming recurrent connections to this one unit at every
step**. Its outgoing effects and the remaining network run normally.

| Model | Unit | Using M | Pulse | Two inputs | Pulse on errors | Two inputs on errors |
|---|---:|---:|---:|---:|---:|---:|
| Example | 4 | .9632 | .9873 | .9950 | .8930 | .9557 |
| s0 | 5 | .6977 | .8339 | .8751 | .6624 | .6920 |
| s1 | 10 | .9270 | .9629 | .9772 | .8559 | .9078 |
| s2 | 15 | .9829 | .9880 | .9928 | .8647 | .9080 |
| s3 | 1 | .1918 | .5910 | .8775 | .4407 | .5408 |
| s4 | 12 | .6692 | .9175 | .9411 | .7596 | .8080 |

Entries measure agreement with the original network, including the
same wrong class in the last two columns. Neurons start at zero.
The two-input control replays the prefix with only $M,S$ in their
original places and all other inputs zero, then takes its threshold.
It needs extra recurrent computation. It won on every network.

Pooled agreement was .8801 for the pulse, .7386 for the maximum,
.7516 for the average pulse coefficient, .7809 for even and odd
averages and .7137 after shifting coefficients by one delay. Fitting
two coefficients per delay on $S,M-S$ by least squares on 16,384
other inputs gave .9387. Two inputs gave .9431. Replacing every unit
with pulse RMS deviation below .8 at once left only .483 agreement
on the example. One accurate substitution does not license several.

## Where the change arrives

Condition on the positions and values of all but the largest of
the first nine inputs, and its position. The maximum's Gaussian
upper-tail probability is uniform from zero to the raw runner-up's
upper-tail probability. Reflect it in that interval to change just
the maximum while preserving the input distribution.

Use the resulting prefix to supply just one incoming message to
gate $c$ at step ten. Compare the actual and predicted changes

$$\Delta T_{c\leftarrow j}=-R_{cj}\Delta h_j/a_c,\qquad
  \widehat{\Delta T}_{c\leftarrow j}=-R_{cj} u_{ij}\Delta M/a_c.$$

Here $\Delta M$ uses the positive part. Rank sources by the mean
squared coefficient over the nine delays. The top prediction
matched the largest observed mean squared threshold movement in
all six cases. Raw weight magnitude got one. Two exploratory rules
also got six, weighting magnitude by the sender's standard deviation
on calibration inputs or by its mean activation after the pulse.

Apply the predicted shift to the original threshold, recompute that
activation and update logits through its output column. F1 counts
twice the number of correctly predicted changes to the exact new
class divided by the sum of predicted and actual changes.

| Model | Strongest edge | Changes | Pulse F1 | Delay average F1 |
|---|---:|---:|---:|---:|
| Example | 2 → 4 | 4,720 | .986 | .796 |
| s0 | 1 → 5 | 13,866 | .943 | .778 |
| s1 | 7 → 10 | 9,164 | .974 | .845 |
| s2 | 14 → 15 | 5,309 | .985 | .747 |
| s3 | 8 → 1 | 66,781 | .990 | .815 |
| s4 | 13 → 12 | 10,158 | .948 | .807 |

In the example, s1 and s2 pooled, the self-connection carries 77.9
times the RMS change of all other inputs combined immediately after
a new maximum. With two or more intervening inputs the others carry
52.9 times as much as the self-connection. In s4 the 15 → 12 and
12 → 15 connections change the answer 4.12 and 1.78 times as often
as the respective self-connections.

Changing the **whole incoming drive to c alone** gave 120,280
answer changes, including 64,727 on s3. The rule predicted 123,354
and matched 116,071, F1 .953 [.952, .954]. Using $\Delta M$ alone
gave .850, the fitted rule .964. Even using predicted thresholds
for both ends of the activation difference gave .938 from the
original logits. Applying the single-gate prediction to the actual
full prefix change gave only .274. A mixed hidden state can be
unreachable, and the other gates often counteract the edit.

## Evidence

Run `python -m experiments.gate_memory` in the [science environment](../../swarm/README.md).
All six networks were known before this test. Float64 on 32 common
blocks of 4,096 fresh Gaussian inputs, PCG64 882500–882531, calibration
882532. Intervals use 20,000 paired block draws with seed 882533 and
condition on those fixed networks. Of 35 pointwise predictions, 34
passed. Pulse disagreement was **2.108 times** the two-input control,
missing the predicted ratio below .90. Source ranking controls and
the strongest edge's delay-average comparison were exploratory.

## Can we write the final decision before the last input?

Yes, given the true state after nine inputs. In [gate-decoder](../evidence.md)
we used that state to compute each last gate’s threshold and converted it to
a Gaussian percentile $v_i$. Try splitting the unit interval at each $v_i$.
Inside either side $[l,h]$, freezing gate $i$ at the side’s median gives the
wrong activation flag on mass $d_i=\max(0,\min(v_i-l,h-v_i))$. Keep the two
largest $d_i$ on each side live and pick the split with the smallest sum of
dropped masses. Each score now needs one line plus two ReLU terms per side.

The sum counts simultaneous mistakes more than once. Each mismatch starts
at one end of its side, so the union needs only the largest length from
each end. This predicted an incorrect flag on **0.518%** of inputs. We saw
0.517%. Only 1,425 of 2,490,368 decisions changed. On the first panel the
two cohorts retained 99.80% and 99.76% of the network’s particular wrong
answers. Changing how near-tied split costs were summed gave 1,426 misses.

With a single mask at zero, even three live gates missed 3.1% of decisions.
Splitting at the pulse gate and keeping the same two live identities on
both sides missed 0.64%. Changing the frozen mask explains most of the gain.
These exploratory tests reuse 304 known learners. Choosing the split costs
extra and still needs the first nine inputs. Recovering their distribution
from the weights remains the obstacle to predicting accuracy.
