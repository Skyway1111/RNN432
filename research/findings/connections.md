# How training transmits an edit between weights

> In 85 of 96 new 432-weight models, training reversed a chosen connection’s response to a designed edit. Matched controls reversed it in 7.

[Interventions](../../az/coupling.py) · [Analysis and replay](../../experiments/retention.py) ·
[Results](../../results/experiments/retention.txt) · [States and measurements](../../results/experiments/retention.npz)

## How can a weight remember an edit elsewhere?

Changing a weight changes the probabilities assigned to answers. That changes
the gradient of **every** weight that helped set those probabilities. A small
displacement can produce a delayed response in an initially untouched connection.

At update 4,096, let $J$ be the Jacobian of the logits with respect to all
weights, $p$ the current softmax and $D$ the diagonal multiplier from Adam's
bias-corrected second moment. Estimate the following expectation on 4,096
unlabeled Gaussian inputs. Hold it and $D$ fixed while propagating differences.

$$H=E[J^T(\mathrm{diag}(p)-pp^T)J]$$

$$\delta m_{t+1}=.9\delta m_t+.1 H\delta w_t,$$
$$\delta w_{t+1}=(1-.001\eta_t)\delta w_t-
\eta_t D\delta m_{t+1}/(1-.9^{t+1}).$$

Here $\eta_t$ is the actual rate at step $t$. Start at $\delta m=0$. Solving
these equations gives a matrix $T$ mapping an initial weight displacement to its
predicted value after 256 updates. A row describes how all the other weights
can influence one chosen connection. This approximation omits gate switches,
changes in $D$ and changes in the logit derivatives.

## Make the response reverse sign

Before seeing any continuations, pick a random recurrent entry $e$ and build an
edit from row $e$ of $T$. Project out the entry itself, row $e$ of $H$ and the
responses predicted by three simpler models. These use only unit rescaling,
uniform class probabilities, or a single Adam multiplier. Normalize what remains
to a unit vector $b$. The control is a random vector with the same exclusions.

For each edit train from $w+.005 b$ and $w-.005 b$ with the same future examples
and moments. Measure the difference in the target entry divided by .010. Across
96 new 432-weight models the designed response exceeds the control by .00011
after one step and .08245 [.06585, .10163] after 256. It wins in 92 of 96 pairs.

Now give **both** edits the same small negative component at the target and
renormalize. Choose its size from the forecast, capped at .2 before normalization.
A reversal means the difference between paired learners starts negative and ends
positive. The weight itself can keep the same sign throughout.

| Units × inputs | Reversed at 256 | Control | More retained at predicted high than low entry |
|---|---:|---:|---:|
| 2 × 2 | 44/96 | 24/96 | 84/96 |
| 4 × 3 | 76/96 | 22/96 | 94/96 |
| 16 × 3 | 66/96 | 12/96 | 96/96 |
| 4 × 10 | 65/96 | 40/96 | 94/96 |
| 16 × 10 | 85/96 | 7/96 | 96/96 |

All five shapes use seeds 3450000–3450095. Degenerate projections, including 15
in the smallest model, stay in the denominator. The 432-weight advantage over
the 32-weight model was .094 [−.010, .198], short of the required lower bound .08.
Intervals resample starts and are pointwise. The study met 32 of 33 registered
bounds in #1994, with multiple related measurements on each start.

**Where the effect persists.** Repeat the projected edits without the negative
component. After 16 updates set the target and its two moments to their means
across the pair. At 256 this leaves 81% [61%, 104%] of the designed advantage.
Averaging everything except that entry leaves 25% [14%, 40%]. These interventions
show that other weights and their optimizer state can carry the effect forward.
They do not isolate a unique path.

## Where the forecast breaks

Use four single-entry interventions. Edit and measure the random entry, the most
persistent or the least persistent entry by $T$'s diagonal, or edit a different
recurrent entry chosen to maximize the random entry's response. In the 432-weight
models, at 256 steps the target forecast has .0135 of the squared error of
predicting zero. It has .678 [.564, .774] of the error of using uniform class
probabilities and .150 of using a common multiplier.

- **All weights.** At 1,024 steps the target ratio is .0192 on these four edits.
  Across all 432 coordinates and eight edits it is .874.
- **Outputs.** At 256 the symmetrized KL divergence between the paired outputs
  is 15.5% of its initial value. It is still **243 times** the prediction from
  the forecast displacement and initial curvature. An independent calculation
  using directional derivatives and log probabilities confirmed this ratio.
  Success on selected coordinates gives little assurance about model behavior.

## What happens if we change the gradients instead?

**One update, same individual possibilities.** At three ages of the 128
[assignment](assignment.md) starts, give two identical copies different batches.
For each weight, choose which copy gets which of the two gradients. Each weight
and moment has the same two possible next values across the pair. The allocation
is chosen before seeing either batch. Unmodified copies disagreed on 4.85% of
fresh inputs. Random routing gave .95%, routing to reduce disagreement .398%
and a simpler near-tie method .400%. For the 45 possible pairs of disagreeing
answers, the boundary forecast's total absolute error was .261 of disagreement
versus .304 for near ties. Two allocations matched for counts by matrix gave a
ratio of .310 for disagreements involving a designated answer and 1.806 for
others. Target selectivity faded by step 64 on the two pairs followed longer
(#1504, #1512, #1596).

**Sustained steering.** The radial-growth study reassigned input magnitudes
over 64 updates to move one recurrent weight. On 84 previously studied starts
with a new continuation, 45% of the mean effect survived 64 ordinary updates,
18% survived 256 and 6% [−2%, 14%] survived 1,024. For the immediate-gradient
strategy, restricting the change to the target gave +.00753 at 1,024. Applying
it everywhere else gave −.00746. The joint effect was −.00012. The two
restrictions nearly cancel, but adding them missed the registered precision
requirement (#1941, #1985).

Run `python -m experiments.retention` to score. Use `--check 96` to reconstruct
the 480 designs and forecasts or `--replay 0` for a stock PyTorch AdamW replay
of all paired edits and resets from the first 432-weight cut.
