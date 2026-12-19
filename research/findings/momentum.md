# What the optimizer remembers

> Without labels, Adam’s state and output feedback predicted 75.5% of recurrent directions but only 1.3% of changed answers.

[Experiment](../../experiments/momentum.py) · [Results](../../results/experiments/momentum.txt) · [Response equation](../../az/response.py)

At update 4,096, save the network and both Adam moments. Over 64 more
updates the 432-weight network changes its choice on 18.52% of inputs.
How much of that change is already predictable, and how much does the
stored momentum actually cause?

## Remove the task and keep the feedback

On each fresh batch, ask a frozen copy of the saved network for its
probabilities. Train the live network to match them. The two models
initially agree on every input, so the first gradient is exactly zero.
The stored first moment still moves the weights. That changes the
probabilities and creates a new gradient that opposes some of the move.

Use the [probability feedback matrix](redirect.md) $H$, computed from
the saved weights alone by averaging over Gaussian inputs. Let $P$ be
Adam’s diagonal multiplier from the saved second moment and $w$ the saved
weights. Start $m$ at the saved first moment, $x=0$. At update $t$ with
scheduled rate $\eta$, compute

$$m'=.9m+.1(g+Hx),\qquad
x'=x-\eta\left(Pm'/(1-.9^t)+.001(w+x)\right).$$

The copy forecast uses $g=0$. The full forecast uses the mean gradient of
the actual task at $w$, evaluated on an independent integration grid.
Both keep $P$ fixed. Actual training recomputes both moments and all
derivatives. Neither forecast sees the training batches.

| Age | Zero gradient | Train to copy | Copy forecast | Full forecast | Reset momentum |
|---:|---:|---:|---:|---:|---:|
| 512 | 87.4% | 84.1% | 86.1% | 91.3% | 98.2% |
| 1,024 | 74.5% | 89.1% | 89.8% | 91.9% | 98.8% |
| 2,048 | 58.5% | 81.8% | 83.3% | 85.4% | 97.4% |
| 4,096 | 52.3% | 73.7% | 75.5% | 75.4% | 95.9% |
| 8,192 | 50.6% | 66.9% | 69.3% | 72.9% | 94.7% |
| 16,384 | 47.2% | 56.2% | 58.6% | 63.2% | 91.2% |

Entries are agreement with ordinary training on the sign of each
recurrent change from the fork. All 256 entries, zeros worth half.
Reset keeps ordinary labels and the same batches. Zero gradient lets
the moment decay and the optimizer step without any feedback.
In the raw output N is ordinary training, Z clears the first moment
and R reverses it. D, C and B make the same three runs with the frozen
copy as teacher. V sets the gradient to zero, A adds the saved moment
to the copy gradient, and T repeats N with independent data.

At 4,096 the copy forecast gives 75.5% [74.3, 76.8]. Keeping only the
diagonal of $H$ gives 50.0%. Flipping arbitrary coordinate signs on both
sides preserves the spectrum and gives 51.7%. Uniform probabilities with
matched trace give 73.3%. Keep the ordinary weight decay and discard
momentum along directions of $\sqrt P H\sqrt P$ whose eigenvalue times
cumulative rate is at least one. This gives 74.1%. The copy
forecast leads it by 1.38 points [0.93, 1.86].

## Measure what the moment causes

Run the same batches twice, keeping or clearing just the first moment.
Compute the difference in final weights. Repeat this intervention while
training to the frozen copy. The two effects agree much better than
copy training predicts the entire ordinary trajectory.

| Parameters | Copy vs ordinary direction | Agreement between effects | Ordinary vs reset direction |
|---:|---:|---:|---:|
| 10 | 51.6% | 90.1% | 95.3% |
| 32 | 77.0% | 88.4% | 98.0% |
| 432 | 73.7% | 83.5% | 95.9% |

Here the age is 4,096. In the largest network the two effects have pooled
cosine .897 over all weights. The forecast of the first moment’s contribution
gets 82.9% of recurrent signs right. Letting momentum decay with zero
gradient gets 55.3%. Yet resetting momentum preserves 95.9% of the ordinary
directions and reversing it still preserves 92.2%. The first moment
predicts some changes that ongoing training can regenerate.

## Check individual answers

In the same 432-weight experiment, a hit requires predicting the exact
new choice when ordinary training changes its mind. Recall divides hits
by actual changes and precision divides hits by predicted changes.

| Method | Changed from fork | Recall | Precision |
|---|---:|---:|---:|
| Zero gradient | 47.23% | 23.4% | 9.2% |
| Train to copy | 0.54% | 1.4% | 47.1% |
| Copy forecast | 0.47% | 1.3% | 49.1% |
| Full forecast | 13.86% | 47.3% | 63.3% |
| Independent ordinary continuation | 17.33% | 44.9% | 48.0% |
| Reset with identical data | 18.56% | 94.7% | 94.5% |

Copy training moves the weights 13.7% as far as ordinary training in
pooled RMS. Adding the saved moment as a constant gradient raises this
to 113.0% but recovers just 12.1% of changed answers. Even given the
actual reset endpoint, adding the measured copy effect recovers only
17.0% of the choices changed by retaining momentum.

The experiment used 48 paired starts per size and two common panels of
4,096 Gaussian rows. The 20 registered checks cover signs, effect sizes
and age dependence. All passed with pointwise 95% bootstrap intervals
over starts. Choice scores are diagnostics. The experiment covers short
continuations of these checkpoints and leaves long-run selection open.
