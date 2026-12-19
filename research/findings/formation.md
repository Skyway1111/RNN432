# Predicting early connection changes from the task

> Starting at initialization, a forecast got the direction of 90.2% of the 432 weight changes right at update 1,024 and 75.0% at 4,096.
> At first the marginal information in each input predicts those changes even better. The full labels pull ahead later.

[Gradient and forecast](../../az/field.py) · [Experiment](../../experiments/formation.py) · [Results and intervals](../../results/experiments/formation.txt)

## What teaching signal reaches a weight?

Write Y for the one-hot position of the second largest of n independent standard Gaussians.
The input x has centered version U = x − mean(x). Let J be the logit Jacobian with respect
to the weights. Descent on cross-entropy averages Jᵀ(Y − softmax(z)). A useful experiment
is to replace only Y − 1/n by selected parts of the task, leaving the network and the
subtraction of its current prediction intact.

**One input at a time.** Given just xᵢ = v, the chance that i wins is
p(v) = (n−1)(1−Φ(v))Φ(v)ⁿ⁻². Every other position gets the same share of the remainder.
Sum the centered conditionals over all inputs to obtain

$$A_i(x)=\frac{n}{n-1}\left(p(x_i)-\frac1n\sum_j p(x_j)\right).$$

The residual B = Y − 1/n − A has conditional mean zero given any single input, by
independence. Its effect on a weight requires the corresponding derivative to combine
information from different inputs. A can contain negative entries. This is an additive
projection of the supervision. The network can still implement interactions.
A [positive target with the same single-input probabilities](utility.md) lets us
test whether those probabilities suffice to train the comparison.

**First two angular components.** Let μ,ν be the first and second raw moments of the
runner-up. Project onto Uᵢ and Qᵢ = Uᵢ² − mean(U²). Translation and permutation symmetry
exclude other terms through degree two. The Gaussian coefficients are

$$\alpha=\frac{\mu}{n-1},\qquad
\beta=\frac{n(\nu-1)}{2(n-1)(n-2)}.$$

Indeed, the expected inner products of Y with U and Q are μ and ν−1. Their expected
squared norms are n−1 and 2(n−1)(n−2)/n. For n = 2 drop Q, which vanishes.
The task depends only on the direction of x. The bias-free ReLU Jacobian is homogeneous
of degree one in x. Writing r = ‖x‖, the angular projection onto Q has coefficient
β E[r⁴]/E[r²] = β(n+2) on the sphere. To use Gaussian samples in the gradient divide
by E[r³]/E[r] = n+1. The first degree needs no correction. Thus the two-component
signal for this calculation is αU + β(n+2)Q/(n+1).

At length three μ is zero and β is negative. The median is closest to the mean, so this
quadratic already ranks it first. At length ten β is positive. A convex parabola ranks
an extreme first. Its gradient can still predict many early connection changes.

## Frozen forecasts and independent training

The [ARC recipe](sizes.md) uses batches of 1,024. We simulated its first 4,096 AdamW
updates in blocks of eight. Each block computes the mean descent on 256 new scrambled
Sobol points and their negatives, holds it fixed, advances both moments and applies
one update with the summed rate. The second moment uses the squared mean plus a
noise estimate from an unrelated uniform class, divided by 1,024 for the noise term.
Each forecast uses 1/16 of the training examples and extra derivative work per example.
This is a numerical model of early training. Its computational advantage over ordinary
simulation at equal accuracy is unestablished.

All five forecasts were frozen before training the 64 new starts per size. Each entry
is mean agreement on the **sign of the change from initialization** over all weights,
then over starts. Zero in either change earns half. The initial direction uses one grid.
The last-input control uses only the conditional on the final value.

| Weights, length | Update | Full | Two components | One input at a time | Linear | Last input | Initial direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10, 2 | 1,024 | 99.5% | 96.1% | 95.5% | 96.1% | 72.7% | 68.4% |
| 32, 3 | 1,024 | 96.8% | 90.7% | 67.2% | 48.5% | 63.0% | 63.5% |
| 432, 10 | 1,024 | 90.2% | 88.0% | 91.2% | 87.4% | 64.0% | 63.1% |
| 10, 2 | 4,096 | 97.0% | 91.9% | 91.7% | 91.9% | 76.3% | 65.0% |
| 32, 3 | 4,096 | 90.2% | 74.9% | 58.2% | 46.1% | 45.4% | 56.4% |
| 432, 10 | 4,096 | 75.0% | 67.1% | 70.2% | 60.3% | 55.2% | 56.6% |

At length ten full minus additive goes from −0.98 points (paired 95% interval −1.77 to
−0.21) to +4.84 (3.49 to 6.17). The smoother additive signal can also reduce integration
noise. The comparison alone cannot establish when training needs B. Full recurrent
directions reach 74.87% at 4,096. Restricting to **new movement from 2,048 to 4,096**
gives only 59.08% across all weights. Retraining the first 16 starts on different batches
gives 77.72% on that interval.

By update 8,192 all five archived runs beat the [loss bound for every sum of single-input scores](additive.md).

## Can this predict which inputs fail?

All rows use 4,096 common Gaussian test cases per size after 4,096 updates. Agreement on
mistakes pools wrong choices across starts. A perfect task solver agrees exactly as often
as the actual network is right. A repeat uses new training data from the same initialization.

| Weights | Actual accuracy | Forecast accuracy | Same choice | Same wrong choice given error | Additive same choice | Repeat same choice, first 16 |
|---|---:|---:|---:|---:|---:|---:|
| 10 | 92.03% | 92.41% | 99.46% | 94.24% | 88.78% | 99.91% |
| 32 | 82.87% | 77.62% | 87.57% | 76.44% | 47.12% | 97.13% |
| 432 | 48.25% | 38.75% | 47.28% | 43.82% | 25.96% | 69.60% |

The 432-weight forecast loses 9.49 accuracy points on average and does not beat the
perfect solver on overall agreement. The gain over additive is 21.32 points (19.19 to
23.41). Explaining [later reversals](dependence.md) and [individual circuit roles](training.md)
requires more than predicting early weight directions. The [two-input analysis](basins.md)
also gives a simpler forecast with no sampled training inputs.

On 64 new starts, [balancing the leading positions](balanced.md) raised
choice agreement from 48.46% to 62.95% and recent sign agreement from
58.43% to 69.01% at 4,096.

Reproduce with the [science interpreter](../../swarm/README.md) and
`python -m experiments.formation`. Seeds 644000–644063, CPU float32 training, float64
forecast and evaluation, first 16 repeated, all starts retained. Bootstrap intervals
resample starts and condition on the fixed evaluation and forecast designs.
