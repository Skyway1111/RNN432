# Which competitor predicts the mistakes?

> Following the strongest wrong output explains much more than following the nearest input. The calculation still loses to sampling.

On 24 existing models with two new Gaussian weight perturbations each, we
predicted how accuracy varies with **where the leaders arrive**. This is
separate from the [prospective ARC benchmark](../../experiments/arc/README.md).
The first six models are the example and the five named zoo learners. The
other 18 are the first archived terminals from seed 2160000. Scales .002
and .004 use the same direction for each model.

## Calculation from weights

Transform each input to $-\log\Phi(-x)$. The two highest adjacent gaps are
independent exponentials of rates 1 and 2. Their minimum $D$ has rate 3.
The closer pair straddles the runner-up from above with probability 1/3
and from below with probability 2/3. In each case the excess of the larger
gap has its original rate. The Gaussian CDF at the third-largest value
has law Beta(8,3). Conditional on that value, the seven smaller arrivals are
independent normals truncated above it. All positions are equiprobable.

Turn the latter nine random quantities into independent normal scores by
quantile transforms. In each of the 720 ordered placements per side,
propagate the network at their medians for $D$ equal to 0, .07, .24, .67,
and 1.5. Differentiate the correct logit minus the strongest wrong logit
back through the actual active gates and the quantile transforms. Between
knots approximate the margin by $a+bD+sZ$, where $Z$ is standard normal,
the line joins endpoint margins and $s$ averages the two gradient norms.
Hold the final approximation constant in $D$ beyond 1.5.

For $b,s>0$, write $t=a/s$ and $q=3s/b$. Conditioning on $Z$ gives

$$P(a+bD+sZ>0)=\Phi(t)+e^{qt+q^2/2}\Phi(-t-q).$$

To integrate from a knot, shift the intercept and multiply by survival to
that knot. Subtract the shifted tail at the next knot. This is exact for
the surrogate. Gate changes, rival changes and curvature in latent inputs
can all violate the approximation.

## Independent check

Group the two orientations of the close pair together, giving 360 placements
per side. The first validation binned two independent halves of ordinary
Gaussian inputs. The second generated 512 fresh cases per **ordered**
placement directly from the gap law. Subtract reference noise with products
of errors on opposite halves. Weight within-side squared errors by squared
side probability. The baseline knows each model’s true mean for that side.

| Approximation | Variance explained, including bias | After centering each side | Whole accuracy RMSE |
|---|---:|---:|---:|
| One answer at median values | −39.9% | 13.1% | 0.0954 |
| Integrate the nearest gap only | 58.5% | 72.5% | 0.0474 |
| Add latent variation, compare only with the nearest input | −20.4% | 32.4% | 0.0899 |
| Add latent variation, track the strongest competing output | 81.9% | 86.5% | 0.0264 |

The last row’s 95% interval over model blocks is [74.1%, 87.1%] including
bias. The first validation gave 86.6% after centering. Removing the three
largest sources of variation left 81.7% after centering. Among errors, only
57.6% chose the nearer input rival, 24.9% chose the other leader, and 17.6%
chose a lower input. These percentages are for noisy models on this panel.

We also expected relative time gaps to dominate absolute positions. In the
first validation their adjusted shares were 36.6% versus 54.1%, reversing
the prediction. The order of the three leaders matters, but individual
positions capture much of the variation.

The full rule uses 7,200 forward evaluations and reverse derivatives per
model. Even ignoring derivatives, conventional iid at 7,200 inputs has
RMSE at most 0.0059. Explaining much of a conditional pattern does not
suffice to beat sampling on the whole average.

## Reproduce

From a full clone, extract the original calculations and both validation
panels. Use the [protocol environment](../../swarm/README.md#local-setup).

```sh
out=$(mktemp -d)
git archive 6dc6118d6f registrations/competition | tar -x -C "$out"
r="$out/registrations/competition"
"$SCIENCE" "$r/structure-report.py" | diff -u "$r/structure-report.txt" -
"$SCIENCE" "$r/independent.py" | diff -u "$r/independent.txt" -
```

The forecast and independent generator are in `trial.py`, `structure.py` and
`sorted.py`. See [registrations](../registrations.md) for the tests and limits.
