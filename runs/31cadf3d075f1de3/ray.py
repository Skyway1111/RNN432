"""A three-unit ray makes population loss for the additive teacher unbounded below.

At each step h0 = x+, h1 = (-x)+, h2 = (-x - previous h0)+.
Then f = h1 - h2 at step 10 equals min(X+,W+) for X=x9 and W=-x10.
Set z10=-s f, other logits zero. The expected log-normalizer stays between
log(9) and log(10), while the target term adds s E[f q10]. For q=1/10+A,
conditioning on X,W gives 1/90 + p(-W) - p(X)/9. M has the same expectation.

Write c=phi(0)<2/5, H=Phi(-t), R(u)=integral_0^u 9 v^8(1-v) dv.
E f = integral_0^inf H^2 dt = 2 integral_0^inf t phi(t) H dt
    = c - 2 integral_0^inf phi(t)^2 dt = c (1-1/sqrt(2)) < (2/5)(3/10).
E[f p(-W)] <= E[X+] E[1(W>0) p(-W)] = c R(1/2).
When Phi(X)>=7/10, X>1/2 since Phi(1/2)<=1/2+c/2.
E[f|X] >= integral_0^(1/2) (1/2 - ct) dt > 1/5 there.
Consequently E[f p(X)] >= (R(1)-R(7/10))/5. These inequalities suffice.
This is a statement about the teaching loss, without an AdamW update or regularizer.
"""
from fractions import Fraction as F
from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from az.model import W, trace
import torch as th


def R(u):
    return u**9*(1-9*u/10)


def main():
    bound = F(2, 5)*(F(3, 10)/90 + R(F(1, 2))) - (F(1, 10)-R(F(7, 10)))/45
    assert bound < 0
    print(f'Population slope rigorous upper bound {bound} = {float(bound):.10f}')

    # Direct integration with E[f|X=t] and an independent layer-cake calculation.
    c = 1/sqrt(2*pi)
    def direct(t):
        u = ndtr(t)
        phi = c*exp(-t*t/2)
        return (c-phi+t*ndtr(-t))*phi*(1/90 + 9*u*(1-u)**8 - (1-u)*u**8)

    def layer(t):
        h = ndtr(-t)
        return h*(h/90 + R(h) - (.1-R(1-h))/9)

    vals = [quad(f, 0, np.inf, epsabs=1e-14, epsrel=1e-13)[0] for f in (direct, layer)]
    assert abs(vals[0]-vals[1]) < 1e-13 and max(vals) < bound
    print('Numerical population slope, direct and layer integrals', *[f'{v:.12f}' for v in vals])
    wi, wh, wo = np.zeros(16), np.zeros((16, 16)), np.zeros((10, 16))
    wi[:3] = 1, -1, -1
    wh[2, 0] = -1
    wo[9, 1:3] = -1, 1
    x = np.random.default_rng(785120).normal(size=(8192, 10))
    z = trace(W(wi, wh, wo), th.from_numpy(x))[0].numpy()
    f = np.minimum(x[:, 8], -x[:, 9]).clip(min=0)
    err = max(np.abs(z[:, 9]+f).max(), np.abs(z[:, :9]).max())
    assert err < 1e-14
    print(f'az.model.trace exact-ray check on 8192 inputs PCG64(785120) max error={err:.3g}')
    maximum = (F(8, 9))**8
    floors = [F(1, 10)-F(18, 100)*(F(1, 10)+F(10, 9)*maximum),
              F(1, 10)-F(18, 100)*(F(15, 100)+maximum)]
    assert min(floors)>0 and F(5770, 26163)<F(1, 4)
    print('Shrinking centered M/C by .18 ensures per-component minimum at least',
          *[f'{float(v):.8f}' for v in floors])


if __name__ == '__main__':
    th.set_num_threads(1)
    main()
