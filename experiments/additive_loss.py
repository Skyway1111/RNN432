"""When is adding arbitrary functions of individual inputs provably insufficient?

Finding: research/findings/additive.md
"""
from decimal import Decimal, localcontext
from itertools import combinations
from math import log

import numpy as np
from scipy.special import logsumexp

from az import additive
from az.zoo import SEEDS, SEQS, checkpoint
from experiments.reversal import advance


def check():
    with localcontext() as ctx:
        ctx.prec = 110
        unit = 1 << 160
        for x in [0, 1, unit, 128*unit-1, 128*unit, 200*unit] + [i*unit//17 for i in range(2176)]:
            low, high = additive._exp(x)
            assert low <= (-Decimal(x+1)/unit).exp()*unit <= (-Decimal(x)/unit).exp()*unit <= high
    for n, m in [(3, 4), (3, 8), (4, 7), (10, 11)]:
        g = additive.candidate(n, m)
        sets = list(combinations(range(m), n))
        risk = sum(log(sum(g[i] for i in S))-log(g[S[-2]]) for S in sets)/len(sets)
        value, lower, _ = additive.certify(n, g)
        assert abs(float(lower)-risk) < 1e-11 and -1e-12 < risk-float(value) < 1e-7
        print("enumerated", n, m, len(sets), "candidate risk", risk, "optimum lower bound", float(value))


def estimates(size, seed, count):
    d, n = size
    x = np.random.default_rng(seed).standard_normal((count, n))
    y = x.argsort(1)[:, -2]
    cases = [checkpoint(j, t, size) for j in SEEDS for t in SEQS]
    losses = np.empty((len(cases), count))
    for i, w in enumerate(cases):
        for start in range(0, count, 4096):
            sl = slice(start, start+4096)
            h = advance(w, np.zeros((len(x[sl]), d)), x[sl])
            z = h @ w.Wo.T
            losses[i, sl] = logsumexp(z, axis=1)-z[np.arange(len(z)), y[sl]]
    return np.stack([losses.mean(1), losses.std(1, ddof=1)/np.sqrt(count)], 1).reshape(len(SEEDS), len(SEQS), 2)


def run(size, count=131072):
    d, n = size
    print("n, pool, certified loss rounded down to 12 decimal places, candidate lower, gradient L1/2 upper")
    for m in (32, 64, 128, 256, 512):
        value, risk, gap = additive.certify(n, additive.candidate(n, m))
        fixed = value*10**12//1
        print(n, m, f"{fixed//10**12}.{fixed%10**12:012d}", float(risk), float(gap), flush=True)
    limit = fixed/10**12
    print("size", size, "seeds PCG64", 806100+n, 806200+n, "N per panel", count)
    a, b = [estimates(size, root+n, count) for root in (806100, 806200)]
    print("seed sequences mean SE repeat SE")
    for j, first, second in zip(SEEDS, a, b):
        for t, r, s in zip(SEQS, first, second):
            print(j, t, *(f"{v:.6f}" for v in (*r, *s)))
        below = np.maximum(first[:, 0]+4*first[:, 1], second[:, 0]+4*second[:, 1]) < limit
        print("first both means + four SE below bound", j, next((t for t, hit in zip(SEQS, below) if hit), None))


if __name__ == "__main__":
    check()
    for size in ((4, 3), (16, 10)):
        run(size)
