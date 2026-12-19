"""Challenge the boundary derivative with strict preferences and actual finite changes."""

import numpy as np

from challenge import STEPS, factor, focal, inputs, nets, quartet, ties
from scores import forward, stat
from study import fmt


def stats(test, w, n):
    x, (i, a, b, extra) = test
    margins, full = [], []
    for j, v in enumerate(x):
        z = forward(v, w)
        h, l = (a, b) if j % 2 == 0 else (b, a)
        margins.append(z[i, h] - z[i, l])
        pick = h if j >= 2 else l
        best = z[i, pick]
        z[i, pick] = -np.inf
        full.append(best > z.max(1))
    p, q, r, s = margins
    correct = (p < 0) & (q < 0) & (r > 0) & (s > 0)
    wrong = (p > 0) & (q > 0) & (r < 0) & (s < 0)
    # Each orientation contributes half the derivative.
    d = factor(n) * (r + s - p - q) / 2
    switch = factor(n) * ((r - p) * (p * r < 0) + (s - q) * (q * s < 0)) / 2
    return np.array([correct, np.logical_and.reduce(full), wrong, d, d * correct, switch, d - switch])


def run(n, count=131072, steps=STEPS[:5]):
    ws = nets(n, steps)
    for seed in (874000 + n, 874100 + n):
        test = quartet(n, count, seed)
        print("strict n seed N", n, seed, count)
        print(
            "s t correct_pair all_classes opposite_pair derivative d_correct d_sign_change remaining, all with SE"
        )
        mean = {t: np.zeros((7, count)) for t in steps}
        for (s, t), w in ws.items():
            obs = stats(test, w, n)
            mean[t] += obs / 5
            print(s, t, fmt(np.ravel(list(map(stat, obs)))))
        for t, obs in mean.items():
            print("avg", t, fmt(np.ravel(list(map(stat, obs)))))


def importance(n, count, seed, ws, rms, size, tail):
    """Estimate [Acc(S+size*M/rms)-Acc(S)]/size by oversampling a close challenger."""
    rng = np.random.default_rng(seed)
    s = rng.random((count, 1)) ** (1 / n)  # S[0] is largest
    u = rng.random((count, n))
    u[:, 0] = 1
    # Mixture density on w=(S[0]-S[1])/S[0].
    span = min(1.0, (3 if n == 10 else 8) * size)
    if tail:
        a = size * (1.0 if n == 3 else 0.25) / s[:, 0]
        coin = rng.random(count)
        w = a * coin / (1 + a - coin)
        density = a * (1 + a) / (a + w) ** 2
    else:
        close = rng.random(count) < 0.97
        coin = rng.random(count)
        w = np.where(close, span * coin**2, coin)
        density = 0.03 + (0.485 / np.sqrt(w * span)) * (w < span)
    u[:, 1] = 1 - w
    S = u * s
    r = (n - 2) / (n - 1)
    low = rng.random(u.shape) < r
    low[:, :2] = rng.random((count, 2)) < 0.5
    branch = np.where(low[:, :2], 2 * r, 2 * (1 - r)).prod(1)
    tokens = np.where(low, S * r, 1 - S / (n - 1))
    y = np.argpartition(tokens, -2, axis=1)[:, -2]
    gain = ((y == 1).astype(float) - (y == 0)) * (n - 1) * branch / density / size
    M = focal(inputs(tokens), rng, ws)
    rates, jumps = [], []
    for m, normalizer in zip(M, rms):
        change = (S + size * m / normalizer).argmax(1) == 1
        rates.append(stat(gain * change))
        jumps.append([(change & (w >= span)).sum(), int(change.sum()), (gain * change * (w >= span)).mean()])
    return np.array(rates), np.array(jumps)


def finite(n, count=65536, modes=(False, True)):
    t = 1024 if n == 3 else 2048
    # Fixed positive normalizers from a separate iid pilot.
    ws = list(nets(n, [t]).values())
    rng = np.random.default_rng(874190 + n)
    u = rng.random((8192, n))
    M = focal(inputs(u), rng, ws)
    rms = np.array([np.sqrt(m.var(1).mean()) for m in M])
    rng = np.random.default_rng(874210 + n)
    l, h = ties(n, count, rng)
    est = []
    for x in (l, h):
        m = focal(inputs(x), np.random.default_rng(874220 + n), ws)
        est.append(m[:, :, 0] - m[:, :, 1])
    direct = np.array([stat(v) for v in factor(n) * (est[1] - est[0]) / rms[:, None]])
    print("finite n,t N seeds", n, t, count, 874190 + n, 874210 + n, 874220 + n, 874200 + n)
    for tail, k in [(m, k) for m in modes for k in (8, 12)]:
        size = 2.0 ** (-k)
        seed = (874300 if tail else 874200) + n
        mc, jumps = importance(n, count, seed, ws, rms, size, tail)
        print(
            "importance seed",
            seed,
            "rational_tail",
            tail,
            "s step size RMS direct_tie SE importance SE diff/SE far_jumps all_jumps far_contribution",
        )
        for s in range(5):
            diff = (direct[s, 0] - mc[s, 0]) / np.hypot(direct[s, 1], mc[s, 1])
            print(s, t, fmt([size, rms[s], *direct[s], *mc[s], diff]), *jumps[s])
