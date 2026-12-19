"""Independent NumPy float64 solution. Evaluate every knot afresh and solve in probability coordinates."""

import numpy as np
from scipy.special import betaincinv, ndtri


def faces(r, u, pos):
    n = len(u)
    a = np.arange(n)
    typ = a % 3 == 2
    t = betaincinv(8.0, 3.0, u[:, 0])
    x = (1 - t) * u[:, 1] ** np.where(typ, 0.5, 1.0)
    y = np.where(typ, x, 1 - t)
    w = t * u[:, 2] ** (1 / 7)
    val = np.column_stack(
        (-ndtri(y), -ndtri(y), -ndtri(np.where(typ, 1 - t, x)), ndtri(w), ndtri(w[:, None] * u[:, 3:]))
    )
    v = np.empty_like(val)
    v[a[:, None], pos] = val
    d = r[typ.astype(int), :4].astype(float)

    def moved(k):
        m = -ndtri(x[:, None] * np.exp(-2 * k))
        s = -ndtri(y[:, None] * np.exp(-k))
        return m, s, np.where(typ[:, None], m - s, s)

    xp, xq, z = moved(d)
    mid = moved(0.5 * (d[:, 1:] + d[:, :-1]))[2]
    bend = (mid - z[:, :-1]) / (z[:, 1:] - mid)
    return np.column_stack((v, pos[:, :3], typ, np.zeros(n), xp[:, 1:], xq[:, 1:], bend))


def positions(f):
    q = f[:, 10:12].ravel().astype(int)
    p = np.where(f[:, 13].repeat(2) > 0, q[np.arange(len(q)) ^ 1], f[:, 12].repeat(2)).astype(int)
    return p, q


def knots(w, f):
    # Full independent recurrence at each endpoint, including the final frozen gate control.
    p, q = positions(f)
    i = np.arange(len(q))
    x = np.tile(f[:, None, :10].repeat(2, 0).astype(float), (1, 4, 1))
    x[i, 1:, p] = f[:, 15:18].repeat(2, 0)
    x[i, 1:, q] = f[:, 18:21].repeat(2, 0)
    a, r, o = w
    h = np.zeros((len(q) * 4, 16))
    for v in x.reshape(-1, 10).T:
        z = h @ r.T + v[:, None] * a
        h = np.maximum(z, 0.0)
    z = z.reshape(len(q), 4, 16)
    final = np.where(z[:, :1] > 0, z, 0.0) @ o.T
    return (h @ o.T).reshape(len(q), 4, 10), final, z


def solve(w, f, r):
    """All rays, including any which would be left unused by the work limit."""
    p, q = positions(f)
    i = np.arange(len(q))
    y, fixed, z = knots(w, f)
    upper = f[:, 13].repeat(2) > 0
    d = r[upper.astype(int), :4].astype(float)

    # For each pair of endpoint logits, derive the allowed interval of chord progress.
    def chord(a, b, admit):
        l = admit[:, a]
        h = admit[:, b]
        start = l - l[i, q, None]
        finish = h - h[i, q, None]
        slope = finish - start
        root = np.divide(-start, slope, out=np.zeros_like(start), where=slope != 0)
        low = np.maximum(np.where(slope < 0, root, -np.inf).max(1), 0)
        high = np.minimum(np.where(slope > 0, root, np.inf).min(1), 1)
        bad = ((slope == 0) & ((start > 0) | ((start == 0) & (np.arange(10) < q[:, None])))).any(1)
        adj = f[:, 20 + b].repeat(2).astype(float) if a + 1 == b else 1.0
        u, v = np.exp(-d[:, a]), np.exp(-d[:, b])

        def mass(t):
            k = np.sqrt(v / u) * adj * (1 - t)
            return ((k * u + t * v) / (k + t)) ** 3

        return np.where((low < high) & ~bad, mass(np.clip(low, 0, 1)) - mass(np.clip(high, 0, 1)), 0.0)

    win = y.argmax(-1) == q[:, None]
    rival = y.copy()
    rival[i, :, q] = -np.inf
    lead = y[i, :, q] - rival.max(-1)
    spread = np.ptp(y, axis=-1)
    threshold = r[upper.astype(int), 8].astype(float) * np.where(~upper & (p < q), 0.5, 1.0)
    safe = win[:, 0] & (lead[:, 0] > threshold * spread[:, 0])
    watch0 = win[:, 0] & ~safe
    follow = ~win[:, 0] & win[:, 1] & (lead[:, 1] <= float(np.float32(0.01)) * spread[:, 1])
    k1 = ~win[:, 0]
    k2 = k1 & (~win[:, 1] | follow)

    def calc(watch):
        k3 = (k2 | watch) & ~win[:, 2]
        value = (win[:, 0] & ~watch).astype(float)
        value += k1 * chord(0, 1, y) + (k1 & ~k2) * np.exp(-3 * d[:, 1])
        value += watch * chord(0, 2, y) + k2 * chord(1, 2, y)
        value += (k2 | watch) * win[:, 2] * np.exp(-3 * d[:, 2])
        value += k3 * (chord(2, 3, y) + win[:, 3] * np.exp(-3 * d[:, 3]))
        return value, np.stack((k1, k2 | watch, k3), axis=1)

    watch = watch0 | (safe & (p == 9))
    val, use = calc(watch)
    plain, baseuse = calc(watch0)
    forced = chord(0, 2, y) + chord(2, 3, y) + win[:, 3] * np.exp(-3 * d[:, 3])
    forced_fixed = (
        chord(0, 2, fixed) + chord(2, 3, fixed) + (fixed[:, 3].argmax(1) == q) * np.exp(-3 * d[:, 3])
    )
    steps = 9 - np.maximum(1, np.minimum(p, q))
    charge = 464 + 288 * steps
    cost = np.sum(use, 1) * charge
    price = 2766 + cost.reshape(-1, 2).sum(1)
    reserve = 2766 + 3 * charge.reshape(-1, 2).sum(1)
    stats = np.column_stack([win[:, 0], watch, ~upper, upper, use, steps * use.sum(1), follow])

    def limited(cap):
        setup = 2048 + 850 * len(f)
        need = setup + np.r_[0, price.cumsum()[:-1]] + reserve
        count = int(np.flatnonzero(np.r_[need > cap, True])[0])
        mask = i < 2 * count
        out = 2 * val[mask & ~upper].mean() / 3 + val[mask & upper].mean() / 3
        counters = stats[mask].sum(0)
        counters[2:4] //= 2
        return out, np.r_[setup + price[:count].sum(), counters], val[mask]

    scaled = np.divide(lead[:, 0], spread[:, 0], out=np.zeros(len(i)), where=spread[:, 0] > 0)
    sel = policies(safe, p, steps, scaled, threshold)
    baseline = 2048 + 850 * len(f) + 2766 * len(f) + np.sum(baseuse.sum(1) * charge)
    extra = 2 * sel @ charge
    assert extra.min() == extra.max()
    # Both strategies compute the same candidate lists. Two checks at each selected site.
    corrected = plain + sel * (forced - plain)
    terminal = (fixed[:, 2:].argmax(-1) != y[:, 2:].argmax(-1)).any(1)
    changed = (np.signbit(z[:, 2:]) != np.signbit(z[:, :1])).any((1, 2))
    flags = np.stack((safe, *sel, win[:, 2], win[:, 3], terminal, changed), axis=1)
    detail = np.r_[plain.mean(), corrected.mean(1), baseline, extra[0], sel[0].sum(), (sel[0] & sel[1]).sum()]
    return limited, (flags, detail, forced, forced_fixed)


def policies(safe, p, steps, lead, threshold):
    last = safe & (p == 9)

    def smallest(score):
        result = np.zeros_like(last)
        for k in range(1, 9):
            ids = np.flatnonzero(safe & (steps == k))
            order = ids[np.argsort(score[ids], kind="stable")]
            result[order[: last[ids].sum()]] = True
        return result

    return np.stack([last, smallest(lead), smallest(lead / threshold)])
