"""Independent dense replay. Does not call the C++ recurrence, gate solver, or scheduler."""

import numpy as np


def direct(w, x):
    h = np.zeros((len(x), 16))
    pre = []
    for v in x.T:
        pre.append(v[:, None] * w[0] + h @ w[1].T)
        h = np.maximum(pre[-1], 0.0)
    return h @ w[2].T, np.stack(pre, 1)


def masks(a, f, pre):
    idx = np.arange(10)
    high = (f[:64, 10:13, None] == idx).any(1)
    role = np.minimum(high.cumsum(1), 2) * high
    signs = pre[:64] > 0
    pattern = []
    for k in range(3):
        sub = signs[(role == k) & (idx > 0)]
        pattern.append(2 * sub.sum(0) >= len(sub))
    return np.stack(pattern + [a > 0])


def integral(u, v, q, start, end, bend, tail=False, left=0.0, right=1.0):
    """Argmax cone clipped to a line. Return interior and extrapolated mass."""
    i = np.arange(len(u))
    a = u[i, q, None] - u
    b = v[i, q, None] - v - a
    cross = np.divide(-a, b, out=np.zeros_like(a), where=b != 0)
    lo = np.maximum(np.where(b > 0, cross, -np.inf).max(1), 0.0)
    hi = np.minimum(np.where(b < 0, cross, np.inf).min(1), np.where(tail, np.inf, 1.0))
    bad = ((b == 0) & ((a < 0) | ((a == 0) & (np.arange(10) < q[:, None])))).any(1)

    def sv(t):
        z = left + (right - left) * t
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            den = z + bend * (1 - z)
            return np.where(den > 0, np.exp(-3 * (start + (end - start) * z / den)), 0.0)

    hits = np.where((lo < hi) & ~bad, sv(lo) - sv(hi), 0.0)
    return np.where(lo < 1, hits, 0.0), np.where(lo >= 1, hits, 0.0)


def replay(w, f, r, B):
    n = len(f)
    pre_y, pre_z = direct(w, f[:, :10])
    on = masks(w[0], f, pre_z)
    c = np.zeros(20, int)
    c[10] = n
    c[14] = 4096 + min(n, 64) * 400 + 2048 * on[0].sum() + 144 * on.sum()
    c[19] = (pre_z[:, 1:9] <= 0).sum()
    c[0] = 2048 + n * (2656 + 850) + c[14] - 16 * c[19]
    row = np.arange(2 * n)
    z0 = pre_z[row // 2]
    a = pre_y[row // 2]
    u = f[row // 2, 13].astype(bool)
    q = f[row // 2, 10 + row % 2].astype(int)
    other = f[row // 2, 12].astype(int)
    p = np.where(u, q[row ^ 1], other)
    third = np.where(u, other, q[row ^ 1])
    i, j = np.minimum(p, q), np.maximum(p, q)
    labels = a.argmax(1)
    win = labels == q
    lead = np.diff(np.sort(a, axis=1)[:, -2:]).ravel()
    watch = win & (lead <= np.ptp(a, axis=1) * np.where(~u & (p < q), 0.01, 0.02))
    c[1:3] = win.sum(), watch.sum()
    active = ~win | watch
    prob = win.astype(float)
    carry = np.zeros(2 * n)
    inputs = np.repeat(f[row // 2, None, :10], 4, axis=1)
    inputs[row, 1:, p] = f[row // 2, 15:18]
    inputs[row, 1:, q] = f[row // 2, 18:21]
    y, z = direct(w, inputs.reshape(-1, 10))
    y = y.reshape(2 * n, 4, 10)
    z = z.reshape(2 * n, 4, 10, 16)
    pattern = np.zeros((2 * n, 9), int)
    pattern[row, i] = np.where(i == 0, 3, np.where(i < third, 1, 2))
    valid = np.arange(9) >= i[:, None]
    rhs = on[pattern]
    left = (z0[:, :9] > 0) != rhs
    queue = []
    knots = r[u.astype(int), :4]
    for k, initial_win in [(1, False), (2, False), (2, True), (3, False), (3, True)]:
        K = 0 if initial_win and k == 2 else k - 1
        ids = np.flatnonzero(active & (win == initial_win))
        if not len(ids):
            continue
        used = ((left[ids] | ((z[ids, k, :9] > 0) != rhs[ids])) & valid[ids, :, None]).sum(2)
        inj = used.sum(1)
        lag = used @ np.arange(9, 0, -1)
        cross = (z[ids, k] > 0) != (z0[ids] > 0)
        flips = cross.sum((1, 2))
        scan = (6 * (10 - i[ids]) + 8 * flips + 40 * (flips > 0)) * (K == 0)
        cost = 16 * (20 - i[ids] - j[ids]) + 16 + (9 - i[ids]) * 36 + 340 + 10 * inj + 16 * lag + scan
        take = int((c[0] + np.cumsum(cost) - cost + 15400 <= B).sum())
        active[ids[take:]] = False
        c[3 + int(initial_win)] += len(ids) - take
        ids = ids[:take]
        if not take:
            continue
        c[0] += cost[:take].sum()
        c[4 + k] += take
        c[8] += (9 - i[ids]).sum()
        c[9] += int(initial_win) * take
        c[11:14] += inj[:take].sum(), lag[:take].sum(), (10 - j[ids]).sum()
        c[17] += scan[:take].sum()
        won = y[ids, k].argmax(1) == q[ids]
        bend = f[ids // 2, 20 + k] if K == k - 1 else np.ones(len(ids))
        mass, extra = integral(
            y[ids, K], y[ids, k], q[ids], knots[ids, K], knots[ids, k], bend, ~won & (k < 3)
        )
        carry[ids] += mass
        prob[ids] = carry[ids] + np.where(won, np.exp(-3 * knots[ids, k]), extra)
        active[ids] = ~won
        if K == 0:
            for loc in np.flatnonzero(won & (flips[:take] > 0)):
                v = ids[loc]
                t = cross[loc].any(1).argmax()
                high = cross[loc, t]
                start = z0[v, t, high]
                beta = (start / (start - z[v, k, t, high])).min()
                if 0 < beta < 1:
                    queue.append((2 if win[v] else 1 - int(u[v]), v, t, beta))
    c[18] = len(queue)
    accepted = []
    for _, v, t, beta in sorted(queue):
        work = (9 - t) * 288 + 560
        if c[0] + work <= B:
            c[0] += work
            c[15] += work
            c[16] += 1
            accepted.append((v, beta))
    if accepted:
        v, beta = np.array(accepted).T
        v = v.astype(int)
        k = 1 + win[v].astype(int)
        bend = np.where(win[v], 1.0, f[v // 2, 21])
        end = knots[v, k]
        x = inputs[v, 0] + beta[:, None] * (inputs[v, k] - inputs[v, 0])
        middle = direct(w, x)[0]
        left = integral(a[v], middle, q[v], 0, end, bend, right=beta)[0]
        right = integral(middle, y[v, k], q[v], 0, end, bend, left=beta)[0]
        prob[v] = left + right + np.exp(-3 * end)
    return prob, c
