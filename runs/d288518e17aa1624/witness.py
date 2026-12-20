"""Integer certificates excluding even additive scores within a fixed selector branch."""
import hashlib
import sys
from fractions import Fraction

import numpy as np

from az import model, zoo
from decoder import ROOT, models, network, pulse, rng, state

BANDS = ("H", "M", "L")
FILE = ROOT / "witness.txt"


def exact(w, x, j):
    # All weights are stored dyadics. Carry integer hidden states in units b^(-time).
    logits, denom = model.integer_logits(w, x)
    b = max(float(q).as_integer_ratio()[1] for p in w for q in p.flat)
    a, r, _ = [(p * b).astype(np.int64).astype(object) for p in w]
    h = a.clip(min=0)
    cost = [Fraction(0) for _ in a]
    for t in range(1, x.shape[1]):
        d = r @ h
        for k, g in enumerate(a):
            if g:
                cost[k] += (Fraction(-d[k], g * b ** t) - 1) ** 2
        h = d.clip(min=0)
    assert cost[j] == min(err for g, err in zip(a, cost) if g)
    h = np.zeros((len(x), len(a)), dtype=object)
    for t, v in enumerate(x.astype(object).T):
        d = h @ r.T + v[:, None] * b ** t * a
        h = d.clip(min=0)
    s = np.sign(d[:, j] * a[j]).astype(int)
    scores = np.sort(logits, axis=1)
    gap = min(scores[:, -1] - scores[:, -2])
    assert gap > 0 and len(set(s)) == 1 and s[0] != 0
    return logits.argmax(1), s[0], float(gap / denom)


def verify(w, band, u, v, p, q):
    x = np.vstack([np.r_[a, b] for a in (p, q) for b in (u, v)]).astype(int)
    assert u < v
    m, s = np.sort(x[:, :-1], axis=1)[:, -2:].T[::-1]
    assert (m > s).all() and ((x[:, :-1] >= s[:, None]).sum(1) == 2).all()
    y = x[:, -1]
    assert ((y > m) if band == 0 else (m > y) & (y > s) if band == 1 else (y < s)).all()
    wins, sign, gap = exact(w, x, pulse(w))
    assert sign == (1 if band == 0 else -1)
    a, b, c, d = wins
    assert a != b and a == d and b == c
    return a, b, gap


def grid(w, j, smoke):
    n = len(w.Wo)
    if n == 3:
        p = np.indices((81, 81)).reshape(2, -1).T - 40
        y = np.array([-60, -40, -30, -20, -10, -5, -1, 0, 1, 5, 10, 20, 30, 40, 60, 100])
    else:
        p = np.rint(20 * rng(5517000 + j, 0).normal(size=(2048 if smoke else 8192, n - 1))).astype(int)
        y = np.array([-50, -20, -5, 0, 5, 10, 15, 20, 25, 30, 36, 44, 55, 75, 120])
    s, m = np.sort(p, axis=1)[:, -2:].T
    unique = (m > s) & ((p >= s[:, None]).sum(1) == 2)
    r = state(w, p) @ w.Wh.T
    detector = pulse(w)
    opts = [None] * 3
    best = [(-1, -1)] * 3
    win, margin, reg = [], [], []
    for x in y:
        d = r + x * w.Wi
        z = d.clip(min=0) @ w.Wo.T
        ordered = np.partition(z, -2, axis=1)
        win.append(z.argmax(1))
        margin.append(ordered[:, -1] - ordered[:, -2])
        sgn = d[:, detector] * w.Wi[detector]
        mode = np.where((x > m) & (sgn > 0), 0, np.where((m > x) & (sgn < 0), np.where(x > s, 1, 2), 3))
        reg.append(np.where(unique & (s != x) & (abs(sgn) > 1.e-9), mode, 3))
    for i, u in enumerate(y):
        for k, v in enumerate(y[i + 1:], i + 1):
            gap = np.minimum(margin[i], margin[k])
            pairs = np.flatnonzero((reg[i] == reg[k]) & (reg[i] < 3) & (win[i] != win[k]) & (gap > 1.e-8))
            if not len(pairs):
                continue
            by = np.full((3, n, n), -1, int)
            ix = pairs[np.argsort(gap[pairs])]
            by[reg[i][ix], win[i][ix], win[k][ix]] = ix
            b, a1, a2 = np.nonzero((by >= 0) & (by.swapaxes(1, 2) >= 0))
            for band, left, right in zip(b, a1, a2):
                if left >= right:
                    continue
                s1, s2 = by[band, left, right], by[band, right, left]
                score = (int(right < n - 1), min(gap[s1], gap[s2]))
                if score > best[band]:
                    opts[band] = (u, v, *p[s1], *p[s2])
                    best[band] = score
    return opts


def main():
    mode, = sys.argv[1:]
    assert mode in ("smoke", "run", "verify")
    ws = [model.W(*network(t)) for t in models()[:, -1]]
    ws += [zoo.checkpoint(j, 2 ** 30, (4, 3)) for j in range(5)]
    rows = []
    if mode == "verify":
        for line in FILE.read_text().splitlines():
            j, b, *args = map(int, line.split())
            rows.append((j, b, args))
    else:
        for j in [0, 175, 176, 303, *range(304, 309)] if mode == "smoke" else range(len(ws)):
            for b, args in enumerate(grid(ws[j], j, mode == "smoke")):
                if args is not None:
                    rows.append((j, b, args))
        if mode == "run":
            FILE.write_text("".join(" ".join(map(str, (j, b, *args))) + "\n" for j, b, args in rows))
    print("Exact integer witnesses: indices 0..303 A/B PCG64 5517000+j stream 0, rounded 20*N, 8192 prefixes.")
    print("304..308 public 4x3 zoo s0..4 final, all prefixes in [-40,40]^2. Fixed integer suffix grid.")
    found = np.zeros((309, 3), int)
    gaps = []
    for j, b, (u, v, *hist) in rows:
        w = ws[j]
        p, q = np.array_split(hist, 2)
        i, k, gap = verify(w, b, u, v, p, q)
        gaps.append(gap)
        assert not found[j, b]
        found[j, b] = 1 + (max(i, k) < len(w.Wo) - 1)
        if j in (0, 176) or j >= 304:
            print(j, BANDS[b], "prefixes", p, q, "suffixes", u, v, "winners", i, k, k, i,
                  "strict minimum margin", round(gap, 6))
    for tag, x in zip(("A", "B", "4x3"), [found[:176], found[176:304], found[304:]]):
        print(tag, "any H/M/L", (x > 0).sum(0), "earlier-only H/M/L", (x > 1).sum(0),
              "at least one/all three", (x > 0).any(1).sum(), (x > 0).all(1).sum())
    print("Verified strict certificates", len(rows), "minimum margin", min(gaps))
    if mode != "smoke":
        print("witness.txt SHA256", hashlib.sha256(FILE.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
