"""usage: freeze.py OUT EVENTS PART PARTS   Hold one input weight still from 1,024 updates before a release: the releasing unit's, or another always-on unit's."""
import sys

from common import *
from block import NONE, share

LEAD = 1024


def branch(s, stream, t0, unit=None, cap=False):
    """cap lets the weight shrink but not grow."""
    s, acc, on, a0 = s.copy(), [], [], None if unit is None else s[0, unit]
    for t in range(t0, END, CHUNK):
        x = np.random.default_rng([5820000, stream, t]).standard_normal((CHUNK, 10, 1024), "f")
        for h in range(0, CHUNK, 16):
            advance(s, t + h, x[h : h + 16])
            if unit is not None:
                s[0, unit] = np.clip(s[0, unit], -abs(a0), abs(a0)) if cap else a0
        n = t + CHUNK
        if n % 256 == 0:
            p, y = choices(s[:1].astype(float), np.random.default_rng([5821000, stream, n]).standard_normal((16384, 10)))
            acc.append((p == y).mean())
            on.append(np.c_[share(s[0])[:, -1], s[0, :16]])
    return np.array(acc), np.array(on)


if __name__ == "__main__":
    ev = np.load(sys.argv[2])
    for b, t, k in ev[int(sys.argv[3]) :: int(sys.argv[4])]:
        b, t, k = int(b), int(t), int(k)
        t0 = t - LEAD
        s = live([fresh(birth(b))], b, 0, t0, keep=(t0,), checks=())[1][t0][0]
        on = share(s[0])[:, -1]
        j = int(np.random.default_rng([5827000, b, t]).choice(np.flatnonzero((on >= 0.95) & (np.arange(16) != k))))
        A = [branch(s, b, t0), branch(s, b, t0, k), branch(s, b, t0, j)]
        np.savez(f"{sys.argv[1]}/freeze-{b}-{k}.npz", event=(b, t, k, j), acc=[q[0] for q in A], on=[q[1] for q in A])
        print(b, t, k, j, [float(q[0][-17:].mean().round(3)) for q in A], flush=True)
