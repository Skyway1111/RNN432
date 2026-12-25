"""usage: forbid.py OUT BASE [BASE ...]   From some age on, no always-on unit may start to switch. Does the difference between networks disappear?"""
import sys

from common import *
import passing
from block import NONE, share


def branch(s, stream, t0, m):
    """Train under a fixed set of forbidden switches. Accuracy every 512 updates."""
    s, acc = s.copy(), []
    for t in range(t0, END, CHUNK):
        passing.advance(s, t, np.random.default_rng([5820000, stream, t]).standard_normal((CHUNK, 10, 1024), "f"), m)
        n = t + CHUNK
        if n % 512 == 0:
            v = np.random.default_rng([5821000, stream, n]).standard_normal((8192, 10)).astype("f")
            acc.append((passing.respond(s[0], v, m)[1].argmax(1) == v.argsort(1)[:, -2]).mean())
    return np.array(acc), share(s[0], m)[:, -1]

AGES = (1024, 2048, 4096, 8192)

if __name__ == "__main__":
    for b in map(int, sys.argv[2:]):
        kept = live([fresh(birth(b))], b, 0, AGES[-1], keep=AGES, checks=())[1]
        acc, on = [], []
        for t in AGES:
            s = kept[t][0]
            q = share(s[0])
            m = np.where(q[:, -1:] >= 0.95, q >= 0.95, False).astype("f")
            a, o = branch(s, b, t, m)
            acc.append(np.r_[np.full((END - len(a) * 512) // 512, np.nan), a])
            on.append(o)
        s = kept[1024][0]
        a, o = branch(s, b, 1024, NONE)
        acc.append(np.r_[np.full(2, np.nan), a])
        on.append(o)
        np.savez(f"{sys.argv[1]}/forbid-{b}.npz", acc=acc, on=on)
        print(b, np.round([x[-17:].mean() for x in acc], 3), flush=True)
