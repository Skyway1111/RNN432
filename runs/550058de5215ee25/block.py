"""usage: block.py OUT EVENTS PART PARTS   Replay lives in which an always-on unit starts to switch. Forbid that unit to switch, or forbid another always-on unit."""
import sys

from common import *
import passing

LEAD, DELAY = 512, 2048  # updates before the release at which the arms split, and how long the delayed arm waits
LOOK = np.random.default_rng(5825000).standard_normal((4096, 10)).astype("f")
NONE = np.zeros((16, 10), "f")


def share(w, m=None):
    """Share of inputs with a positive drive, unit by step."""
    return (passing.respond(w, LOOK, m)[0] > 0).mean(1).T


def linear(w, unit):
    """The steps at which this unit is on for at least 95% of inputs now."""
    m = NONE.copy()
    m[unit] = share(w)[unit] >= 0.95
    return m


def branch(s, stream, t0, m, until=END):
    s, acc, on = s.copy(), [], []
    for t in range(t0, END, CHUNK):
        x = np.random.default_rng([5820000, stream, t]).standard_normal((CHUNK, 10, 1024), "f")
        q = m if t < until else NONE
        passing.advance(s, t, x, q)
        n = t + CHUNK
        if n % 256 == 0:
            v = np.random.default_rng([5821000, stream, n]).standard_normal((16384, 10)).astype("f")
            acc.append((passing.respond(s[0], v, q)[1].argmax(1) == v.argsort(1)[:, -2]).mean())
            on.append(share(s[0], q)[:, -1])
    return np.array(acc), np.array(on)


if __name__ == "__main__":
    ev = np.load(sys.argv[2])  # start, update of release, unit
    for b, t, k in ev[int(sys.argv[3]) :: int(sys.argv[4])]:
        b, t, k = int(b), int(t), int(k)
        t0 = t - LEAD
        s = live([fresh(birth(b))], b, 0, t0, keep=(t0,), checks=())[1][t0][0]
        on = share(s[0])[:, -1]
        j = int(np.random.default_rng([5827000, b, t]).choice(np.flatnonzero((on >= 0.95) & (np.arange(16) != k))))
        A = [branch(s, b, t0, NONE), branch(s, b, t0, linear(s[0], k)), branch(s, b, t0, linear(s[0], j)), branch(s, b, t0, linear(s[0], k), t + DELAY)]
        np.savez(f"{sys.argv[1]}/block-{b}-{k}.npz", event=(b, t, k, j), acc=[q[0] for q in A], on=[q[1] for q in A], steps=linear(s[0], k)[k])
        print(b, t, k, j, [float(q[0][-17:].mean().round(3)) for q in A], flush=True)
