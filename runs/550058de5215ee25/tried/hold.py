"""usage: hold.py OUT BASE [BASE ...]   Keep units from becoming always-on in a window of training, by shifting their drive every 16 updates."""
import sys

from common import *

LOOK = np.random.default_rng(5825000).standard_normal((1024, 10)).astype("f")


def drives(w):
    """Drive of every unit at the last step and the state feeding it, pooled over steps for the shift direction."""
    a, R, h, S = w[:16], w[16:272].reshape(16, 16), np.zeros((len(LOOK), 16), "f"), []
    for t in range(10):
        S.append(h)
        z = h @ R.T + LOOK[:, t, None] * a
        h = np.maximum(z, 0)
    return z, np.concatenate(S[4:])


def shift(w, cap, kind, g):
    """Lower the last-step drive of units above the cap until mean/sd equals it. The shift is as constant over inputs as the state allows."""
    z, S = drives(w)
    m, sd = z.mean(0), z.std(0) + 1e-9
    over = np.flatnonzero(m / sd > cap)
    if not len(over):
        return 0
    mu, C = S.mean(0).astype(float), np.cov(S.T) + 1e-6 * np.eye(16)
    v = np.linalg.solve(C, mu)
    v /= mu @ v
    if kind == "random":
        r = g.standard_normal(16)
        v = r * np.linalg.norm(v) / np.linalg.norm(r)
    R = w[16:272].reshape(16, 16)
    for i in over:
        R[i] -= (m[i] - cap * sd[i]) * v * (-1 if kind == "up" else 1)
    return len(over)


def train(s, stream, windows):
    """windows: (begin, end, cap, kind). Accuracy every 512 updates, weights at a few ages."""
    s, g, acc, W = s.copy(), np.random.default_rng([5826000, stream]), [], []
    for t in range(0, END, CHUNK):
        x = np.random.default_rng([5820000, stream, t]).standard_normal((CHUNK, 10, 1024), "f")
        for h in range(0, CHUNK, 16):
            advance(s, t + h, x[h : h + 16])
            for b, e, cap, kind in windows:
                if b <= t + h + 16 <= e:
                    shift(s[0], cap, kind, g)
        n = t + CHUNK
        if n % 512 == 0:
            p, y = choices(s[:1].astype(float), np.random.default_rng([5821000, stream, n]).standard_normal((16384, 10)))
            acc.append((p == y).mean())
        if n in (512, 1024, 2048, 4096, 8192, 12288, 16384):
            W.append(s[0].copy())
    return acc, W


ARMS = {
    "intact": [],
    "hold 448-2048": [(448, 2048, 1.0, "down")],
    "hold 448-4096": [(448, 4096, 1.0, "down")],
    "random 448-2048": [(448, 2048, 1.0, "random")],
    "one shift at 4096": [(4096, 4096, 1.0, "down")],
}

if __name__ == "__main__":
    for b in map(int, sys.argv[2:]):
        r = [train(fresh(birth(b)), b, k) for k in ARMS.values()]
        np.savez(f"{sys.argv[1]}/hold-{b}.npz", acc=[a for a, _ in r], W=[w for _, w in r], arms=list(ARMS))
        print(b, [round(float(np.mean(a[23:])), 3) for a, _ in r], [np.round(a[7], 2) for a, _ in r], flush=True)
