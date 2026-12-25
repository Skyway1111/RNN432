"""usage: film.py OUT BASE [BASE ...]   Every 64 updates to 4,096: the weights of a start and of two copies displaced by 1e-4 of its length, on identical data."""
import sys

from common import *

if __name__ == "__main__":
    ages = range(0, 4097, 64)
    for b in map(int, sys.argv[2:]):
        w, g = birth(b), np.random.default_rng([5822000, b])
        P = [w]
        for _ in range(2):
            v = g.standard_normal(432)
            P.append(w + 1e-4 * np.linalg.norm(w) * v / np.linalg.norm(v))
        U = [fresh(p) for p in P]
        W = [np.stack([u.copy() for u in U])]
        for t in range(0, 4096, 128):
            x = np.random.default_rng([5820000, b, t]).standard_normal((CHUNK, 10, 1024), "f")
            for h in (0, 64):
                for u in U:
                    advance(u, t + h, x[h : h + 64])
                W.append(np.stack([u.copy() for u in U]))
        np.savez(f"{sys.argv[1]}/film-{b}.npz", W=np.stack(W, 1), ages=list(ages))
