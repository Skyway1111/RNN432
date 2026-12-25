"""usage: family.py OUT SIBLINGS START [START ...]   Grow siblings of a start and train them all on one future. Saves their states at 4,096."""
import sys

from common import *

BORN = 4096


def grow(start, k, redraw=0.01):
    """Sibling k of a start: 1% of its birth variance redrawn, then its own data for the first 4,096 updates."""
    new = np.random.default_rng([5806000, start, k]).uniform(-0.25, 0.25, 432)
    s = fresh((1 - redraw) ** 0.5 * birth(start).astype("f") + redraw**0.5 * new)
    g = np.random.default_rng([5801000, start, k])
    for t in range(0, BORN, CHUNK):
        advance(s, t, g.standard_normal((CHUNK, 10, 1024), "f"))
    return s


if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2])
    for start in map(int, sys.argv[3:]):
        S = np.stack([grow(start, k) for k in range(n)])
        acc, _ = live(S, start, BORN, checks=range(BORN + 512, END + 1, 512))
        np.savez(f"{out}/family-{start}.npz", acc=acc, s4096=S)
        print(start, round(float(acc[:, -9:].mean()), 3), round(float(acc[:, -9:].mean(1).std()), 4), flush=True)
