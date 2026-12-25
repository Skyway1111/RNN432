"""usage: scales.py OUT BASE [BASE ...]   Later accuracy of a start and of copies displaced along one random direction, on identical data."""
import sys

from common import *

SCALES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)  # displacement over weight length
KEEP = (512, 1024, 2048, 4096, 8192)

if __name__ == "__main__":
    for b in map(int, sys.argv[2:]):
        w, v = birth(b), birth(b + 500000)
        v = v - (v @ w) / (w @ w) * w
        v *= np.linalg.norm(w) / np.linalg.norm(v)
        # Turning toward v keeps the length and stays close to an ordinary start at every angle.
        P = [w, *(np.cos(d) * w + np.sin(d) * v for d in SCALES)]
        acc, kept = live([fresh(p) for p in P], b, keep=KEEP)
        np.savez(f"{sys.argv[1]}/scales-{b}.npz", acc=acc, W=np.stack([kept[t][:, 0] for t in KEEP], 1))
        print(b, (acc.mean(1) - acc[0].mean()).round(3), flush=True)
