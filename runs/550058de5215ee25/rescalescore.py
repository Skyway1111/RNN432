"""usage: rescalescore.py DIR   Does fate survive when units are rescaled at 4,096 without changing what the network computes?"""
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    Y = np.stack([np.load(p)["acc"].mean(1) for p in sorted(Path(sys.argv[1]).glob("rescale-4096-*.npz"))])
    names = ["intact", "scales e^.1z", "scales e^.1z", "scales e^.3z", "scales e^.3z", "scales e^.7z", "scales e^.7z", "balanced", "intact, other data"]
    k = np.random.default_rng(5829002).integers(0, len(Y), (2000, len(Y)))
    print(len(Y), "starts")
    for j, n in enumerate(names):
        r = [np.corrcoef(Y[i, j], Y[i, 0])[0, 1] for i in k]
        print(f"  {n:20s} mean {Y[:, j].mean():.3f}  change {(Y[:, j] - Y[:, 0]).mean():+.4f} (se {(Y[:, j] - Y[:, 0]).std() / len(Y)**.5:.4f})  r with intact {np.corrcoef(Y[:, j], Y[:, 0])[0, 1]:+.2f} [{np.quantile(r, .025):+.2f}, {np.quantile(r, .975):+.2f}]")
