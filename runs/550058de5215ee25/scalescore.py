"""usage: scalescore.py DIR   Do changes in later accuracy shrink with the displacement, or only become rarer?"""
import sys
from pathlib import Path

import numpy as np

S = np.array([0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
Z = [np.load(p) for p in sorted(Path(sys.argv[1]).glob("scales-*.npz"))]
Y = np.stack([z["acc"].mean(1) for z in Z]).astype(float)
W = np.stack([z["W"] for z in Z]).astype(float)  # base, copy, age, 432
D = np.abs(Y[:, 1:] - Y[:, :1])
sd = Y[:, 0].std(ddof=1)
print(f"{len(Y)} starts, later accuracy {Y[:, 0].mean():.3f}, sd {sd:.4f}. Two unrelated starts differ by {np.abs(np.subtract.outer(Y[:, 0], Y[:, 0]))[np.triu_indices(len(Y), 1)].mean():.4f} on average")
dist = np.linalg.norm(W[:, 1:] - W[:, :1], axis=-1) / np.linalg.norm(W[:, :1], axis=-1)
print("displacement  share kept  mean|change|  median  P(>.01)  P(>.02)  P(>.04)  size when >.02   median distance / weight length at 512, 1,024, 2,048, 4,096, 8,192")
for k, s in enumerate(S):
    d = D[:, k]
    big = d > 0.02
    print(f"  {s:<8g}     {np.corrcoef(Y[:, 0], Y[:, k + 1])[0, 1]:+.2f}       {d.mean():.4f}      {np.median(d):.4f}   {(d > .01).mean():.2f}     {big.mean():.2f}     {(d > .04).mean():.2f}      {d[big].mean() if big.any() else float('nan'):.3f}          {np.round(np.median(dist[:, k], 0), 4)}")
