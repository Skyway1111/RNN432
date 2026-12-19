"""Reproduce the development data and the final layout screen. No held references."""
import numpy as np

from az.model import load, NAMES, noisy
from eliminate import LEVEL, solve
from iid import counts
from study import CACHE, PRIMARY

FINALISTS = (2098216, 2098243, 2098213, 2098227, 2098246, 2098214, 2098236, 2098205)


def panel(i):
    return [w for base, name in enumerate(NAMES)
            for w in noisy(load(name), (.002, .004)[i % 2], 16, 2090000+10*i+base)]


def data(j):
    path = CACHE/f"dev{j}.npy"
    ws = panel(j)
    if not path.exists():
        np.save(path, np.array([counts(w, 2**20, 2091000+j*100+i) for i, w in enumerate(ws)])/2**20)
    return ws, np.load(path)


def report(j, levels, layouts, step):
    ws, p = data(j)
    ws, p = ws[::step], p[::step]
    scores = []
    for seed in layouts:
        e = np.array([[solve(w, n*LEVEL, seed=seed)[0] for w in ws] for n in levels])-p
        ratio = np.mean(e**2, axis=1)*(np.array(levels)*LEVEL//2880)/np.mean(p*(1-p))
        scores.append(ratio)
        if len(layouts) < 10:
            print("dev", j, "layout", seed, "ratios", ratio.round(4), flush=True)
    print("dev", j, "layouts", len(scores), "mean", np.mean(scores, axis=0).round(4), flush=True)


if __name__ == "__main__":
    for j in (0, 1):
        report(j, PRIMARY, range(2098200, 2098248), 4)
        report(j, range(1, 9), FINALISTS, 1)
    report(2, PRIMARY, [2098213], 1)
