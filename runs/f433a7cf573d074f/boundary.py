"""Separate exploratory panel to locate the finite rule's high-cost limit. No fitting."""
from time import process_time
import sys

import numpy as np
from scipy.special import ndtr

from analyze import ci95, fmt, interval, resample, NBOOT
from az.estimators import lattice
from az.model import NAMES, SAMPLE_OPS, load, noisy
from eliminate import LEVEL, rule, solve
from iid import counts
from study import ROOT, digest, weight_digest

DEPTHS = 2**np.arange(9)
COPIES = 24
N = 2**22


def panel(group):
    return [w for j, name in enumerate(NAMES)
            for w in noisy(load(name), (.002, .004)[group], COPIES, 2087400+10*group+j)]


def predict(ws):
    arr = []
    for w in ws:
        rows = []
        for n in DEPTHS:
            cap = int(n*LEVEL)
            p, c, info = solve(w, cap)
            q, d = lattice.estimate(w, cap)
            rows.append([p, c, q, d, info[0], info[1]])
        arr.append(rows)
    a = np.array(arr)
    assert np.isfinite(a).all() and np.all(a[:, :, 1] <= LEVEL*DEPTHS)
    return a


def forecast(trial):
    ws = noisy(load("example"), .002, 1, 2098787) if trial else panel(0)+panel(1)
    a = predict(ws)
    data = dict(model=np.array([weight_digest(w) for w in ws]), both=a)
    print("Boundary forecast", digest(data), "models", len(ws))
    print("Stops", (a[:, :, 4] != a[:, :, 5]).sum(0), "max cost/cap", fmt((a[:, :, 1]/(LEVEL*DEPTHS)).max(0)))
    bounds = []
    for n in DEPTHS:
        x, slots, _, _, weight = rule(n)
        u = x[np.arange(len(x)), slots[:, 2]]
        bounds.append(np.sum(weight.max(1)*ndtr(-4.)/ndtr(-u)))
    print("Largest x=4 tail bound", max(bounds))
    if trial:
        print("Dev reference", counts(ws[0], 2**17, 2098788))
    else:
        np.savez_compressed(ROOT/"boundary.npz", **data)


def measure(group):
    ws = panel(group)
    start = group*len(ws)
    with np.load(ROOT/"boundary.npz") as z:
        np.testing.assert_equal(z["model"][start:start+len(ws)], [weight_digest(w) for w in ws])
    hit = []
    for i, w in enumerate(ws):
        hit.append(counts(w, N, 2087500+start+i))
        if (i+1) % COPIES == 0:
            print("Boundary", group, "models", i+1, "CPU", round(process_time(), 2), flush=True)
    h = np.array(hit)
    np.save(ROOT/f"boundary_{group}.npy", h)
    print("Boundary hits", group, digest(dict(h=h)))


def report():
    with np.load(ROOT/"boundary.npz") as z:
        a = z["both"]
        print("Boundary forecast digest", digest(dict(z.items())))
    rng = np.random.default_rng(2087900)
    print("Budget extension n=1,2,4,...,256. 24 new observations per base per sigma. Secant only defined up to n8.")
    for g, m in enumerate(np.split(a, 2)):
        y = np.load(ROOT/f"boundary_{g}.npy")/N
        v = y*(1-y)*N/(N-1)
        p, c = m[:, :, [0, 2]], m[:, :, [1, 3]]
        e = p-y[:, None, None]
        loss = e**2-v[:, None, None]/N
        full = v[:, None]/(LEVEL*DEPTHS//SAMPLE_OPS)
        used = v[:, None, None]/(c//SAMPLE_OPS)
        print("sigma", (.002, .004)[g], "p", round(y.mean(), 6), "rms ref SE", np.sqrt(np.mean(v/N)))
        print("charged ops exact", fmt(c[:, :, 0].mean(0)), "lattice", fmt(c[:, :, 1].mean(0)))
        print("Budget overruns exact/lattice", (c > (LEVEL*DEPTHS)[:, None]).sum((0, 1)))
        allstats = np.concatenate([loss, used, full[:, :, None]], axis=2).reshape(len(m), -1)
        pooled = np.zeros((NBOOT+1, allstats.shape[1]))
        for name, block in zip(NAMES, np.split(allstats, len(NAMES))):
            local = np.vstack((block.mean(0), resample(block, COPIES, rng)))
            pooled += local/len(NAMES)
            t = local[0].reshape(len(DEPTHS), 5)
            print(name, "full", fmt(t[:, 0]/t[:, 4]))
        t = pooled.reshape(NBOOT+1, len(DEPTHS), 5)
        print("n, exact bias, RMSE, full95, spent95, lattice full95, spent95")
        rat = np.stack([t[:, :, :2]/t[:, :, 4, None], t[:, :, :2]/t[:, :, 2:4]], axis=3)
        lim = np.concatenate([rat[:1], ci95(rat[1:])], axis=0).reshape(3, len(DEPTHS), 4)
        for j, n in enumerate(DEPTHS):
            print(n, f"{e[:,j,0].mean():+.6f}", f"{np.sqrt(t[0,j,0]):.6f}",
                  *(interval(x) for x in lim[:, j].T))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("trial", "forecast"):
        forecast(mode == "trial")
    elif mode == "observe":
        measure(int(sys.argv[2]))
    elif mode == "report":
        report()
    else:
        raise ValueError(mode)
    print(mode, "CPU", round(process_time(), 3))
