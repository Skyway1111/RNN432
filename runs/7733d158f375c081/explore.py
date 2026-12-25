"""The census of 4,096 lives behind the guesses. Correlations only, none of them registered in advance."""
import sys
from pathlib import Path

import numpy as np

H = Path(sys.argv[1])
z, h = np.load(H / "census.npz"), np.load(H / "holes.npz")
V, names, ages, c = z["v"], list(z["names"]), list(z["ages"]), z["curve"].astype(float)
F = c[:, 23:32].mean(1)
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
sp = lambda a, b: np.corrcoef(rank(a), rank(b))[0, 1]
tenth = rank(F) * 10 // len(F)
print(f"{len(F)} lives. Wealth is mean accuracy over 12288..16384: mean {F.mean():.3f}, sd {F.std():.3f}")
print("\nPoorest tenth / richest tenth, and rank correlation with wealth\n" + f"{'':42s}" + "".join(f"{t:>20d}" for t in ages[1:]))
for j, n in enumerate(names):
    print(f"{n:42s}" + "".join(f"{V[t, j, tenth == 0].mean():6.2f}/{V[t, j, tenth == 9].mean():5.2f} ({sp(V[t, j], F):+.2f})" for t in range(1, len(ages))))


def partial(u, given):
    C = np.stack([np.ones(len(F)), *(rank(q) for q in given)], 1)
    r = lambda v: rank(v) - C @ np.linalg.lstsq(C, rank(v), rcond=None)[0]
    return np.corrcoef(r(u), r(F))[0, 1]


print("\nRaw memory of all ten inputs against wealth, then among equally accurate networks")
for t in (1024, 2048, 4096, 8192):
    m, a = z[f"memory{t}"][:, 0].sum(1), V[ages.index(t), names.index("accuracy")]
    print(f"  step {t}: {sp(m, F):+.2f}, {partial(m, [a]):+.2f}")
keep = h["keep"]
lag = keep // 10 - keep % 10
print("\nAccuracy by how long after the runner-up the maximum arrives")
for t in (4096, 8192, 16384):
    print(f"  step {t}: " + ", ".join(f"{k}: {h[f'a{t}'][:, lag == k].mean():.2f}" for k in (1, 2, 3, 4, 6)))

s = np.concatenate([np.full((len(c), 1), 0.1), c], 1)
s = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, "valid"), 1, s)
M, i0, levels = np.maximum.accumulate(s, 1), np.arange(len(s)), np.arange(0.30, 0.701, 0.05)
T = []
for l in levels:
    hit = M >= l
    i = np.maximum(hit.argmax(1), 1)
    y0, y1 = M[i0, i - 1], M[i0, i]
    T.append(np.where(hit.any(1), 512 * (i - 1 + (l - y0) / (y1 - y0 + 1e-9)), np.nan))
T = np.array(T).T
ok = np.isfinite(T[:, -1])
D = np.diff(np.c_[np.zeros(ok.sum()), T[ok]], axis=1)
print(f"\nSteps spent between accuracy levels, {ok.mean():.0%} of lives that reach 70%")
for j, l in enumerate(levels):
    q = np.percentile(D[:, j], [10, 50, 90])
    r = np.corrcoef(D[:, j], T[ok, j - 1])[0, 1] if j else 0
    print(f"  to {l:.2f}: 10/50/90% {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}, share of the spread in arrival {np.cov(D[:, j], T[ok, -1])[0, 1] / T[ok, -1].var():+.2f}, correlation with time already spent {r:+.2f}")
