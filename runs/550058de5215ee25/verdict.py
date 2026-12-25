"""usage: verdict.py DIR   Every registered prediction next to what fresh networks did."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from answers import AGES
from answers import load as lives
from blockscore import ci
from forward import lift
from mix import groups
from mixscore import families
from pushscore import score
from reader import load, predict

D = Path(sys.argv[1])
S = np.array([0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
rows = []


def say(name, text, ok):
    rows.append(ok)
    print(f"{'HELD  ' if ok else 'FAILED'} {name}\n         {text}")


def boot(f, n, k=4000, seed=5839000):
    g = np.random.default_rng(seed)
    return np.quantile([f(g.integers(0, n, n)) for _ in range(k)], [0.025, 0.975])


def partial(y, x, c):
    y, x, c = ((rankdata(u) - (u.size + 1) / 2) for u in (y, x, c))
    y, x = y - (y @ c) / (c @ c) * c, x - (x @ c) / (c @ c) * c
    return np.corrcoef(y, x)[0, 1]


Z = [np.load(p) for p in sorted(D.glob("scales-*.npz"))]
Y, W = np.stack([z["acc"].mean(1) for z in Z]).astype(float), np.stack([z["W"][:, :, 3] if z["W"].ndim == 4 else z["W"][:, 3] for z in Z]).astype(float)
C = np.abs(Y[:, 1:] - Y[:, :1])
dist = np.linalg.norm(W[:, 1:] - W[:, :1], axis=2) / np.linalg.norm(W[:, :1], axis=2)
E = np.tile(np.log(S), (len(Y), 1))
size = lambda i: C[i][:, :3][C[i][:, :3] > 0.02].mean() / C[i][:, 5:][C[i][:, 5:] > 0.02].mean()
rare = lambda i: (C[i][:, 0] > 0.02).mean() / (C[i][:, 6] > 0.02).mean()
n = len(Y)
a = np.arange(n)
q, r = boot(size, n), boot(rare, n)
print(f"{n} fresh starts. P(change over .02) by displacement {np.round((C > .02).mean(0), 2)}, mean size of those changes {np.round([C[:, j][C[:, j] > .02].mean() for j in range(7)], 3)}")
say("1. Cliffs: large changes get rarer and not smaller", f"size at displacement .0003-.003 over size at .1-.3: {size(a):.2f} [{q[0]:.2f}, {q[1]:.2f}], predicted at least .5 with the interval above .4.  frequency at .0003 over .3: {rare(a):.2f} [{r[0]:.2f}, {r[1]:.2f}], predicted under .33", size(a) >= 0.5 and q[0] > 0.4 and rare(a) < 0.33)
f, g = partial(C.ravel(), E.ravel(), dist.ravel()), partial(C.ravel(), dist.ravel(), E.ravel())
qf, qg = boot(lambda i: partial(C[i].ravel(), E[i].ravel(), dist[i].ravel()), n, 1000), boot(lambda i: partial(C[i].ravel(), dist[i].ravel(), E[i].ravel()), n, 1000)
say("2. Amplification accounts for it: only the distance at 4,096 matters", f"partial rank r of the change with the starting displacement {f:+.2f} [{qf[0]:+.2f}, {qf[1]:+.2f}], predicted within .2 of zero.  with the distance {g:+.2f} [{qg[0]:+.2f}, {qg[1]:+.2f}], predicted over .2", abs(f) <= 0.2 and g > 0.2)
P = [np.abs(np.load(p)["path"]) for p in sorted(D.glob("edge-*.npz"))]
v = np.array([p[-1, 1] / p[0, 1] for p in P])
say("3. Cliffs stay when the two starts are brought together", f"{len(P)} cliffs, width {np.median([p[-1, 0] for p in P]):.0e} of the weight length, gap left over first gap: median {np.median(v):.2f}, quartiles {np.quantile(v, .25):.2f} to {np.quantile(v, .75):.2f}. predicted at least .7", np.median(v) >= 0.7)
Y = np.stack([np.load(p)["acc"].mean(1) for p in sorted(D.glob("rescale-4096-*.npz"))]).astype(float)
c = lambda j, i: np.corrcoef(Y[i, j], Y[i, 0])[0, 1]
r3, r7, ro = [np.mean([c(j, np.arange(len(Y))) for j in J]) for J in ((3, 4), (5, 6), (8,))]
q3 = boot(lambda i: np.mean([c(3, i), c(4, i)]), len(Y), 1000)
qo = boot(lambda i: c(8, i), len(Y), 1000)
say("4. At 4,096 fate follows the function and not the unit scales or later data", f"{len(Y)} starts, r with the intact copy: scales changed by e^.3z {r3:.2f} [{q3[0]:.2f}, {q3[1]:.2f}], predicted at least .85.  other data {ro:.2f} [{qo[0]:.2f}, {qo[1]:.2f}], predicted at least .93.  e^.7z {r7:.2f}, no prediction", r3 >= 0.85 and ro >= 0.93)
Z = [np.load(p) for p in sorted(D.glob("block-*.npz"))]
g = np.array([z["event"][0] for z in Z])
F = np.array([z["acc"][:, -17:].mean(1) for z in Z])
b, s, d = (ci(F[:, j] - F[:, 0], g) for j in (1, 2, 3))
say("5. A unit's release causes part of the progress after it", f"{len(Z)} releases in {len(np.unique(g))} lives, later accuracy: forbidden {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}], predicted -.008 or lower with the interval below zero.  another unit forbidden {s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}], predicted within .005 of zero.  delayed by 2,048 {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}], no prediction", b[0] <= -0.008 and b[2] < 0 and abs(s[0]) <= 0.005)
A = np.stack([np.load(p)["acc"] for p in sorted(D.glob("forbid-*.npz"))])[:, :, -9:].mean(2)
w = lambda i: 1 - np.cov(A[i, 2], A[i, 4])[0, 1] / A[i, 4].var(ddof=1)
q = boot(w, len(A))
say("6. Releases after 4,096 do not carry most of networks' advantages", f"{len(A)} starts, all forbidden from 4,096: mean {A[:, 2].mean() - A[:, 4].mean():+.3f}, share of advantages lost {w(np.arange(len(A))):.2f} [{q[0]:.2f}, {q[1]:.2f}], predicted .05 to .5", 0.05 <= w(np.arange(len(A))) <= 0.5)
M = families(D)
q = boot(lambda i: M[i, 7].mean(), len(M))
say("7. No compact cause among 48 groups of weights", f"{len(M)} families, share of the variance between mixtures that a sum of group effects explains, unbiased: {M[:, 7].mean():.2f} [{q[0]:.2f}, {q[1]:.2f}], each {np.round(M[:, 7], 2)}, predicted under .5.  held-out R2 {M[:, 2].mean():.2f}.  largest group's share of the gap {np.round(M[:, 4], 2)}, predicted under .33 in every family", M[:, 7].mean() < 0.5 and M[:, 4].max() < 0.33)
W, A, F, g = lives(D)
W, now = W[:, AGES.index(4096)], A[:, 4096 // 512 - 1]
L = lift(W)[:, 0]
r, a = np.corrcoef(L, F)[0, 1], np.corrcoef(now, F)[0, 1]
u = [np.flatnonzero(g == k) for k in np.unique(g)]
q = boot(lambda i: np.corrcoef(*(v[np.concatenate([u[k] for k in i])] for v in (L, F)))[0, 1], len(u), 1000)
P = score(D)["earlier inputs on later positions"]
say("8. How far earlier inputs raise later positions marks fate and does not cause it", f"{len(F)} lives, r at 4,096 {r:+.2f} [{q[0]:+.2f}, {q[1]:+.2f}], predicted .2 to .45 and above accuracy's {a:+.2f}.  pushed up against down: later accuracy {P[0]:+.4f} [{P[1]:+.4f}, {P[2]:+.4f}], predicted within .005 of zero.  share of the push left at 6,144 {P[4] / P[3]:.2f}, predicted under .1", 0.2 <= r <= 0.45 and r > a and abs(P[0]) <= 0.005 and abs(P[4] / P[3]) < 0.1)
nets = load(sorted((Path(__file__).parent / "readers").glob("reader-*.npz")))
p = predict(nets, W)
r2 = 1 - ((p - F) ** 2).mean() / F.var()
sib, mix = [], []
for f in sorted(D.glob("family-*.npz")):
    z, s = np.load(f), f.stem.split("-")[1]
    S = z["s4096"][:, 0]
    sib.append(np.corrcoef(predict(nets, S), z["acc"][:, -9:].mean(1))[0, 1])
    M = [np.load(q) for q in sorted(D.glob(f"mix-{s}-*.npz"))]
    x, y, (i, j) = np.concatenate([m["M"] for m in M]), np.concatenate([m["F"] for m in M]), M[0]["pair"]
    k = x.sum(1) % 48 > 0
    mix.append(np.corrcoef(predict(nets, np.where(x[k][:, groups()], S[j], S[i])), y[k])[0, 1])
qs, qm = (boot(lambda i, v=np.array(v): v[i].mean(), len(v)) for v in (sib, mix))
say("9. A reader trained on ordinary lives knows grown networks and not random mixtures", f"R2 on {len(F)} fresh lives {r2:.2f}, predicted at least .2.  mean r within families of siblings {np.mean(sib):.2f} [{qs[0]:.2f}, {qs[1]:.2f}], predicted at least .3.  within their mixtures {np.mean(mix):.2f} [{qm[0]:.2f}, {qm[1]:.2f}], each {np.round(mix, 2)}, predicted under .2", r2 >= 0.2 and np.mean(sib) >= 0.3 and np.mean(mix) < 0.2)
print(f"\n{sum(rows)} of {len(rows)} predictions held")
