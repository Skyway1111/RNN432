"""usage: later.py DIR START [START ...] to run, later.py DIR to score.
Follow-up logged after the registered result was read. The registered rule needs units that already fire differently at 6,144.
Here a fork is a disagreement at 8,192 on future 0. The exchange is still made at 6,144 and scored on future 1."""
import sys
from pathlib import Path

from common import *
from swap import AGE, build, design

PAIRS, ARM = 6, (2, 5)  # all forked units from the opposite sibling, and from a same-side one

if len(sys.argv) > 2:
    for start in map(int, sys.argv[2:]):
        f = np.load(f"{sys.argv[1]}/family-{start}.npz")
        P = design(f["s6144"][:, 0], activity(f["s8192"][:, 0]), start, PAIRS)
        arms = [build(f["s6144"], p) for p in P]
        acc, _ = future([a[6 * h + j] for a in arms for h in (0, 1) for j in ARM], start, 1, begin=AGE)
        np.savez(f"{sys.argv[1]}/later-{start}.npz", acc=acc.reshape(PAIRS, 2, 2, -1), pairs=[(p["a"], p["b"]) for p in P], size=[len(p["group"]) for p in P])
else:
    starts = sorted(int(p.stem[7:]) for p in Path(sys.argv[1]).glob("family-*.npz"))
    G, V, M = [], [], []
    for s in starts:
        y, z, w = (np.load(f"{sys.argv[1]}/{k}-{s}.npz") for k in ("family", "later", "swap"))
        assert np.array_equal(z["pairs"], w["pairs"])
        y = late(y["acc"]).astype(float)
        q, base = z["acc"].astype(float)[..., -9:].mean(-1), w["acc"].astype(float)[:, :, 0, -9:].mean(-1)
        g0, g1 = np.array([y[a] - y[b] for a, b in z["pairs"]]), base[:, 0] - base[:, 1]
        m = ((base[:, 0, None] - q[:, 0]) + (q[:, 1] - base[:, 1, None])) / 2
        G.append([(m[:, 0] * g0).sum(), (m[:, 1] * g0).sum(), (g1 * g0).sum()])
        V.append(y.var(ddof=1)), M.append(y.mean())
    G, V, M = np.array(G), np.array(V), np.array(M)
    C = V.mean() / (V.mean() + max(M.var(ddof=1) - V.mean() / 32, 0))
    K = np.random.default_rng(5809901).integers(0, len(G), (10000, len(G)))
    size = np.concatenate([np.load(f"{sys.argv[1]}/later-{s}.npz")["size"] for s in starts])
    print(f"units that disagree by 8,192, exchanged at 6,144. {len(size)} pairs, {size.mean():.2f} units per pair")
    for name, f in (("opposite sibling", lambda t: t[0] / t[2]), ("same-side sibling", lambda t: t[1] / t[2]), ("excess", lambda t: (t[0] - t[1]) / t[2]), ("excess times coverage", lambda t: C * (t[0] - t[1]) / t[2]), ("opposite times coverage, nothing subtracted", lambda t: C * t[0] / t[2])):
        b = [f(G[k].sum(0)) for k in K]
        print(f"  {name:46s} {f(G.sum(0)):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
