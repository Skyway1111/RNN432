"""Fresh direct production calls and reconstruction from the physical grid."""
import sys
from time import process_time

import numpy as np
from scipy.special import betainc, betaincinv, ndtr, ndtri

from align import FRESH, MODES, intervention
from design import HERE, R, TEST, TMP, field, h, learner
from moments import stack
from score import load, show

LOOKUP = np.full((10, 10, 10), -1, dtype=int)
LOOKUP[tuple(h.ROLES.T)] = np.arange(R)
CASES = ("identity", "actual", "mean", "dense", "donor")


def independent_iid(rng):
    """Generate fourth by beta and six named lower values directly."""
    idx = np.repeat(h.ROLES, 8, axis=0)
    n = len(idx)
    row = np.arange(n)
    i, j, k = idx.T
    f = rng.beta(7, 4, n)
    u = rng.random(n)
    d = 1-np.sqrt(1-u**1.25)
    v = rng.random(n)*(1-d)
    q = np.c_[v, d, 1-v-d]
    x = rng.random((n, 10))*f[:, None]
    scores = rng.random((n, 10))
    scores[row[:, None], idx] = -1
    x[row, scores.argmax(1)] = f
    x[row, i] = f+(1-f)*(v+d)
    x[row, j] = f+(1-f)*v
    x[row, k] = f
    return h.Grid(ndtri(x*h.TOP), idx, q, np.ones(n), 1.25*u**.25)


def rerank(g, tb):
    """Recover the upper uniform coordinates from physical inputs. Keep lower CDF ratios."""
    row = np.arange(len(g.x))
    i, j, k = g.idx.T
    p = ndtr(g.x)
    f = p[row, k]/h.TOP
    d = (p[row, i]-p[row, j])/(h.TOP-p[row, k])
    y = (p[row, j]-p[row, k])/(h.TOP-p[row, i]+p[row, j]-p[row, k])
    z = np.stack([betainc(7, 4, f), (d*(2-d))**.8, y], 1)
    block = np.floor(8*z).astype(int)
    rank = LOOKUP[tuple(g.idx.T)]
    shift = tb[rank[:, None], np.arange(3), block] - block
    a, b, c = (z + shift/8).T
    next_f = betaincinv(7, 4, a)
    p *= (next_f/f)[:, None]
    d = 1-np.sqrt(1-b**1.25)
    v = c*(1-d)
    p[row, i] = h.TOP*(next_f+(1-next_f)*(v+d))
    p[row, j] = h.TOP*(next_f+(1-next_f)*v)
    return h.Grid(ndtri(p), g.idx, np.c_[v, d, 1-v-d], g.weight, 1.25*b**.25)


def direct(i, n=256, count=1024):
    rng = np.random.default_rng(5523000+i)
    w = field.pack(learner(i))
    reps = np.full(8, 8)
    y = np.empty((n, 3))
    for j in range(n):
        for a, g in enumerate((h.lines(reps, rng), h.lines(reps, rng, 1.), independent_iid(rng))):
            y[j, a] = 1-h.Query(g, 1 << 44).run(w)[0]
    r = FRESH[TEST.index(i)]
    rng = np.random.default_rng(5523200+r)
    tb = load(HERE/"align-forecast.npz")["map0"][FRESH.index(r)]
    w = field.pack(learner(r))
    v = np.empty((count, len(CASES)))
    for j in range(count):
        g = h.lines(np.ones(8, int), rng)
        if j == 0:
            copy = rerank(g, tb[0])
            np.testing.assert_allclose(copy.x, g.x, atol=2e-10, rtol=0)
            np.testing.assert_allclose(copy.tilt, g.tilt, atol=2e-10, rtol=0)
        for a, name in enumerate(CASES):
            design = rerank(g, tb[MODES.index(name)]) if a else g
            v[j, a] = 1-h.Query(design, 1 << 44).run(w)[0]
    return dict(primary=y, align=v)


def challenge(i, count=4096):
    fc = load(HERE/"align-forecast.npz")
    tb = fc["map0"][FRESH.index(i), [MODES.index(n) for n in ("actual", "mean")]]
    return intervention(i, {"map0": tb}, count, 5524500)["risk0"][..., 0]


def contrast(z):
    fc = load(HERE/"align-forecast.npz")
    a, b = z["sample"].var(-1, ddof=1).T
    p, q = fc["pred0"][:, [MODES.index(n) for n in ("actual", "mean")]].T
    print("Post-selection fresh m1 check", z["sample"].shape[-1], "layouts per learner")
    print("predicted mean / actual", q.sum()/p.sum(), "twice bound / predicted actual",
          2*fc["bound0"].sum()/p.sum())
    show({"conditional mean / actual": (b, a),
          "unpredicted difference / predicted": ((b-a)-(q-p), p)}, 5528402)


def score(z):
    print("\nIndependent replay with native h.lines/Query, direct beta and unsorted lower inputs,",
          "recover ranks from physical CDFs before reordering.")
    y = z["primary"].var(1, ddof=1)
    a = z["align"].var(1, ddof=1)
    f = load(HERE/"forecast.npz")
    af = load(HERE/"align-forecast.npz")
    print("m8 independent layouts per W", z["primary"].shape[1])
    for j, name in enumerate(("m8-nested", "m8-flat", "m8-iid")):
        print(name, "var/forecast", round(y[:, j].sum()/f[name].sum(), 6))
    print("m1 independent layouts per W", z["align"].shape[1])
    for j, name in enumerate(CASES):
        print(name, "var/forecast", round(a[:, j].sum()/af["pred0"][:, MODES.index(name)].sum(), 6))
    comp = {"m8 nested / iid": (y[:, 0], y[:, 2]), "m8 tilt / flat": (y[:, 0], y[:, 1])}
    show(comp, 5528400)
    comp = {f"m1 {name} / identity": (a[:, j], a[:, 0]) for j, name in enumerate(CASES) if j}
    comp["m1 mean / actual"] = a[:, 2], a[:, 1]
    show(comp, 5528401)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        x = direct(32, 4, 8)
        print("fresh production and inverted-CDF checks", [v.shape for v in x.values()])
    elif cmd == "run":
        for i in (map(int, sys.argv[2:]) if sys.argv[2:] else TEST):
            np.savez(TMP/f"confirm-{i}.npz", **direct(i))
            print("fresh production", i, round(process_time(), 3), flush=True)
    elif cmd == "pack":
        np.savez_compressed(TMP/"replay.npz", **stack([load(TMP/f"confirm-{i}.npz") for i in TEST]))
    elif cmd == "challenge":
        for i in (map(int, sys.argv[2:]) if sys.argv[2:] else FRESH):
            np.save(TMP/f"contrast-{i}.npy", challenge(i))
            print("reordering contrast", i, round(process_time(), 3), flush=True)
    elif cmd == "contrast":
        sample = np.stack([np.load(TMP/f"contrast-{i}.npy") for i in FRESH])
        np.savez_compressed(TMP/"contrast.npz", sample=sample)
    elif cmd == "score":
        score(load(HERE/"replay.npz"))
        contrast(load(HERE/"contrast.npz"))
