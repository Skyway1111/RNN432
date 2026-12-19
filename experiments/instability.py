"""Can we predict the onset of alternating Adam updates when a source of noise is removed?
Finding: research/findings/stability.md
"""

import sys
from hashlib import sha256
from types import SimpleNamespace

import numpy as np

from az import centers as c
from az import overlap as o
from az import response
from az import stability as mode
from experiments.gate_noise import features, leave, policy, ridge
from experiments.gate_overlap import Paired

AGE = 8192
T = 6144
RULES = ("registered", "full", "nobend", "free", "static", "common")
SEEDS = range(3320000, 3320384)
names = ["quiet", "lo", "hi", "fixed", "beta80", "beta95", "first", "second", "same", "usual"]


def design():
    def q(rate=1, beta=0.9, dir=0, fixed=0):
        return [*policy(0, 0, rate=rate, fixed=fixed), beta, dir]

    return np.asarray(
        [
            q(),
            q(0.75),
            q(1.3),
            q(fixed=1),
            q(beta=0.8),
            q(beta=0.95),
            q(dir=1),
            q(dir=2),
            q(dir=3),
            [*policy(), 0.9, 0],
        ],
        float,
    )


def prediction(states):
    cfg = design()[:8]
    n = len(states)
    st = np.repeat(states, 8, axis=0)
    o1 = np.tile(cfg, (n, 1))
    lr = response.rates(2, AGE, T)
    decay = np.prod(1.0 - 0.001 * o1[:, 6:7] * lr, axis=1)
    out = {}
    for key in RULES:
        t, u, th, R, dir1 = mode.evolve(st, o1, T, AGE, key)
        w = c.expand(st[:, 0], th, decay)
        d = c.expand(st[:, 0], dir1, 0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        a, b, _l, _ct = c.coord(th)
        raw = {
            "t": t,
            "u": u,
            "theta": th,
            "w": w,
            "E": R.trace(axis1=1, axis2=2),
            "S": a + b,
            "width": c.width(th),
            "direction": d,
        }
        for k, x in raw.items():
            assert np.all(np.isfinite(x))
            out[key + "_" + k] = x.reshape(n, 8, *x.shape[1:])
    return out


def record(d, R, f, S, opt):
    B = opt[:, 7]
    lim = mode.limit(B)
    nd = d.copy()
    nd[:, opt[:, 8] == 1, 1] *= 0.6
    nd[:, opt[:, 8] == 2, 0] *= 0.6
    first = nd.argmax(-1)
    u = np.take_along_axis(R, first[:, :, None, None], axis=3)[:, :, :, 0]
    v = np.diff(f, axis=0) / 2
    a = np.linalg.norm(v, axis=2)
    power = (v * u[:-1]).sum(2)
    measure = []
    for j in range(len(opt)):
        x = nd[:, j].max(1)
        crossing = np.flatnonzero(x >= lim[j])
        hot = (a[:, j] > 0.0003) & (np.arange(len(a)) >= 1024)
        pp = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(hot, 4).all(1))
        i = pp[0] if len(pp) else T + 1
        k = crossing[0] if len(crossing) else T + 1
        ix = slice(min(T, i), min(i + 32, T))
        frac = (power[ix, j] ** 2).sum() / max(1e-50, (a[ix, j] ** 2).sum())
        al = np.sum((v[1:, j] * v[:-1, j]).sum(1)[ix] < 0) / max(1, len(v[1:, j][ix]))
        tail = (f[-1024:, j] ** 2).sum(1)
        measure.append(
            [
                k,
                i,
                frac,
                al,
                x[min(i, T)],
                x[min(k, T)],
                x[-1024:].mean(),
                np.mean(tail),
                np.mean(a[-1024:, j] ** 2),
                S[-1, j],
                hot.sum(),
            ]
        )
    return np.array(measure)


def one(start, s):
    op = design()
    y, bad = mode.follow(start, op, [s, 1], T, AGE)
    ok = o.oriented(y[:, :, 0]).all(axis=0)
    if not np.all(ok):
        raise ValueError("orientation", s, ok)
    d, R, cuts, S, D = mode.modes(y, op, AGE)
    r = record(d, R, cuts, S, op)
    # Independent input-angle probabilities include any simultaneous inactivity.
    e = o.solve(y[-1024:, :, 0].reshape(-1, 10))
    err = (1 - e["correct"]).reshape(1024, len(op))
    av = (y[1:, :, 0] - y[:-1, :, 0]) / 2
    cv = np.diff(cuts, axis=0) / 2
    Wmom = np.zeros((len(op), 10, 10))
    Cmom = np.zeros((len(op), 2, 2))
    istant = np.zeros(len(op))
    for j in range(len(op)):
        k = int(r[j, 1])
        sl = slice(k, k + 32)
        if k >= T:
            continue
        dw = av[sl, j]
        dc = cv[sl, j]
        Wmom[j] = dw.T @ dw
        Cmom[j] = dc.T @ dc
        u = R[sl, j]
        h = (d[sl, j] * ([1, 0.6] if j == 6 else [0.6, 1] if j == 7 else [1, 1])).argmax(1)
        u = np.take_along_axis(u, h[:, None, None], axis=2)[:, :, 0]
        state = y[sl, j]
        th = c.pack(state, AGE)[0]
        J = c.jac(th)[:, 4:]
        dir = D[sl, j] * (u[:, None, :] @ J)[:, 0]
        v = c.expand(state[:, 0], dir, 0)
        istant[j] = np.sum((dw * v).sum(1) ** 2 / np.maximum((v * v).sum(1), 1e-50)) / max(
            np.sum(dw * dw), 1.0e-50
        )
    speed = np.linalg.norm(av, axis=-1) * 2
    return {
        "start": s,
        "bad": bad,
        "ok": ok,
        "last": y[-1],
        "records": r,
        "Cmom": Cmom,
        "Wmom": Wmom,
        "instant": istant,
        "error": err.mean(0),
        "tie": e["tie"].reshape(1024, len(op)).mean(0),
        "length": speed.sum(0),
    }


def project(vector, mat):
    y = np.einsum("...i,...ij,...j->...", vector, mat, vector)
    return y / np.maximum(mat.trace(axis1=-2, axis2=-1), 1.0e-50)


def run(seeds):
    raw = np.stack([next(o.checkpoints(s, [AGE])) for s in seeds])
    eligible = np.array([o.eligible(w) for w in raw[:, 0]])
    k = np.array(seeds)[eligible]
    st = raw[eligible]
    print("eligible", len(k), "of", len(seeds), "at", AGE, flush=True)
    parts = [prediction(st[i : i + 48]) for i in range(0, len(st), 48)]
    z = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    print("registered crossing digest", sha256(z["registered_t"].tobytes()).hexdigest(), flush=True)
    out = [one(x, s) for x, s in zip(st, k)]
    obs = SimpleNamespace(**{name: np.stack([h[name] for h in out]) for name in out[0]})
    fc = {
        r: SimpleNamespace(**{key[len(r) + 1 :]: v for key, v in z.items() if key.startswith(r + "_")})
        for r in RULES
    }
    score(k, st, obs, fc)


def norm(y, h):
    return np.mean((y - h) ** 2) / np.mean(y**2)


def score(k, st, z, fc):
    n = len(k)
    print("n", n, "bad", z.bad.sum(), "lost", (~z.ok).sum(), "tie", z.tie.max())
    t = Paired(n, np.random.default_rng(3320400))
    p = t.show
    q = fc["registered"]
    a = [0, 1, 2, 4, 5]
    I = [1, 2, 4, 5]
    tr, hot, loc, alt, fire, _dc, bar, E, _de, S, _hotn = z.records.transpose(2, 0, 1)
    assert np.all(hot >= 1024) and np.all(hot <= T + 1)
    th0, m, v = c.pack(st, AGE)
    theta = c.pack(z.last[:, :8].reshape(-1, 3, 10), AGE + T)[0].reshape(n, 8, 8)
    width = c.width(theta.reshape(-1, 8)).reshape(n, 8, 2)
    drift = theta - th0[:, None]
    wd = z.last[:, :8, 0] - st[:, None, 0]
    X = features(SimpleNamespace(init=st[:, None], age=AGE))
    X = np.c_[X, np.linalg.norm(m, axis=1), np.linalg.norm(v, axis=1)]
    print(
        "arm, expected t measured d* burst, power predicted and live, reversal, d at burst, tail d, predicted E measured E, predicted S measured S, mean wrong, length"
    )
    u = project(q.u, z.Cmom[:, :8])
    w = project(q.direction, z.Wmom[:, :8])
    columns = (q.t, tr, hot, u, loc, alt, fire, bar, q.E, E, q.S, S, z.error, z.length)
    for j, name in enumerate(names):
        print(name, *(f"{x[:, j].mean():.7g}" if j < x.shape[1] else "nan" for x in columns))
    print("onset censor", np.sum(hot > T, axis=0), "cross censor", np.sum(tr > T, axis=0))
    print("mean direction power W predicted, instantaneous, best coordinate (oracle)")
    dom = np.diagonal(z.Wmom, axis1=2, axis2=3).max(-1) / np.maximum(z.Wmom.trace(axis1=2, axis2=3), 1.0e-50)
    print(w.mean(0), z.instant.mean(0), dom.mean(0))

    def vs(x, y):
        return t.ratio((x - y) ** 2, x * x)

    def rel(x, y):
        return t.ratio(y, x) - 1

    def center(x):
        return x - x.mean(0)

    p("P1 mean crossing MAE", t.mean(abs(q.t[:, a] - tr[:, a])), hi=30)
    dh = abs(q.t[:, a] - hot[:, a])
    p("P1 mean visible MAE", t.mean(dh), hi=50)
    p("P1 within-arm r", t.corr(center(q.t[:, a]), center(hot[:, a])), lo=0.75)
    p("P1 MAE / leave mean", t.ratio(dh, abs(hot[:, a] - leave(hot[:, a]))), hi=0.65)
    p("P1 MAE / static", t.ratio(dh, abs(hot[:, a] - fc["static"].t[:, a])), hi=0.3)
    p("P1 projected motion", t.mean(u[:, a]), lo=0.9)
    p("P1 reversal", t.mean(alt[:, a]), lo=0.8)
    p("P1 denominator no burst", t.mean(hot[:, 3] > T), lo=0.96)
    p("P1 N reversal", t.mean(alt[:, 9]), hi=0.5)
    p("P1 N no d crossing", t.mean(tr[:, 9] > T), lo=0.95)
    p("P1 W predicted", t.mean(w[:, a]))
    p("P1 W minus oracle coord", t.mean(w[:, a] - dom[:, a]))
    p("P1 mean lag", t.mean(hot[:, a] - tr[:, a]))
    p("P1 MAE with +20 dev lag", t.mean(abs(q.t[:, a] + 20 - hot[:, a])))
    for label, pred in [
        ("mechanism", q.t),
        ("delay+20", q.t + 20),
        ("static", fc["static"].t),
        ("no-beta", fc["common"].t),
        ("arm average", leave(hot)),
        ("ridge", ridge(k, X, hot)),
    ]:
        print(
            "MAE",
            label,
            np.mean(abs(hot[:, :8] - pred[:, :8]), 0),
            "panel",
            np.mean(abs(hot[:, a] - pred[:, a])),
        )
    for j, l, d, mx in [
        (6, 7, 200, 70),
        (6, 8, 200, None),
        (7, 0, -40, None),
        (0, 4, 650, 65),
        (5, 0, 650, 65),
        (1, 2, 650, 65),
    ]:
        tag = "P2 " + names[j] + " - " + names[l]
        y = hot[:, j] - hot[:, l]
        p(tag, t.mean(y), d, 40 if j == 7 else None)
        if mx:
            f = q.t[:, j] - q.t[:, l]
            p(tag + " MAE", t.mean(abs(y - f)), hi=mx)
            p(tag + " correlation", t.corr(y, f))
    p("P2 beta fixed MAE", t.mean(abs(hot[:, 4:6] - fc["common"].t[:, 4:6])), lo=500)
    p("P2 F predicted mode", t.mean(u[:, 6]))
    p("P2 L predicted mode", t.mean(u[:, 7]))
    p("P2 length F/M", t.ratio(z.length[:, 6], z.length[:, 8]))
    p("P3 relative E bias", rel(E[:, a], q.E[:, a]), -0.18, 0.18)
    ee = np.sqrt(E[:, a])
    p("P3 RMS NMSE", vs(ee, np.sqrt(q.E[:, a])), hi=0.04)
    p(
        "P3 RMS MSE ratio vs free",
        t.ratio((ee - np.sqrt(q.E[:, a])) ** 2, (ee - np.sqrt(fc["free"].E[:, a])) ** 2),
        hi=0.10,
    )
    p("P3 theta change NMSE", vs(drift[:, a], q.theta[:, a] - th0[:, None]), hi=0.005)
    p(
        "P3 theta ratio vs free",
        t.ratio((theta[:, a] - q.theta[:, a]) ** 2, (theta[:, a] - fc["free"].theta[:, a]) ** 2),
        hi=0.10,
    )
    p("P3 W change NMSE", vs(wd[:, a], q.w[:, a] - st[:, None, 0]))
    p("P3 S relative bias", rel(S[:, a], q.S[:, a]), -0.03, 0.03)
    dw = width - c.width(th0)[:, None]
    p("P3 width NMSE", vs(dw[:, a], q.width[:, a] - c.width(th0)[:, None]), hi=0.03)

    def delta(x):
        return x[:, I] - x[:, :1]

    p("P3 contrast S sign", t.mean(np.sign(delta(S)) == np.sign(delta(q.S))), lo=0.93)
    p("P3 contrast theta NMSE", vs(delta(theta), delta(q.theta)), hi=0.05)
    p("P3 pooled selective E bias", rel(E[:, 6:8], q.E[:, 6:8]), -0.35, 0.35)
    for j in [6, 7]:
        p("P3 E bias " + names[j], rel(E[:, j], q.E[:, j]))
    p(
        "P3 theta vs no curvature",
        t.ratio((theta[:, a] - q.theta[:, a]) ** 2, (theta[:, a] - fc["nobend"].theta[:, a]) ** 2),
    )
    p(
        "P3 width vs no curvature",
        t.ratio((width[:, a] - q.width[:, a]) ** 2, (width[:, a] - fc["nobend"].width[:, a]) ** 2),
    )
    for h, v, fun in [
        ("theta", drift, lambda f: f.theta - th0[:, None]),
        ("width", dw, lambda f: f.width - c.width(th0)[:, None]),
        ("S", S[:, :8], lambda f: f.S),
        ("RMS", np.sqrt(E[:, :8]), lambda f: np.sqrt(f.E)),
    ]:
        for g, y in [*((z, fun(f)) for z, f in fc.items()), ("leave", leave(v)), ("ridge", ridge(k, X, v))]:
            print(h, g, "NMSE", norm(v[:, a], y[:, a]), "contrast", norm(delta(v), delta(y)))
    print("Secondary replay with projection also applied to curvature")
    h = fc["full"]
    np.testing.assert_allclose(h.t, q.t, rtol=0, atol=1.0e-9)
    p("corrected E bias", rel(E[:, a], h.E[:, a]))
    p("corrected theta NMSE", vs(drift[:, a], h.theta[:, a] - th0[:, None]))
    p("corrected W NMSE", vs(wd[:, a], h.w[:, a] - st[:, None, 0]))
    p("corrected width NMSE", vs(dw[:, a], h.width[:, a] - c.width(th0)[:, None]))
    print("largest onset misses")
    for j in (0, 4, 5, 6, 7):
        bad = abs(q.t[:, j] - hot[:, j])
        i = np.argmax(bad)
        print(
            names[j],
            k[i],
            q.t[i, j],
            tr[i, j],
            hot[i, j],
            u[i, j],
            E[i, j],
            q.E[i, j],
            np.quantile(bad, [0.5, 0.9, 0.99, 1]),
        )
    print(t.passed, "of", t.tests)


if __name__ == "__main__":
    run(SEEDS[:24] if "--quick" in sys.argv else SEEDS)
