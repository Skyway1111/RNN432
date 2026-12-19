"""How much of an optimizer schedule can be recovered at the end of training?
Finding: research/findings/schedule.md
"""

import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from az import centers as c
from az import overlap as o
from az import response
from az import step_order as order
from experiments.gate_overlap import Paired

FILE = Path(__file__).resolve().parents[1] / "results/experiments/step_order.npz"
AGE, STOP, FORK, TOTAL = 8192, 131072, 262144, 1048576
KEYS = range(3330000, 3330096)
TAPS = np.array(
    [16384, 32768, 65536, 98304, STOP, 139264, 163840, 196608, FORK, 393216, 524288, 655360, 786432, TOTAL]
)
LABELS = "NRFHJM"


def rates():
    n = response.rates(2, AGE, TOTAL - AGE)
    z = np.broadcast_to(n[:, None], (len(n), 3)).copy()
    h = slice(16384 - AGE, STOP - AGE)
    z[h, 1] = n[h][::-1]
    z[h, 2] = n[h].mean()
    np.testing.assert_allclose(z[h].T.copy().mean(1), n[h].mean(), rtol=1e-14)
    return z


def forks(s):
    """H matches the reversed arm's inputs. J goes the other way by the same Euclidean distance."""
    g = s[1, 0, :2] / s[0, 0, :2]
    H = order.scale(s[0], g)
    d = np.linalg.norm(H[0] - s[0, 0])

    def excess(e):
        return np.linalg.norm(order.scale(s[0], g**-e)[0] - s[0, 0]) - d

    high = 2.0
    while excess(high) < 0:
        high *= 2
    e = brentq(excess, 0.0, high) if d else 1.0
    J = order.scale(s[0], g**-e)
    M = H.copy()
    M[0] = s[0, 0]
    np.testing.assert_allclose(d, np.linalg.norm(J[0] - s[0, 0]), rtol=2e-10, atol=2e-13)
    return np.stack([H, J, M])


def prepare(seeds, lr):
    src = np.stack([next(o.checkpoints(int(s), [AGE])) for s in seeds])
    mask = np.array([o.eligible(w) for w in src[:, 0]])
    a = {"seeds": np.array(seeds), "mask": mask, "init": src, "taps": TAPS}
    for j, key in enumerate(LABELS[:3]):
        stops = TAPS[TAPS <= (TOTAL if j < 2 else FORK)]
        for rule in ["full", "linear", "nobend"] if j == 0 else ["full"]:
            d = order.predict(src[mask], AGE, lr[:, j], stops, rule)
            a.update({f"{key}_{rule}_{k}": x for k, x in d.items()})
    print("prediction digest", fingerprint(a), flush=True)
    return a


def fingerprint(d):
    h = sha256()
    for k in sorted(d):
        h.update(k.encode())
        h.update(d[k].tobytes())
    return h.hexdigest()


def observe(seed, start, lr):
    rng = np.random.default_rng([seed, 1])
    last = np.repeat(start[None], 3, axis=0)
    earlier = {}
    rows = []
    for age, ids, stops in [(AGE, [0, 1, 2], TAPS[TAPS <= FORK]), (FORK, [0, 1, 3, 4, 5], TAPS[TAPS > FORK])]:
        if age == AGE:
            schedule = lr[: FORK - AGE]
        else:
            earlier = rows[-1]
            last = np.concatenate([last[:2], forks(last)])
            schedule = lr[FORK - AGE :, :1]
        for end, y, bad, peak in order.follow(last, age, schedule, stops, rng):
            last = y[-1]
            arm_lr = np.broadcast_to(schedule[end - age - 1], (len(ids),))
            row = order.measure(y, end, arm_lr, start)
            row.update(bad=bad, peak=peak)
            output = {}
            for k, v in row.items():
                z = np.full((len(LABELS), *v.shape[1:]), np.nan)
                z[ids] = v
                output[k] = z
            if earlier:
                output["peak"][:2] = np.maximum(output["peak"][:2], earlier["peak"][:2])
                output["bad"][:2] += earlier["bad"][:2]
            rows.append(output)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def run(replay=False):
    with np.load(FILE) as z:
        saved = dict(z)
    if replay:
        lr = rates()
        a = prepare(KEYS, lr)
        names = a["seeds"][a["mask"]]
        np.testing.assert_array_equal(saved["seed"], names)
        rows = [observe(s, w, lr) for s, w in zip(names, a["init"][a["mask"]])]
        b = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        for k, value in (a | b).items():
            np.testing.assert_allclose(value, saved[k], rtol=1.0e-8, atol=1.0e-10)
    else:
        a = {k: v for k, v in saved.items() if k in ("seeds", "mask", "init", "taps") or "_" in k}
        print("prediction digest", fingerprint(a))
        b = saved
    print("outcome digest", fingerprint({k: b[k] for k in ("state", "bad", "peak", "error", "tie", "small")}))
    score(a, b)


def geo(w):
    z = w.reshape(-1, 10)
    th = c.pack(np.broadcast_to(z[:, None], (len(z), 3, 10)), AGE)[0]
    A, B, lam, _ = c.coord(th)
    values = {"S": A + B, "f": A / (A + B), "w": z, "l": lam, "width": c.width(th), "theta": th}
    return {k: x.reshape(*w.shape[:-1], *x.shape[1:]) for k, x in values.items()}


def cv(x, y):
    u = np.concatenate((np.ones((len(x), 1)), x), axis=1)
    out = np.zeros_like(y)
    folds = np.arange(len(x)) % 8
    for fold in np.unique(folds):
        i = folds == fold
        out[i] = u[i] @ np.linalg.lstsq(u[~i], y[~i], rcond=None)[0]
    return out


def comp(x, y):
    return np.corrcoef(x.flatten(), y.flatten())[0, 1]


def score(a, b):
    taps = a["taps"]
    get = list(taps).index
    i, j, k, l, e = get(32768), get(STOP), get(139264), get(FORK), get(TOTAL)
    w0 = a["init"][a["mask"], 0]
    n = len(w0)
    ci = Paired(n, np.random.default_rng(3330100))
    print(
        "trajectories",
        n,
        "of",
        len(a["seeds"]),
        "valid",
        {k: int(v.sum()) for k, v in a.items() if k.endswith("valid")},
    )
    print("all bad peak tie", np.nansum(b["bad"]), np.nanmax(b["peak"]), np.nanmax(b["tie"]))
    init = geo(w0)
    p = {}
    r = {}
    for h, key in enumerate(LABELS):
        sl = slice(0, l + 1) if h == 2 else slice(l + 1, None) if h > 2 else slice(None)
        w = b["state"][:, sl, h, 0]
        v = r[key] = geo(w)
        v.update(err=b["error"][:, sl, h], small=b["small"][:, sl, h])
        for u in ["full", "nobend", "linear"]:
            tag = key + "_" + u + "_"
            if tag + "w" in a:
                name = key if u == "full" else u
                v = p[name] = geo(a[tag + "w"])
                v.update(err=a[tag + "error"], small=a[tag + "small"])
    N = r["N"]
    R = r["R"]
    P = p["N"]

    def report(z):
        return np.stack(
            [
                z["S"].mean(0),
                z["f"].std(0),
                z["err"].mean(0),
                z["small"][:, :, 1].mean(0),
                z["small"][:, :, 3].mean(0),
                z["width"].mean((0, 2)),
                z["l"].mean((0, 2)),
            ],
            1,
        )

    print("N pooled S splitSD risk v2 d2 width lambda, observed then predicted")
    for t, x, y in zip(taps, report(N), report(P)):
        print(t, *(f"{a:.7g}" for a in [*x, *y]))
    for u, v in [
        ("S", 0.045),
        ("err", 0.16),
        ("velocity", 0.23),
        ("displacement", None),
        ("stiffness", None),
    ]:

        def part(row, u=u):
            return (
                row[u]
                if u in row
                else row["small"][:, :, ["displacement", "velocity", "low", "stiffness"].index(u)]
            )

        for name in ["N", "linear", "nobend"]:
            ratio = (ci.k @ part(p[name])) / (ci.k @ part(N))
            ci.show(
                u + " mean absolute relative bias " + name,
                abs(1 - ratio).mean(1),
                hi=v if name == "N" else None,
            )

    def nmse(name, y, z, x=0, hi=None):
        return ci.show(name, ci.ratio((y - z) ** 2, (y - x) ** 2), hi=hi)

    for t in [j, e]:
        wt = N["w"][:, t]
        nmse("W " + str(taps[t]), wt, P["w"][:, t], w0, 0.035)
        for name in ["linear", "nobend"]:
            nmse("W " + name + " " + str(taps[t]), wt, p[name]["w"][:, t], w0)
        for u in ["l", "width", "S", "f", "theta"]:
            z = N[u][:, t]
            nmse(u + " " + str(taps[t]), z, P[u][:, t], init[u])
    f = N["f"][:, -1]
    fp = P["f"][:, -1]
    f0 = init["f"]
    ci.show("split absolute", ci.mean(abs(f - fp)), hi=0.08)
    nmse("split vs cut", f, fp, f0, 0.45)
    nmse("S vs no curvature", N["S"], P["S"], p["nobend"]["S"], 0.4)
    for name in ["N", "linear", "nobend"]:
        print(
            name,
            "r with split / S / W / lambda",
            *[round(comp(N[u][:, -1], p[name][u][:, -1]), 6) for u in ["f", "S", "w", "l"]],
        )
    print("corr cut split", comp(f0, f), "signed split", np.mean((fp > 0.5) == (f > 0.5)))
    for name, x in [("constant", np.empty((n, 0))), ("early split", f0[:, None]), ("cut", init["theta"])]:
        for u in ["f", "S", "theta"]:
            a0 = init[u]
            y = N[u][:, e]
            fit = a0 + cv(x, y - a0)
            nmse("vs cv " + name + " " + u, y, P[u][:, e], fit)
    print("Mean contrasts: R−N, F−N; risk as ratios; RMS distance, true and predicted")
    for h, t in enumerate(taps):
        line = [t]
        for name in ("R", "F"):
            if name == "F" and h > l:
                continue
            for d in (r, p):
                B = d[name]
                A = d["N"]
                line.extend(
                    [
                        np.mean(B["S"][:, h] - A["S"][:, h]),
                        np.mean(B["err"][:, h]) / np.mean(A["err"][:, h]),
                        np.sqrt(((B["w"][:, h] - A["w"][:, h]) ** 2).mean()),
                    ]
                )
        print(" ".join(f"{v:.7g}" for v in line))
    for x, y, t, lo, hi in [
        ("N", "R", j, 45, None),
        ("N", "F", j, 18, None),
        ("F", "R", j, 15, None),
        ("R", "N", i, 8, None),
        ("N", "R", k, 22, None),
        ("N", "R", e, -2.5, 2.5),
    ]:
        ci.show("S " + x + "-" + y + " " + str(taps[t]), ci.mean(r[x]["S"][:, t] - r[y]["S"][:, t]), lo, hi)
    for x, t, lo, hi in [
        ("R", j, 1.55, None),
        ("F", j, 1.19, None),
        ("R", k, 0.88, 1.12),
        ("R", e, 0.90, 1.10),
    ]:
        ci.show("risk " + x + "/N " + str(taps[t]), ci.ratio(r[x]["err"][:, t], N["err"][:, t]), lo, hi)
    for t in [j, k, l, e]:
        names = ["R", "F"] if t <= l else ["R"]
        delta = lambda z, u, t=t, names=names: np.stack([z[q][u][:, t] - z["N"][u][:, t] for q in names], 1)
        w = delta(r, "w")
        wp = delta(p, "w")
        nmse("schedule W " + str(taps[t]), w, wp, 0, 0.12 if t in [j, k] else None)
        for u in ["S", "l", "width", "f", "err"]:
            nmse("schedule " + u + " " + str(taps[t]), delta(r, u), delta(p, u))
        print("per arm NMSE", np.mean((w - wp) ** 2, (0, 2)) / np.mean(w * w, (0, 2)))
        print("per-weight signs", (np.sign(w) == np.sign(wp)).mean((0, 2)))
    a0 = N["w"][:, -1]
    b0 = R["w"][:, -1]
    ci.show("RMS R-N", np.sqrt(ci.mean(((b0 - a0) ** 2).mean(1))), lo=0.09)
    h = a0 * order.rescaling(b0[:, :2] / a0[:, :2])
    ci.show(
        "gauge fraction", 1 - ci.mean(((h - b0) ** 2).mean(1)) / ci.mean(((a0 - b0) ** 2).mean(1)), lo=0.60
    )
    print("median rescaled fraction", np.median(1 - np.sum((h - b0) ** 2, 1) / np.sum((a0 - b0) ** 2, 1)))
    z = geo(h)["theta"]
    A, B, _, _ = c.coord(z)
    z = c.rebuild(z, A=R["f"][:, -1] * (A + B), B=(1 - R["f"][:, -1]) * (A + B))
    fit = c.expand(h, z)
    print("post hoc rescale and copy final split", 1 - ((fit - b0) ** 2).sum() / ((a0 - b0) ** 2).sum())
    for key, lo, hi in [("H", None, 0.40), ("J", 1.7, None), ("M", 0.65, None)]:
        v = r[key]["w"][:, -1]
        ci.show(key + " squared to R", ci.ratio((v - b0) ** 2, (a0 - b0) ** 2), lo, hi)
    for key in "NRHJM":
        B = r[key]
        v = B["w"][:, -1]
        d = v - b0
        print(
            "arm",
            key,
            "S risk width RMS to R, input, R, O, common, f delta, r displacement with R−N",
            *(
                f"{v:.7g}"
                for v in [
                    B["S"][:, -1].mean(),
                    B["err"][:, -1].mean(),
                    B["width"][:, -1].mean(),
                    *[
                        np.sqrt(np.mean(v * v))
                        for v in (d, d[:, :2], d[:, 2:6], d[:, 6:], (d[:, 6:8] + d[:, 8:]) / 2)
                    ],
                    np.sqrt(np.mean((B["f"][:, -1] - R["f"][:, -1]) ** 2)),
                    comp(v - a0, b0 - a0) if key != "N" else 0.0,
                ]
            ),
        )
    for t in [j, k, l]:
        d = R["w"][:, t] - N["w"][:, t]
        print("persistence of signs", taps[t], np.mean(np.sign(d) == np.sign(b0 - a0)), comp(d, b0 - a0))
    print(ci.passed, "of", ci.tests, "pointwise criteria")


if __name__ == "__main__":
    run("--replay" in sys.argv)
