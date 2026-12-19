"""Exploratory projected targets and independent minibatch trajectories."""

from itertools import permutations
from math import exp, pi, sqrt

import numpy as np
from learn import (
    LENGTHS,
    SOBOL,
    TIMES,
    WIDTHS,
    add_teachers,
    arms,
    flat,
    initialize,
    key,
    rollout,
)
from measure import COLS, MAIN, logits, panel, primary
from report import CELLS, Results, row
from scipy.integrate import quad
from scipy.special import ndtr

from az.field import center, forecast, grid, signals, terms, unpack


def theory():
    """Untrained rank and marginal scores, conditional on the same test panels."""
    for order in permutations(range(4)):
        medians = sorted((order[:j] + order[j + 1 :])[1] for j in range(4))
        assert medians == sorted(order[1:3] * 2)
    np.testing.assert_allclose(terms(3)[1], terms(4)[1], rtol=0, atol=1e-12)
    print("E leave-one-out median identity on 24/24 orders. Raw second moment equals n3 median.")
    print("Task-only controls without a network. H two angular components, A additive, k=max(3,n-1).")
    print("n teacher score acc D J average chosen x")
    for n in LENGTHS:
        mu, nu, alpha, beta = terms(n)
        print("moments n mu nu alpha angular-quadratic", n, mu, nu, alpha, beta * (n + 2) / (n + 1))
        x, rank, edits = panel(n)
        p = f"D{max(3, n - 1)}"
        choices = {}
        for label, v in [("x", x)] + [(s, edits[s][1]) for s in [p, "lo", "hi"]]:
            t = signals(v)
            c = {"N H": t["sum"].argmax(1), "N A": t["additive"].argmax(1)}
            if n == 4:
                c["E H"] = t["quadratic"].argmax(1)
                c["E A"] = abs(v).argmin(1)
                c["S H=A"] = v.argmax(1)
            choices[label] = c
        for name, idx in choices["x"].items():
            i = np.arange(len(x))
            diff = lambda s, idx=idx, name=name, choices=choices: (idx != choices[s][name]).mean()
            acc = (rank[i, idx] == n - 2).mean()
            print(n, name, *(f"{v:.6f}" for v in (acc, diff(p), diff("hi") - diff("lo"), x[i, idx].mean())))
            if n == 3 and name == "N H":
                assert acc == 1
            if name == "S H=A":
                assert diff(p) == diff("lo") == diff("hi") == 0


def project(n, seeds):
    grid.cache_clear()
    add_teachers(n)
    if n == 4:
        top = quad(lambda x: 4 * ndtr(x) ** 3 * exp(-x * x / 2) / sqrt(2 * pi), -12, 12)[0]
        alpha = (terms(n)[0] + top) / 6
    for i in range(256):
        x, t, _ = grid(n, SOBOL + i)
        t["HN"], t["AN"] = t["sum"], t["additive"]
        if n == 4:
            t["HE"] = t["quadratic"]
            t["HR"] = t["quadratic"] - t["linear"]
            t["HS"] = alpha * center(x)
            p, q = ndtr(x), ndtr(-x)
            t["AR"] = 4 * center(p * q * q)
            t["AE"] = (t["AN"] + t["AR"]) / 2
            t["AS"] = 4 / 3 * center((p**3 + 3 * q * p * p) / 2)
            for part in "AH":
                for a, s in zip("ES", (1, -1)):
                    v = t[part + a]
                    np.testing.assert_allclose(v[:256], s * v[256:], rtol=0, atol=2e-15)
    out = {}
    for d in WIDTHS:
        initial = [unpack(flat(initialize(seed, (d, n))), d, n) for seed in seeds]
        for a in arms(n).replace("L", ""):
            for p in "HA":
                out[key(d, n, p + a)] = np.stack(
                    [forecast(w, p + a, [1024, 2048], seed=SOBOL) for w in initial]
                )
    grid.cache_clear()
    return out


def replay(args):
    seed, horizon = args
    return {
        name: v
        for n in LENGTHS
        for name, v in rollout(seed, n, limit=horizon, offset=3000000, only=arms(n).replace("L", "")).items()
    }


def read_metrics(table, col):
    return table[:, COLS.index(col)]


def signs(p, v, initial):
    return ((1 + np.sign(p - initial) * np.sign(v - initial)) / 2).mean(1)


def projected(directory):
    base = Results(directory / f"metrics{MAIN}.npz")
    print(
        "Exploratory H first two harmonics vs A one-position conditional. Same grids. Ratios are model averages."
    )
    prediction = {}
    with np.load(directory / "controls.npz") as ctrl, np.load(directory / "states.npz") as paths:
        for p in "HA":
            for d, n in CELLS:
                for a in arms(n).replace("L", ""):
                    weights = ctrl[key(d, n, p + a)]
                    design = panel(n)
                    table = np.stack([primary(unpack(v, d, n), a, design)[0] for v in weights[:, 1]])
                    t = paths[key(d, n, a)].astype(float)
                    prediction[d, n, a, p] = (
                        signs(weights[:, 0], t[:, TIMES.index(1024)], t[:, 0]),
                        signs(weights[:, 1], t[:, TIMES.index(2048)], t[:, 0]),
                        read_metrics(table, "D"),
                        read_metrics(table, "J"),
                        read_metrics(table, "chosen"),
                    )
    print("N at t1024/2048 sign hits and t2048 D MAE")
    for n in LENGTHS:
        errors = {}
        for p in "HA":
            z = [np.stack(prediction[d, n, "N", p][:3]) for d in WIDTHS]
            for d, arr in zip(WIDTHS, z):
                arr[2] = abs(arr[2] - base.at(d, n, "N", 2048, "D"))
            errors[p] = np.mean(z, 0)
            print("  n", n, p, *(f"{a.mean():.6f}" for a in errors[p]))
        for idx, col in enumerate(("sign 1024 H-A", "sign 2048 H-A", "D MAE A-H")):
            delta = base.mean((errors["H"][idx] - errors["A"][idx]) * (1 if idx < 2 else -1))
            row(f"n{n} {col}", delta, over=0 if n == 3 else None, under=0 if n == 10 and idx == 0 else None)
    for a, b in ("NR", "SE"):
        for j, col in enumerate(("J", "chosen"), start=3):
            print(f"n4 {a}-{b} {col} t2048 actual, full, H, A, mean and MAE by paired start and width")
            y = np.stack([base.at(d, 4, a, 2048, col) - base.at(d, 4, b, 2048, col) for d in WIDTHS])
            full = np.stack([base.at(d, 4, a, "F", col) - base.at(d, 4, b, "F", col) for d in WIDTHS])
            for p, x in [("actual", y), ("full", full)] + [
                (p, np.stack([prediction[d, 4, a, p][j] - prediction[d, 4, b, p][j] for d in WIDTHS]))
                for p in "HA"
            ]:
                print(f"  {p:<6} {x.mean():.6f} {abs(x - y).mean():.6f}")


def alternative(directory):
    with (
        np.load(directory / "repeat.npz") as other,
        np.load(directory / "states.npz") as orig,
        np.load(directory / "forecast.npz") as pred,
    ):
        m, steps, _ = other[key(4, 3, "N")].shape
        print(
            "Exploratory repeat, batches seed+3000000, unchanged n4 coin, PCG64 952110+n. First",
            m,
            "through",
            TIMES[steps - 1],
        )
        actual = {}
        for d, n in CELLS:
            design = panel(n, MAIN + 10)
            for a in arms(n).replace("L", ""):
                name = key(d, n, a)
                for t in [2048] + ([4096] if steps > 4 else []):
                    j = TIMES.index(t)
                    vals = []
                    for i, vec in enumerate(other[name][:, j]):
                        w = unpack(vec.astype(float), d, n)
                        ref = logits(unpack(orig[name][i, j].astype(float), d, n), design[0]).argmax(1)
                        result, _ = primary(w, a, design, reference=ref)
                        vals.append(result)
                    actual[d, n, a, t] = np.stack(vals)
            tr = actual[d, n, "N", 2048]
            D = read_metrics(tr, "D")
            f = [primary(unpack(v, d, n), "N", design)[0] for v in pred[key(d, n, "N")][:m]]
            print(
                f"  {d}x{n} t2048 acc D forecastMAE same vs original",
                *(
                    f"{x:.6f}"
                    for x in (
                        read_metrics(tr, "acc").mean(),
                        D.mean(),
                        abs(read_metrics(np.stack(f), "D") - D).mean(),
                        read_metrics(tr, "same").mean(),
                    )
                ),
            )
        rng = np.random.default_rng(952150)
        ix = rng.integers(m, size=(20000, m))
        avg = lambda x: np.r_[x.mean(), x[ix].mean(1)]
        for a, b in ("NR", "SE"):
            delta = np.mean(
                [
                    read_metrics(actual[d, 4, a, 2048], "J") - read_metrics(actual[d, 4, b, 2048], "J")
                    for d in WIDTHS
                ],
                0,
            )
            row(f"repeat J {a}-{b}", avg(delta))
        if steps > 4:
            for d in WIDTHS:
                n4 = read_metrics(actual[d, 4, "N", 4096], "D")
                n10 = read_metrics(actual[d, 10, "N", 4096], "D")
                row(f"repeat d{d} proper D9-D3 t4096", avg(n10 - n4))
