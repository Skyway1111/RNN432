"""Point estimates and seed-cluster intervals for the registered outcomes."""

from pathlib import Path

import numpy as np
from learn import FIRST, LENGTHS, TIMES, WIDTHS, key, rate
from measure import COLS, MAIN, ROWS

DRAWS = 20000
BOOT = 952150
CELLS = tuple((d, n) for d in WIDTHS for n in LENGTHS)


def interval(x):
    lo, hi = np.quantile(x[1:], [0.025, 0.975])
    return f"{x[0]: .5f} [{lo: .5f},{hi: .5f}]"


def row(label, x, over=None, under=None):
    if not np.isfinite(x).all():
        print(f"  {label:<42} UNDEFINED {np.count_nonzero(~np.isfinite(x))} nonfinite incl resamples")
        return
    status = ""
    if over is not None:
        status = f" >{over:g} " + ("pass" if x[0] > over else "MISS")
    if under is not None:
        status = f" <{under:g} " + ("pass" if x[0] < under else "MISS")
    print(f"  {label:<42} {interval(x)}{status}")


class Results:
    def __init__(self, path):
        with np.load(path) as f:
            self.data = {k: f[k].T for k in f.files}
        self.m = next(iter(self.data.values())).shape[1]
        self.idx = np.random.default_rng(BOOT).integers(self.m, size=(DRAWS, self.m))
        counts = np.zeros((DRAWS + 1, self.m))
        counts[0] = 1
        np.add.at(counts[1:], (np.arange(DRAWS)[:, None], self.idx), 1)
        self.b = counts / self.m

    def at(self, d, n, a, t, column):
        return self.data[f"{key(d, n, a)}_{t}"][COLS.index(column)]

    def mean(self, v):
        return self.b @ np.asarray(v)

    def lowest(self, y, selection):
        k = len(selection) // 4
        order = self.idx[
            np.arange(DRAWS)[:, None], np.argsort(selection[self.idx], axis=1, kind="stable")[:, :k]
        ]
        obs = np.argsort(selection, kind="stable")[:k]
        return np.r_[y[obs].mean(), y[order].mean(1)]

    def loo(self, y, x=None):
        """Repeated seeds stay together as a single held-out identity in the bootstrap."""
        b = self.b
        den = 1 - b
        ybar = ((b @ y)[:, None] - b * y) / den
        pred = ybar
        if x is not None:
            xbar = ((b @ x)[:, None] - b * x) / den
            cov = ((b @ (x * y))[:, None] - b * (x * y)) / den - xbar * ybar
            var = ((b @ (x * x))[:, None] - b * (x * x)) / den - xbar * xbar
            slope = np.divide(cov, var, out=np.zeros_like(cov), where=var > 1e-13)
            pred = np.clip(ybar + slope * (x - xbar), 0, 1)
        return (b * abs(pred - y)).sum(1)

    def natural(self, repeated):
        at, m = self.at, self.mean
        print("H1 First proper cut with group D>.03, t4096. k=2 D=0 identically.")
        for d, n in CELLS:
            if n == 3:
                continue
            z = lambda s, d=d, n=n: at(d, n, "N", 4096, s)
            ds = np.stack([m(z(f"D{k}")) for k in range(3, n)], 1)
            first = np.where((ds > 0.03).any(1), (ds > 0.03).argmax(1) + 3, n)
            print(f"  {d}x{n} D3..{n - 1} means", *(f"{v:.5f}" for v in ds[0]))
            print(
                "    first",
                first[0],
                "bootstrap frequency incl censored at n",
                np.bincount(first[1:], minlength=n + 1)[3:] / DRAWS,
            )
            row(f"{d}x{n} maximal D through k={min(n - 1, 6)}", ds[:, :4].max(1), over=0.03)
            if n == 10:
                row(f"{d}x{n} D9", m(z("D")), over=0.30)
            row(
                f"{d}x{n} change given error", m(z("wrong")) / m(1 - z("acc")), over=0.20 if n == 10 else 0.10
            )
            row(
                f"{d}x{n} D lowest accuracy quarter",
                self.lowest(z("D"), z("select")),
                over=0.20 if n == 10 else 0.03,
            )
        print("H1 Length at each width vs width at either length. L uses the other rate.")
        for mode in ["ARC", ".01", ".02"]:
            arm = {d: "N" if mode == "ARC" or rate(d, "N") == float(mode) else "L" for d in WIDTHS}

            def get(d, n, col, arm=arm):
                return m(at(d, n, arm[d], 4096, col))

            def terminal(d, n):
                return get(d, n, f"D{n}")

            width = np.maximum(*[abs(terminal(16, n) - terminal(4, n)) for n in (3, 10)])
            row(f"{mode} larger |width|, terminal n3/10", width)
            for d in WIDTHS:
                gap = terminal(d, 10) - terminal(d, 3)
                row(f"{mode} d{d} terminal D10-D3", gap, over=0.22)
                row(f"{mode} d{d} terminal gap - larger |width|", gap - width, over=0)
                row(f"{mode} d{d} proper D9-D3 at n10,n4", get(d, 10, "D") - get(d, 4, "D"), over=0.15)
        d9 = lambda t: m(at(16, 10, "N", t, "D"))
        row("16x10 D9 4096-1024", d9(4096) - d9(1024), over=0.05)
        row("16x10 D9 4096-8192", d9(4096) - d9(8192), over=0.04)
        if not repeated:
            print(
                "Bottom quartiles by independent selection panel. n3 uses terminal. Conditional rates pool examples."
            )
            print(
                "d n selection acc range / test acc / D / change|wrong / different wrong|wrong / ties / choice diversity / min acc seed"
            )
            for d, n in CELLS:
                select = at(d, n, "N", 4096, "select")
                order = np.argsort(select, kind="stable")[: self.m // 4]
                low = lambda name, d=d, n=n, order=order: at(d, n, "N", 4096, name)[order].mean()
                acc = low("acc")
                vals = [
                    select[order[0]],
                    select[order[-1]],
                    acc,
                    low("D"),
                    low("wrong") / (1 - acc),
                    low("ww") / (1 - acc),
                    low("tie"),
                    low("div"),
                ]
                print(" ", d, n, *(f"{v:.5f}" for v in vals), FIRST + order[0])
            print(
                "D/(2 error) compares variance shares. Matched selection counts use abs accuracy gap <=.03."
            )
            for d in WIDTHS:
                for n in (3, 4):
                    col10, col = ("D10", "D3") if n == 3 else ("D", "D")
                    large = at(d, 10, "N", 4096, col10)
                    small = at(d, n, "N", 4096, col)
                    share = m(large) / m(2 * (1 - at(d, 10, "N", 4096, "acc"))) - m(small) / m(
                        2 * (1 - at(d, n, "N", 4096, "acc"))
                    )
                    row(f"d{d} n10 minus n{n} variance share", share)
                    gap = at(d, 10, "N", 4096, "select") - at(d, n, "N", 4096, "select")
                    close = abs(gap) <= 0.03
                    print(
                        "    matched starts",
                        close.sum(),
                        "mean D gap",
                        (large - small)[close].mean() if close.any() else "undefined",
                    )
            print("n10 cut trajectories. First Dk>.03 searched over proper cuts, blank if none.")
            for d in WIDTHS:
                for t in TIMES:
                    curve = np.array([at(d, 10, "N", t, f"D{k}").mean() for k in range(3, 11)])
                    first = np.flatnonzero(curve[:-1] > 0.03)
                    print(" ", d, t, str(first[0] + 3) if len(first) else "-", *(f"{v:.5f}" for v in curve))
            print(
                "Exploratory proper D by matched absolute peak .01 minus .02 and width 16 minus 4; n3 terminal"
            )
            for n in LENGTHS:
                for d in WIDTHS:
                    a = "N" if d == 16 else "L"
                    other = "L" if a == "N" else "N"
                    row(f"  n{n} d{d} rate effect", m(at(d, n, a, 4096, "D") - at(d, n, other, 4096, "D")))
                for label, a, b in [(".01", "N", "L"), (".02", "L", "N")]:
                    row(
                        f"  n{n} peak {label} width effect",
                        m(at(16, n, a, 4096, "D") - at(4, n, b, 4096, "D")),
                    )

    def parity(self, repeated):
        def get(a, col, n=4, t=2048):
            return self.mean(np.mean([self.at(d, n, a, t, col) for d in WIDTHS], 0))

        print("H2 Ordered influence J = upper redraw D minus lower redraw D. Equal weight to both widths.")
        nr = get("N", "J") - get("R", "J")
        row("J N-R", nr, over=0.03)
        row("J S-E", get("S", "J") - get("E", "J"), over=0.015)
        row("J E (reflection null)", get("E", "J"))
        row("J N+R (reflection null)", get("N", "J") + get("R", "J"))
        row("raw ordered R-N below minus J N (null)", get("R", "lo") - get("N", "lo") - get("N", "J"))
        row("proper J3 N-R", get("N", "J3") - get("R", "J3"), over=0.01)
        row("ordered D below R-N", get("R", "lo") - get("N", "lo"), over=0.015)
        for a, b in ("NR", "SE"):
            row(f"mean chosen x {a}-{b}", get(a, "chosen") - get(b, "chosen"), over=0.3)
        row("|J| N n3", abs(get("N", "J", 3)), under=0.02)
        row("J N n4", get("N", "J"), over=0.015)
        row("J N n10", get("N", "J", 10), over=0.03)
        restored = get("N", "J", t=4096) - get("R", "J", t=4096)
        row("J N-R after restoration", restored)
        row("half |N-R| at 2048 minus |N-R| at 4096", 0.5 * abs(nr) - abs(restored), over=0)
        if not repeated:
            print("Diagnostics t2048, matched own accuracy uses each training teacher at test")
            for a, b in ("NR", "SE"):
                for field in ("own", "acc", "tie", "D", "lo3", "hi3"):
                    row(f"{field} {a}-{b}", get(a, field) - get(b, field))
            for d in WIDTHS:
                for a, b in ("NR", "SE"):
                    diff = lambda col, d=d, a=a, b=b: self.mean(
                        self.at(d, 4, a, 2048, col) - self.at(d, 4, b, 2048, col)
                    )
                    row(f"d{d} J {a}-{b}", diff("J"))
                    row(f"d{d} proper J3 {a}-{b}", diff("J3"))

    def predictions(self, repeated):
        print("H3 t2048 D at k=max(3,n-1). LOO intercept or clipped linear regression per (d,n).")
        errors = []
        wrong = []
        for d, n in CELLS:
            z = lambda col, t=2048, d=d, n=n: self.at(d, n, "N", t, col)
            y, f = z("D"), z("D", "F")
            base = [
                self.mean(abs(f - y)),
                self.loo(y),
                self.loo(y, z("acc")),
                self.mean(abs(z("uniformD") - y)),
                self.mean(abs(z("rankD") - y)),
            ]
            if not repeated:
                base.extend([self.mean(abs(z("D", 0) - y)), self.mean(abs(z("D", 1024) - y))])
            errors.append(base)
            wrong.append(
                [self.mean(v) for v in (z("errsame"), z("rankerr"), z("condrank"), 1 - z("acc"), z("same"))]
            )
            print(
                f"  {d}x{n} D MAE forecast, LOO, LOO(acc), uniform, rank"
                + (", initial, measured 1024" if not repeated else ""),
                *(f"{v[0]:.5f}" for v in base),
            )
        f, avg, ols, uniform, rank, *early = np.mean(errors, 0)
        row("D forecast MAE", f, under=0.045)
        row("D LOO mean MAE - forecast", avg - f, over=0.01)
        row("D LOO(acc) MAE - forecast", ols - f, over=0.005)
        row("D uniform-error MAE", uniform)
        row("D rank-law MAE", rank)
        if early:
            row("D initial-state MAE", early[0])
            row("D persistence 1024 MAE", early[1])
        delta = []
        for d in WIDTHS:
            j = lambda t, d=d: self.at(d, 4, "N", t, "J") - self.at(d, 4, "R", t, "J")
            target = j(2048)
            delta.append((self.loo(target), self.mean(abs(target - j("F")))))
        m, f = np.mean(delta, 0)
        row("J N-R forecast MAE", f)
        row("J N-R LOO mean MAE - forecast", m - f, over=0)
        h, r, cond, e, same = np.mean(wrong, 0)
        row("N forecast same choice", same)
        row("N forecast agreement on errors", h / e)
        row("N rank control agreement on errors", r / e)
        row("N forecast - rank on errors", (h - r) / e, over=0)
        row("N oracle knows wrong, rank only", cond / e)
        if not repeated:
            for (d, n), (h, r, cond, e, same) in zip(CELLS, wrong):
                print(
                    f"  {d}x{n} same / same on wrong / rank / wrong-aware rank",
                    *(f"{v:.5f}" for v in (same[0], h[0] / e[0], r[0] / e[0], cond[0] / e[0])),
                )

    def tables(self):
        print("Means over seeds. D k=max(3,n-1), T terminal. Right/wrong are conditional.")
        print(
            "d n arm t  acc tie D T D3 strict right wrong ww|error D/2err div rankD uniformD own chosen lo hi J lo3 hi3 J3"
        )
        for d, n in CELLS:
            for a in "NLRES" if n == 4 else "NL":
                for t in TIMES if a == "N" else TIMES[1:-1]:
                    z = lambda col, d=d, n=n, a=a, t=t: self.at(d, n, a, t, col).mean()
                    e = 1 - z("acc")
                    values = [
                        z("acc"),
                        z("tie"),
                        z("D"),
                        z(f"D{n}"),
                        z("D3"),
                        z("strict"),
                        z("right") / z("acc"),
                        z("wrong") / e,
                        z("ww") / e,
                        z("D") / (2 * e),
                    ]
                    values += [
                        z(col) for col in ("div", "rankD", "uniformD", "own", "chosen", "lo", "hi", "J")
                    ]
                    if n == 4:
                        values.extend(z(col) for col in ("lo3", "hi3", "J3"))
                    print(d, n, a, t, *(f"{v:.5f}" for v in values))
        print(
            "Per-start N t4096 counts. Each block is right/D/D given wrong numerator/wrong-to-different-wrong/terminal D."
        )
        print("seed", *(f"{d}x{n}" for d, n in CELLS))
        for i in range(self.m):
            values = []
            for d, n in CELLS:
                cols = ("acc", "D", "wrong", "ww", f"D{n}")
                values.append("/".join(str(round(ROWS * self.at(d, n, "N", 4096, col)[i])) for col in cols))
            print(FIRST + i, *values)


def report(directory):
    print("All starts retained. Conditions measured on common iid Gaussian inputs.")
    print(
        f"Bootstrap PCG64 {BOOT} {DRAWS} paired seeds; pointwise 95%, conditional on test panels. Point cutoffs."
    )
    print("Independent selection/rank calibration panel 952120+n. No error or performance exclusions.")
    for base in (MAIN, MAIN + 10):
        print(f"\nEvaluation PCG64 {base}+n, N={ROWS}")
        r = Results(Path(directory) / f"metrics{base}.npz")
        print("Training seeds", FIRST, "through", FIRST + r.m - 1)
        repeated = base != MAIN
        r.natural(repeated)
        r.parity(repeated)
        r.predictions(repeated)
        if not repeated:
            r.tables()
