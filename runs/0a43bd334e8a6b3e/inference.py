"""Cluster-resampled ratios of pooled means. One row per training start."""

from functools import cache
from pathlib import Path
import os
import numpy as np

from cohorts import STARTS, M, LEVELS, names, read, OUT, resize
from center import CAPS

B = np.array(CAPS)
N = B // 2880
BOOT = 20000
ROOT = Path(os.environ.get("TABLE_DIR", OUT / "tables"))
TABLES = {}


def row(name, **values):
    target = TABLES.setdefault(name, [])
    if target:
        assert tuple(target[0]) == tuple(values)
    target.append(values)


def write():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, rows in TABLES.items():
        with (ROOT / f"{name}.tsv").open("w") as f:
            print(*rows[0], sep="\t", file=f)
            for r in rows:

                def show(z):
                    return (
                        format(z, ".10g")
                        if isinstance(z, (float, np.floating))
                        else str(z)
                    )

                print(*(show(v) for v in r.values()), sep="\t", file=f)


@cache
def draws(g, n=STARTS):
    rng = np.random.default_rng([2438000, g])
    if g >= 100:
        rng = np.random.default_rng([2438100, g - 100])
    ix = rng.integers(0, n, (BOOT, n))
    ix += n * np.arange(BOOT)[:, None]
    return np.bincount(ix.ravel(), minlength=BOOT * n).reshape(BOOT, n).astype(float)


def means(g, x):
    n = len(x)
    model = x.reshape(n, -1)
    return (draws(g, n) @ model / n).reshape(BOOT, *x.shape[1:])


def band(p, q):
    p = np.asarray(p)
    q = np.asarray(q)
    assert np.isfinite(p).all() and np.isfinite(q).all() and q.shape == (BOOT, *p.shape)
    se = q.std(0, ddof=1)
    z = np.divide(abs(q - p), se, where=se != 0, out=np.zeros_like(q))
    c = np.quantile(z.reshape(BOOT, -1).max(1), 0.95)
    return np.stack([p, p - c * se, p + c * se], -1)


def interval(g, num, den):
    den = np.asarray(den)
    q = means(g, num)
    if den.ndim == 0:
        return band(num.mean(0) / den, q / den)
    assert num.shape[0] == den.shape[0]
    p = num.mean(0) / den.mean(0)
    return band(p, q / means(g, den))


def brief(v):
    return np.array2string(
        np.asarray(v),
        precision=4,
        max_line_width=132,
        floatmode="fixed",
        suppress_small=False,
    )


def timing(g):
    data = [read(f"wall{g}_{n}") for n in LEVELS]
    sizes = np.array(
        [[[d[f"paid{s}{a}"] for d in data] for s in range(2)] for a in range(2)]
    )
    raw = np.stack([[d[f"ns{s}0"] for d in data] for s in range(2)])
    paid = sizes.copy()
    for a, s, k in np.ndindex(sizes.shape[:3]):
        d = data[k]
        key = f"{s}{a}"
        match = d["match" + key]
        np.testing.assert_array_equal(match, resize(d["second" + key], d["mid" + key]))
        paid[a, s, k] = np.maximum(match, resize(match, d["ns" + key]))
    np.testing.assert_array_equal(paid[0], sizes[0])
    return paid, raw, sizes


class Study:
    def __init__(self, g):
        self.g = g
        self.label = ["held", "replica", "clean"][g]
        self.ids = names(g)
        records = [read(f"f{g}_{n}") for n in LEVELS]
        self.y = np.stack([a["pred"] for a in records], 3)
        self.work = np.stack([a["work"] for a in records], 3)
        self.extra = np.stack([a["live"] for a in records], 3)
        self.area = np.stack([a["area"] for a in records], 3)
        truth = read(f"truth{g}")
        count = self.R = 2 * int(truth["half"])
        self.parts = truth["halves"] / (count / 2)
        self.p = self.parts.mean(-1)
        self.v = self.p * (1 - self.p) * count / (count - 1)
        assert self.p.shape == (STARTS, len(self.ids), M[g])
        self.e = self.y - self.p[..., None, None]
        self.loss = self.e**2 - self.v[..., None, None] / count
        self.L = self.loss.mean(2)
        self.split = (
            (self.y - self.parts[..., 0, None, None])
            * (self.y - self.parts[..., 1, None, None])
        ).mean(2)
        self.iid = self.v.mean(2)[..., None] / N
        self.offset = (
            self.e.mean(2) ** 2 - (self.v.mean(2) / count / M[g])[..., None, None]
        )
        self.within = self.L - self.offset
        if g != 2:
            self.paid, self.ns, self.sealed = timing(g)

    def start(self, b, s):
        return b + (2160000 if self.g == 0 or (self.g == 2 and s == 0) else 2322000)

    def counters(self, name, num, den, report=False):
        z = interval(self.g, num, den)
        assert z.shape == (len(self.ids), 4, 3)
        for s, scale in enumerate(self.ids):
            for k, n in enumerate(LEVELS):
                p, l, h = z[s, k]
                row(
                    "bands",
                    group=self.label,
                    family=name,
                    arm=scale,
                    level=n,
                    estimate=p,
                    lower=l,
                    upper=h,
                )
        if report:
            print(
                name,
                "point\n",
                brief(z[..., 0]),
                "low\n",
                brief(z[..., 1]),
                "high\n",
                brief(z[..., 2]),
            )
        return z

    def budget(self, j=0):
        return self.work[..., j, 0]

    def audit(self):
        paired = read(f"paired{self.g}")
        self.xor = paired["xor"] / int(paired["rows"])
        self.sparse = paired["stops"]
        assert self.sparse.shape == (*self.p.shape, 4, 7, 3)
