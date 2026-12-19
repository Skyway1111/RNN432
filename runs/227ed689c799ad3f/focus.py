"""Localize roundoff in the leading panel of the largest narrow vs wide discrepancy."""

import csv
import subprocess

import area
import conditional
import numpy as np
from audit import plane, sweep_pieces
from crossings import motion, states
from study import OFFSET, OUT, weights

import data


def narrow(w, row):
    src = (data.HERE / "audit.cc").read_text().replace("#define WIDE", "")
    path = data.TMP / "narrow.so"
    subprocess.run(
        [
            "g++",
            "-x",
            "c++",
            "-O3",
            "-std=c++17",
            "-march=native",
            "-mprefer-vector-width=512",
            "-ffp-contract=fast",
            "-fno-math-errno",
            "-fPIC",
            "-shared",
            "-",
            "-o",
            str(path),
        ],
        input=src,
        text=True,
        cwd=data.HERE,
        check=True,
    )
    f = data.native(path, "pieces", (data.P, data.P, data.P, data.I), data.I)
    p = np.empty((512, 32))
    m = f(w.ctypes.data, row.ctypes.data, p.ctypes.data, len(p))
    assert m > 0
    return p[:m]


def intervene(w, row, p, q, value, scale):
    k = int(row[12])
    if row[15] == 0:
        return
    dx = motion(row[None])[0]
    z, _ = states(w, row[:k], dx[:k])
    f, _ = states(w.astype(np.float32), row[:k].astype(np.float32), dx[:k].astype(np.float32))
    changes = np.argwhere((z[:, 0] > 0) != (f[:, 0] > 0))
    xx = np.repeat(row[None, :10], len(p), axis=0)
    xx[:, k] = p[:, :2].mean(1)
    _, s = states(w, xx, dx)
    np.testing.assert_allclose(s, p[:, 22:], rtol=0, atol=1e-8)
    for t, r in changes:
        print(
            "prefix sign change time, unit, 64, 32, t slope",
            t,
            r,
            z[t, 0, r],
            f[t, 0, r],
            z[t, 1, r],
        )
        _, g = states(w, xx, dx, flip=(t, r))
        v = p.copy()
        v[:, 22:] = g
        print(
            "double derivative mask intervention",
            value(v) - value(p),
            "max abs slope discrepancy from narrow",
            abs(q[:, 22:] - g).max(),
        )
    data.setup_rank()
    conditional.STRATA = 4096
    exact, _ = conditional.panels(w, np.stack([row, area.geometry(1)[-1]]), [OFFSET + 7100])
    print(
        "joint panel weighted contribution wide, narrow, exact halves",
        value(p),
        value(q),
        exact[:, 0] @ scale,
    )


def main():
    with open(OUT / "outliers.tsv") as f:
        peak = max(
            csv.DictReader(f, delimiter="\t"),
            key=lambda r: abs(float(r["wide"]) - float(r["narrow"])),
        )
    b = data.NAMES.index(peak["base"])
    s = list(data.SIGMAS).index(float(peak["sigma"]))
    w = weights(b)[s, int(peak["copy"])]
    tab = area.geometry(int(peak["cap"]) // area.LEVEL)
    row = tab[int(peak["panel"])]
    p = sweep_pieces(w, row)
    q = narrow(w, row)
    print("leading discrepancy", peak)
    if len(p) != len(q):
        print("knot count changed", len(p) - 1, len(q) - 1)
        return
    scale = row[18:21] / tab[:, 21].sum()

    def value(x):
        return plane(row, x) @ scale

    intervene(w, row, p, q, value, scale)
    r = p.copy()
    pieces = [value(r)]
    # Change endpoints while retaining the same physical score lines on the corresponding slabs.
    r[:, 2:12] += (q[:, :1] - p[:, :1]) * p[:, 12:22]
    r[:, :2] = q[:, :2]
    pieces.append(value(r))
    for j in (2, 12, 22):
        r[:, j : j + 10] = q[:, j : j + 10]
        pieces.append(value(r))
    print(
        "sequential contribution of endpoints, central scores, X slopes, transverse slopes",
        np.diff(pieces),
    )
    print("sum reconstructed", pieces[-1] - pieces[0], "published row", peak["contribution"])
    v = np.array([value(y[None]) - value(x[None]) for y, x in zip(q, p)])
    h = abs(v).argmax()
    print(
        "largest slab delta",
        v[h],
        "bounds wide",
        p[h, :2],
        "narrow",
        q[h, :2],
        "max abs slope and t differences",
        abs(q[h, 12:22] - p[h, 12:22]).max(),
        abs(q[h, 22:] - p[h, 22:]).max(),
    )
    print(
        "max absolute shifts by column group",
        [
            (k, float(abs(q[:, lo:hi] - p[:, lo:hi]).max()))
            for k, lo, hi in [("x", 0, 2), ("z", 2, 12), ("s", 12, 22), ("v", 22, 32)]
        ],
    )


if __name__ == "__main__":
    main()
