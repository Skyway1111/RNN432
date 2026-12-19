"""Isolate the largest narrow vs wide differences using independent double precision checks."""

import area
import grid
import numpy as np
import sweep
from audit import plane, sweep_pieces
from resample import Table, stack
from study import CASES, LEVELS, weights

import data


def main():
    data.setup_rank()
    T = Table(
        "outliers",
        "base sigma copy cap narrow wide panel joint contribution knots32 knots64 wide_check",
    )
    f = stack("pred", "y")
    delta = abs(f[..., CASES.index("wide")] - f[..., 0])
    # In each cell audit the worst model plus every absolute difference above 5e-5.
    mask = delta >= 5e-5
    np.put_along_axis(mask, np.argmax(delta, axis=2, keepdims=True), True, axis=2)
    diff = []
    changes = 0
    for b, name in enumerate(data.NAMES):
        ws = weights(b)
        for s, j, g in np.argwhere(mask[b]):
            n = LEVELS[g]
            w = ws[s, j]
            tab = area.geometry(n)
            cap = n * area.LEVEL
            x, a, _ = area.solve(w, tab, cap, detailed=True)
            y, c, _ = area.solve(w, tab, cap, detailed=True, name="wide")
            assert x[0] == f[b, s, j, g, 0] and y[0] == f[b, s, j, g, CASES.index("wide")]
            part = ((a[:, :3] - c[:, :3]) * tab[:, 18:21]).sum(1) / tab[:, 21].sum()
            assert abs(part.sum() + y[0] - x[0]) < 1e-12
            h = int(abs(part).argmax())
            row = tab[h : h + 1]
            counts = []
            for mode in ("sheet", "wide"):
                t, _, _ = area.solve(w, row, cap, name=mode)
                counts.append(int(t[10]))
            if row[0, 15] > 0:
                q = plane(row[0], sweep_pieces(w, row[0]))
            else:
                q = sweep.sweep(
                    data.as_tuple(w), row[:, :10], row[:, 10:13].astype(np.int32), high=grid.HIGH
                )[0, :3]
            residual = abs(q - c[h, :3]).max()
            T.add(
                name,
                data.SIGMAS[s],
                j,
                cap,
                x[0],
                y[0],
                h,
                int(row[0, 15] > 0),
                part[h],
                *counts,
                residual,
            )
            changes += counts[0] != counts[1]
            diff.append(residual)
    print(
        "abs differences >1e-5 and >5e-5",
        int((delta > 1e-5).sum()),
        int((delta > 5e-5).sum()),
        "of",
        delta.size,
        "max",
        delta.max(),
    )
    print(
        "checks",
        len(diff),
        "max independent double discrepancy",
        max(diff),
        "leading panel differing knot counts",
        changes,
    )
    T.write()
    assert max(diff) < 1e-7


if __name__ == "__main__":
    main()
