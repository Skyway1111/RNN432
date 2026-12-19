"""No measured target probabilities are opened here."""

import sys
from time import process_time

import area
import numpy as np
from select_rule import OMITTED
from study import (
    CASES,
    HIGH,
    HIGH_CASES,
    LEVELS,
    NC,
    NH,
    NL,
    lattice,
    points,
    raw,
    save,
    weights,
    whole,
)

import data


def forecast(ws, n, b, high=False):
    cap = n * area.LEVEL
    names = HIGH_CASES if high else CASES
    shape = (*ws.shape[:-1], len(names))
    y = np.empty(shape)
    c = np.empty(shape, np.int32)
    done = np.full(shape, -1, np.int32)
    detail = []

    def add(label, value, cost, rows=-1):
        j = names.index(label)
        y[..., j] = value
        c[..., j] = cost
        done[..., j] = rows

    t = area.geometry(n)
    modes = (
        [("area", 0), ("center", 4)]
        if high
        else [
            ("area", 0),
            ("center", 4),
            ("fixed", 1),
            ("stationary", 3),
            ("two_slices", 5),
            ("whole", 0),
            ("whole_center", 4),
            ("raw", 0),
            ("wide", 0),
            ("direct", 0),
        ]
    )
    for label, mode in modes:
        tab = raw(n) if label == "raw" else whole(n) if label.startswith("whole") else t
        kernel = label if label in ("wide", "direct") else "sheet"
        out, _, _ = area.solve(ws, tab, cap, mode, name=kernel)
        add(label, out[..., 0], out[..., 1], out[..., 2])
        if label == "area":
            detail = out[..., 1:].astype(np.int32)
    if not high:
        for label, index in [("neutral", (0, 0, 0, 0)), ("omit", OMITTED[b])]:
            out, _, _ = area.solve(ws, area.geometry(n, index), cap)
            add(label, out[..., 0], out[..., 1], out[..., 2])
        a, _ = points(ws, n)
        add("stagger", a[..., 0], a[..., 1], a[..., 2])
    alt, spent = data.controls(ws, cap)
    for k, label in enumerate(("gap", "rank")):
        add(label, alt[..., k], spent[..., k])
    add("lattice", *lattice(ws, n))
    assert np.all((y >= 0) & (y <= 1) & (c > 0) & (c <= cap))
    return y, c, done, detail


def layouts(ws):
    y, c = [], []
    for j in range(12):
        index = (j, j, j, j)
        v = []
        for n in LEVELS:
            tab = area.geometry(n, index)
            out, _, _ = area.solve(ws, tab, n * area.LEVEL)
            v.append(out[..., :2])
        tmp = np.stack(v, -2)
        y.append(tmp[..., 0])
        c.append(tmp[..., 1].astype(np.int32))
    return np.stack(y, -1), np.stack(c, -1)


def conditional(ws, n=8):
    tab = area.geometry(n)
    parts = []
    for mode in (0, 4, 1, 3, 5):
        out, v, _ = area.solve(ws, tab, n * area.LEVEL, mode, detailed=True)
        assert (out[..., 2] == len(tab)).all()
        parts.append(v[..., :3])
    out, v = points(ws, n, True)
    if not (out[..., 2] == len(tab)).all():
        raise ArithmeticError("incomplete conditional point rule")
    return np.stack([*parts, v], -3)


def batch(b):
    ws = weights(b)
    t = process_time()
    print("base", b, data.NAMES[b], data.digest(ws), flush=True)
    main = []
    for n in LEVELS:
        u = forecast(ws, n, b)
        main.append(u)
        print(
            "cap completed",
            n,
            u[1][..., 0].max(),
            "min done per method",
            u[2].min((0, 1)),
            "cpu",
            round(process_time() - t, 2),
            flush=True,
        )
    y, c, done, detail = [np.stack(v, 2) for v in zip(*main)]
    alt, paid = layouts(ws[:, :NL].copy())
    cond = conditional(ws[:, :NC].copy())
    digest = np.array([data.digest(cond)])
    save(
        f"pred{b}",
        y=y,
        c=c,
        done=done,
        detail=detail,
        alt=alt,
        paid=paid,
        cond=digest,
        weights=np.array([data.digest(ws)]),
    )
    print("main seconds", round(process_time() - t, 3), flush=True)


def highcaps(b):
    ws = weights(b)[:, :NH].copy()
    t = process_time()
    results = []
    for n in HIGH:
        results.append(forecast(ws, n, b, True))
        print("high n", n, "base", b, "cpu", round(process_time() - t, 2), flush=True)
    y, c, done, detail = [np.stack(v, 2) for v in zip(*results)]
    save(f"high{b}", y=y, c=c, done=done, detail=detail, weights=np.array([data.digest(ws)]))


if __name__ == "__main__":
    mode = sys.argv[1]
    for j in map(int, sys.argv[2:]):
        if mode in ("main", "both"):
            batch(j)
        if mode in ("high", "both"):
            highcaps(j)
