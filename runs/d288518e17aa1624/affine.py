"""Literal two-branch decoder. Only answer() sees the last value or an edit dose."""
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr

from decoder import GROUPS, rng
from report import simultaneous, table


class Program(NamedTuple):
    detector: np.ndarray
    bias: np.ndarray
    slope: np.ndarray
    units: np.ndarray
    drives: np.ndarray


def best_cut(q):
    """Minimize expected flag errors with two live hinges per branch."""
    def loss(t):
        lower = np.minimum(q, t-q).clip(min=0)
        upper = np.minimum(q-t, 1-q).clip(min=0)
        return sum(np.partition(p, -2, axis=1)[:, :-2].sum(1) for p in (lower, upper))
    # Between consecutive knots this is the minimum of concave functions.
    return np.column_stack([loss(t[:, None]) for t in q.T]).argmin(1)


def prefix(w, past, *, min_flags=False):
    a, r, o = w
    h = np.zeros((len(past), len(a)))
    for value in past.T:
        h = (h @ r.T + value[:, None] * a).clip(min=0)
    drive = h @ r.T
    knots = ndtr(-drive / a)
    if min_flags:
        j = best_cut(knots)
    else:
        # Simulate all isolated pulse delays in parallel.
        trial = np.zeros((len(o)-1, len(a)))
        for v in np.eye(len(o)-1):
            trial = (trial @ r.T + v[:, None] * a).clip(min=0)
        j = np.linalg.norm(1 + trial @ r.T / a, axis=0).argmin()
    threshold = -drive[np.arange(len(drive)), j] / a[j]
    c = ndtr(threshold)[:, None]
    knots = knots[:, None, :]
    low = np.column_stack([c, np.zeros_like(c)])[:, :, None]
    high = np.column_stack([np.ones_like(c), c])[:, :, None]
    use = (knots < (low + high) / 2) == (a > 0)
    ambiguity = np.minimum(knots - low, high - knots).clip(min=0)
    return threshold, drive, use, ambiguity


def compile_maps(w, memory, live, *, weighted=False, edited=None):
    """Keep live hinges, absorb all other coordinates into two affine functions of x."""
    a, _, o = w
    detector, drive, mask, prob = memory
    value = prob.copy()
    if weighted:
        value *= abs(a) * np.linalg.norm(o - o.mean(0), axis=0)
    if edited is not None:
        value[np.arange(len(drive)), :, edited] = np.inf
    units = np.argsort(-value, axis=2)[:, :, :live]
    incl = mask.copy()
    np.put_along_axis(incl, units, False, axis=2)
    bias = (incl * drive[:, None, :]) @ o.T
    slope = (incl * a) @ o.T
    drives = np.take_along_axis(drive[:, None, :], units, axis=2)
    return Program(detector, bias, slope, units, drives)


def answer(w, program, x, dose=None):
    """For edited programs the first reserved hinge receives the threshold shift."""
    a, _, o = w
    ix = np.arange(len(x)), (x <= program.detector).astype(int)
    z = program.bias[ix] + x[:, None] * program.slope[ix]
    units = program.units[ix]
    raw = program.drives[ix] + a[units] * x[:, None]
    if dose is not None:
        raw[:, 0] -= a[units[:, 0]] * dose
    z += np.einsum("ir,jir->ij", raw.clip(min=0), o[:, units])
    return z.argmax(1)


def check(w, i, saved):
    a, _, o = w
    n = 4096
    x = rng(5516500 + i, 0).normal(size=(n, 10))
    memory = prefix(w, x[:, :-1])
    ids = np.arange(n)
    for k, weighted, key in ((0, False, 0), (2, True, 2), (1, False, 4)):
        y = answer(w, compile_maps(w, memory, k, weighted=weighted), x[:, -1])
        native = ((memory[1] + a * x[:, -1:]).clip(min=0) @ o.T).argmax(1)
        truth = np.argpartition(x, -2)[:, -2]
        np.testing.assert_array_equal([(y == native).sum(), ((y == native) & (truth != y)).sum()],
                                      saved[0][i, key, 0, [2, 4]])
    x = rng(5513500 + i, 10).normal(size=(n, 10))
    memory = prefix(w, x[:, :-1])
    target = memory[-1].sum(1).argmax(1)
    program = compile_maps(w, memory, 2, edited=target)
    pred = answer(w, program, x[:, -1])
    d = memory[1] + x[:, -1:] * a
    native = (d.clip(min=0) @ o.T).argmax(1)
    for side, delta in enumerate((-.15, .15)):
        post = answer(w, program, x[:, -1], delta)
        raw = d.copy()
        raw[ids, target] -= a[target] * delta
        after = (raw.clip(min=0) @ o.T).argmax(1)
        switches = native != after
        eq = np.array([switches.mean(), (pred != post).mean(), (switches & (post == after) & (pred == native)).mean()])
        np.testing.assert_array_equal(eq, saved[1][i, 0, side, 2, :3])


def fresh(w, x):
    a, _, o = w
    memory = prefix(w, x[:, :-1])
    t, d, use, _ = memory
    predicted = np.array([answer(w, compile_maps(w, memory, k), x[:, -1]) for k in (0, 1, 2, 4)])
    native = ((d + a * x[:, -1:]).clip(min=0) @ o.T).argmax(1)
    truth = np.argpartition(x, -2)[:, -2]
    rank = np.minimum((x[:, :-1] > x[:, -1:]).sum(1), 2)
    metrics = []
    for y in predicted:
        same = y == native
        metrics.append([len(y), same.sum(), (native != truth).sum(), ((native != truth) & same).sum(),
                        *(v for k in range(3) for v in ((rank == k).sum(), ((rank == k) & same).sum()))])
    # Estimate independent-mask mismatch by all off-diagonal pairs of calibration histories.
    masks = np.packbits(use, axis=-1).view(np.uint16)[:, :, 0]
    rates = [np.mean((rank == 0) != (x[:, -1] > t))]
    for col in masks.T:
        sizes = np.unique(col, return_counts=True)[1]
        rates.append(1 - np.sum(sizes * (sizes - 1)) / (len(col) * (len(col) - 1)))
    return np.array(metrics), np.array(rates)


def report(y, z):
    vals = []
    for panel in range(2):
        for tag, g in zip("AB", GROUPS):
            m = y[panel, g].sum(0)
            for j, age in enumerate(("W", "F")):
                print(panel, tag, age, "selector error, H/L modal-mask disagreement between independent prefixes",
                      z[panel, g, j].mean(0).round(6))
                print("Agreement, same-wrong, H/M/L agreement. By crossing mass only.")
                table(("0", "1", "2", "4"), m[j, :, 1::2] / m[j, :, ::2])
            if panel == 0:
                x = y[panel, g, 1, 2]
                u = z[panel, g, 0, 0] - z[panel, g, 1, 0]
                vals.append((np.column_stack([u, x[:, 1::2]]), np.column_stack([np.ones(len(u)), x[:, ::2]])))
    ci, q = simultaneous(vals, 5513007)
    print("Exploratory simultaneous 95%, 20k, PCG64 5513007. z", round(q, 6))
    table([f"{g} {k}" for g in "AB" for k in ("selector W-F", "2 agree", "2 same wrong", "2 H", "2 M", "2 L")], ci)
