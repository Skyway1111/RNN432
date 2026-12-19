"""Independent compactified interval oracle and held intervention replay."""
import math
import sys
import time

import numpy as np

from design import ROOT, SAMPLES, indices, layout
from probe import direction, drive, flux, mass, models, split, sweep
from study import DOSES, NAMES, arms, response

LD = np.longdouble


def insert(grid, z):
    # Interpolate endpoints at all zero crossings. No slope propagation or recursion.
    i, j = np.nonzero((z[:-1] < 0) & (z[1:] > 0) | (z[:-1] > 0) & (z[1:] < 0))
    if len(i) == 0:
        return grid, z
    h = z[i, j]/(z[i, j]-z[i+1, j])
    extra = grid[i]+h*(grid[i+1]-grid[i])
    pts = np.unique(np.r_[grid, extra])
    k = np.maximum(0, np.searchsorted(grid, pts)-1)
    w = ((pts-grid[k])/(grid[k+1]-grid[k]))[:, None]
    return pts, (1-w)*z[k]+w*z[k+1]


def oracle(w, x, t, u, offset, signs):
    # X=U+y/(1-y). Everything is scaled by 1-y, including the dose.
    a = w[:16].astype(LD)
    r, o = w[16:272].astype(LD).reshape(16, 16), w[272:].astype(LD).reshape(10, 16)
    h = np.zeros(16, dtype=LD)
    for val in x[:t]:
        h = np.maximum(r @ h + a*val, 0)
    grid = np.array([0, 1], dtype=LD)
    b = r @ h + a*u
    first = np.stack([np.r_[b-a*offset, b+a*offset], np.r_[a, a]])
    grid, y = insert(grid, first)
    y = np.maximum(y, 0)
    for k in range(t+1, 10):
        if k == t+1:
            z = np.where(signs > 0, y[:, :16] @ r.T, y[:, 16:] @ r.T)
        else:
            z = y @ r.T
        grid, y = insert(grid, z+(1-grid[:, None])*x[k]*a)
        y = np.maximum(y, 0)
    scores = y @ o.T
    grid, diff = insert(grid, scores-scores[:, t:t+1])
    wins = np.argmax(diff[1:]+diff[:-1], axis=1) == t
    cut = grid[np.flatnonzero(np.diff(np.r_[False, wins, False]))]
    with np.errstate(divide="ignore"):
        return (u+cut/(1-cut)).reshape(-1, 2)


def discrepancy(a, b, u):
    # Alternating endpoints of the symmetric difference, in conditional mass.
    s = math.erfc(u/math.sqrt(2.))
    ends = sorted(math.erfc(float(x)/math.sqrt(2.))/s for x in np.r_[a.ravel(), b.ravel()])
    return sum(y-x for x, y in zip(ends[::2], ends[1::2]))


def subset(d, k):
    return {j: d[j][:, k] if j in ("chosen", "signs") else d[j][k]
            for j in ("x", "t", "u", "z", "ints", "chosen", "signs")}


def symmetry(w, d, rng):
    p = rng.permutation(16)
    s = 2.**rng.integers(-4, 5, size=16)
    a, r, o = split(w)
    alt = np.concatenate([a[p]*s, (r[p][:, p]*s[:, None]/s).ravel(), (o[:, p]/s).ravel()])
    x, t, u, z = (d[k] for k in ("x", "t", "u", "z"))
    h = drive(alt, x, t)
    y = sweep(alt, x, t, u, h)
    q = flux(w, x, t, u, z, d["ints"])
    q2 = flux(alt, x, t, u, h, y)
    errors = [abs(mass(y, u)-mass(d["ints"], u)).max()]
    for j in (0, NAMES.index("row_align")):
        want = response(arms(w, d, .01, j), u)
        alt_d = {**d, "z": h, "chosen": np.argsort(p)[d["chosen"]],
                 "signs": d["signs"][:, :, p]}
        errors.append(abs(want-response(arms(alt, alt_d, .01, j), u)).max())
    return max(errors), abs(q2-q[:, p]).max()


def checks(phase):
    start = time.process_time()
    all_w = models()
    maximum = discrepancy_max = mismatches = count = 0
    finite_errors, transport_errors = [], []
    for i in indices(phase):
        w = all_w[i]
        rng = np.random.default_rng([5156000, i])
        with np.load(layout(phase, i)) as data:
            ix = rng.choice(SAMPLES[phase], 8, replace=False)
            d = subset(data, ix)
            target = data["slopes"][0, 0, ix]
        x, t, u, z = (d[k] for k in ("x", "t", "u", "z"))
        sy = symmetry(w, d, rng)
        maximum = max(maximum, sy[0])
        transport_errors.append(sy[1])
        small = 1.e-7
        finite_errors.extend(abs(response(arms(w, d, small, 0), u)/small-target))
        v = direction(d["chosen"][0])
        jobs = [(d["ints"], np.zeros_like(z), np.ones_like(z))]
        for dose in DOSES:
            for name in ("path", "same", "row_align"):
                signs = d["signs"][0] if name == "row_align" else np.ones_like(z)
                off = dose*(abs(v) if name == "same" else v)
                y, other = arms(w, d, dose, NAMES.index(name))
                jobs.extend([(y, off, signs), (other, -off, signs)])
        for ints, off, signs in jobs:
            for j in range(len(ix)):
                expected = oracle(w, x[j], int(t[j]), u[j], off[j], signs[j])
                err = discrepancy(expected, ints[j], u[j])
                discrepancy_max = max(discrepancy_max, err)
                mismatches += len(expected) != np.isfinite(ints[j, :, 0]).sum()
                count += 1
    print("audit", phase, "seed [5156000,i], 8/model. Independent longdouble digits",
          np.finfo(LD).precision, "lines", count, "interval-count differences", mismatches)
    print("max interval symmetric difference", discrepancy_max,
          "permutation + rescale probability max", maximum, "q max", max(transport_errors))
    print("central derivative 1e-7 absolute deviation n/median/p99/max", len(finite_errors),
          np.quantile(finite_errors, [.5, .99, 1.]), "over 1e-4", np.sum(np.array(finite_errors)>1e-4))
    print("audit CPU", round(time.process_time()-start, 3))
    assert discrepancy_max < 1e-8 and maximum < 1e-8 and max(transport_errors) < 1e-6
    assert np.quantile(finite_errors, .99) < 1e-4


def replay(phase):
    start = time.process_time()
    with np.load(ROOT/f"scores-{phase}.npz") as s:
        gain, magnitude = s["gain"], s["magnitude"]
    w = models()
    error = 0.
    for j, i in enumerate(indices(phase)):
        with np.load(layout(phase, i)) as z:
            d = dict(z)
        for name in ("path", "same", "row_align"):
            k = NAMES.index(name)
            g = response(arms(w[i], d, .01, k), d["u"])
            error = max(error, abs(g.mean()-gain[j, 0, k]),
                        abs(abs(g).mean()-magnitude[j, 0, k]))
    print("replay .01 path, same, row_align all", phase, "max deviation", error,
          "CPU", round(time.process_time()-start, 3))
    assert error < 1e-12


if __name__ == "__main__":
    checks(sys.argv[1])
    replay(sys.argv[1])
