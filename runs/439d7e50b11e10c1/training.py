"""Conditional components of the archived task error. Paired inputs, fixed networks."""

import numpy as np

from compact import optimal
from curves import load, NAMES, task, redraw
from measure import attribution, mean_ci, ratio


def role_mass(c, target):
    # Joint mass of true branch L/M/H and predicted role second/new/max/lower.
    roles = c.y[:, :, None] == target.y[:, None, :]
    roles = np.dstack([roles, ~roles.any(axis=2)])
    lo = np.pad(c.p[:, :-1], ((0, 0), (1, 0)))
    start = np.pad(target.p[:, :-1], ((0, 0), (1, 0)))
    overlap = np.maximum(
        0, np.minimum(c.p[:, :, None], target.p[:, None]) - np.maximum(lo[:, :, None], start[:, None])
    )
    return np.einsum("nij,nik->njk", overlap, roles)


def branches(w, x, y, target):
    c, d = w.responses(x), w.responses(y)
    mass = (role_mass(c, target) + role_mass(d, target)) / 2
    ix = np.arange(3)
    mass[:, ix, ix] = 0
    e = mass.sum(axis=2)
    v = np.stack(attribution(c, d, target, c.distance(d))[:3], axis=1) / 2
    np.testing.assert_allclose(e.sum(axis=1), (c.distance(target) + d.distance(target)) / 2, atol=1e-12)
    assert (e >= v - 1e-12).all()
    return e, v, mass


def training(seed, n, names=NAMES[1:]):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 9))
    y = redraw(x, rng.random((n, 7)), 9, 2)
    t = task(x)
    opt = optimal(t, t, 0)[0]
    np.testing.assert_allclose(opt[:, 1], np.diff(t.p, prepend=0.0, axis=1).min(axis=1), atol=1e-12)
    assert abs(opt[:, 2]).max() < 1e-12
    print(
        f"EXPLORATORY PCG64={seed} n={n}. Ideal task best one-cut D",
        mean_ci(opt[:, 1]),
        f"analytic={5 * (1 - 3**-8):.7f}%",
    )
    print("s2 26→27 decreases by branch (L/M/H), unconditional pp, paired.")
    a, b = (branches(load("s2", 2**k), x, y, t) for k in (26, 27))
    e, v, mass = (f - g for f, g in zip(a, b))
    print(
        "  E,V,B decreases",
        *(mean_ci(r.sum(axis=1)) for r in (e, v, e - v)),
        "B share",
        ratio((e - v).sum(axis=1), e.sum(axis=1)) + "%",
    )
    for i, label in enumerate("LMH"):
        print(
            " ",
            label,
            "E,V,B",
            *(mean_ci(r[:, i]) for r in (e, v, e - v)),
            "wrong-role second/new/max/lower",
            *(mean_ci(r) for r in mass[:, i].T),
        )
    print(
        "Nested approximation, repeated on development archive. E = move cuts + change old IDs +",
        "free tags + residual (arbitrary k=2). Then D(k=1),D(k=1)-D(k=2).",
    )
    for name in names:
        stages = {}
        for k in (0, *range(20, 31)):
            w = load(name, 2**k if k else 0)
            fit, err, _ = optimal(w.responses(x), t, 0)
            one, free, tasktags, old = fit[:, 1], fit[:, 2], fit[:, 6], fit[:, 7]
            stages[k] = np.stack([err, err - tasktags, tasktags - old, old - free, free, one, one - free])
            print(name, k, *(mean_ci(r, digits=2) for r in stages[k]))
        for a, b in [(24, 30), (26, 27)] if name == "s2" else [(24, 30)]:
            delta = stages[a] - stages[b]
            print(" ", name, f"{a}->{b} decreases", *(mean_ci(v) for v in delta), flush=True)
