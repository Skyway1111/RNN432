"""Match the history of a different learning-rate schedule in three coordinates.
Finding: research/findings/schedule.md
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

from az import centers, overlap, response, step_order
from experiments.gate_noise import policy
from experiments.gate_overlap import Paired
from experiments.step_order import AGE, FORK, TOTAL, rates

DATA = Path(__file__).resolve().parents[1]/"results/experiments/schedule_memory.npz"
PRE = [32768, 131072, 139264, 196608, FORK]
POST = [FORK+2048, 393216, 524288, 786432, TOTAL]
LABELS = "NRHFUVZBLKXT"


def forecast(states, block, taps=(TOTAL,)):
    opts = np.tile(np.array(policy(), float), (len(states), 1))
    f = centers.forecast(states, FORK, opts, [t-FORK for t in taps], "full", block)
    assert np.all(f.valid)
    return f.weights(states[:, 0])


def coordinates(state):
    theta = centers.pack(state, FORK)[0]
    a, b, _, _ = centers.coord(theta)
    return np.column_stack([np.log(theta[:, :2]), np.log(a/b)])


def set_coords(state, x):
    """Vary log gains and log slope odds at fixed cutoffs, overlap heights and total slope."""
    theta = centers.pack(state, FORK)[0]
    a, b, height, cut = centers.coord(theta)
    theta[:, :2] = np.exp(x[:, :2])
    f = expit(x[:, 2])
    u = centers.rebuild(theta, (a+b)*f, (a+b)*(1-f), height, cut)
    out = state.copy()
    out[:, 0] = centers.expand(state[:, 0], u)
    return out


def project(base, donor, future, fraction):
    """Local Gauss-Newton minimization against the present or forecast donor weights."""
    x = coordinates(donor)
    d = 3 if fraction else 2
    if not fraction:
        x[:, 2] = coordinates(base)[:, 2]
    steps = np.zeros((d+1, 3))
    steps[1:, :d] = np.eye(d)*1e-5

    def goal(z):
        return forecast(z, 2048)[:, 0] if future else z[:, 0]

    target = goal(donor)
    for _ in range(2 if future else 5):
        trial = set_coords(base.repeat(d+1, axis=0), (x[:, None]+steps).reshape(-1, 3))
        y = goal(trial).reshape(len(x), d+1, 10)
        j = (y[:, 1:]-y[:, :1])/1e-5
        normal = j @ j.transpose(0, 2, 1)+1e-7*np.eye(d)
        dx = np.linalg.solve(normal, j @ (target-y[:, 0])[..., None])
        x[:, :d] += dx[..., 0].clip(-.3, .3)
    return set_coords(base, x)


def forks(base, donor):
    p, q = [centers.pack(u, FORK)[0] for u in (base, donor)]
    a, b, height, cut = centers.coord(p)
    u, v, other, _ = centers.coord(q)
    scale = donor[:, 0, :2]/base[:, 0, :2]

    def replace(copy_gain=False, copy_total=False):
        theta = p.copy()
        if copy_gain:
            theta[:, :2] = q[:, :2]
        f = a/(a+b) if copy_total else u/(u+v)
        total = u+v if copy_total else a+b
        z = centers.rebuild(theta, f*total, (1-f)*total, other if copy_total else height, cut)
        new = base.copy()
        new[:, 0] = centers.expand(base[:, 0], z)
        return new

    fraction = replace()
    readout = base.copy()
    readout[:, 0, 6:] = donor[:, 0, 6:]
    arms = [base, donor, step_order.scale(base, scale), fraction, step_order.scale(fraction, scale),
            replace(copy_gain=True), replace(copy_total=True), readout]
    for future in (False, True):
        for free in (False, True):
            arms.append(project(base, donor, future, free))
    return np.stack(arms, 1)


def check(d):
    np.testing.assert_array_equal(d["seeds"], 3340000+np.flatnonzero([overlap.eligible(u[0]) for u in d["initial"]]))
    assert d["names"].item() == LABELS and d["valid"].all()
    arms = d["arms"]
    q = overlap.solve(arms[:, :, 0].reshape(-1, 10))
    cut = q["cut"].reshape(len(arms), -1, 2)
    idx = [LABELS.index(k) for k in "HFUVZLKXT"]
    np.testing.assert_allclose(cut[:, idx]-cut[:, :1], 0., atol=1e-12)
    print("Enrolled", len(arms), "of", len(d["initial"]), "starts. All nine constrained edits preserve both boundaries.")


def replay(d, index):
    s = int(d["seeds"][index])
    start = next(overlap.checkpoints(s, [AGE]))
    np.testing.assert_array_equal(start, d["initial"][s-3340000])
    z = np.stack([start, start])
    rng = np.random.default_rng([s, 1])
    for i, (_, h, bad, _) in enumerate(step_order.follow(z, AGE, rates()[:FORK-AGE, :2], PRE, rng)):
        assert not bad.any()
        error = 1-overlap.solve(h[1:, :, 0].reshape(-1, 10))["first"].reshape(-1, 2)
        np.testing.assert_allclose(error.mean(0), d["early"][index, i], atol=1e-15)
        z = h[-1]
    design = forks(z[:1], z[1:])[0]
    np.testing.assert_allclose(design, d["arms"][index], atol=1e-12, rtol=1e-11)
    pred = forecast(design, 1024, POST).transpose(1, 0, 2)
    np.testing.assert_allclose(pred, d["forecast"][index], atol=1e-10, rtol=1e-10)
    rng = np.random.default_rng([s, 2])
    lr = response.rates(2, FORK, TOTAL-FORK)[:, None]
    for i, (step, h, bad, _) in enumerate(step_order.follow(d["arms"][index], FORK, lr, POST, rng)):
        assert not bad.any()
        np.testing.assert_array_equal(h[-1, :, 0], d["observed"][index, i])
        print("Verified", s, step, "all", len(design), "branches", flush=True)


def score(d):
    ci = Paired(len(d["seeds"]), np.random.default_rng(3340200))
    at, end, pred = d["arms"][:, :, 0], d["observed"][:, -1], d["forecast"][:, -1]
    for i in (1, 2):
        ci.show(f"risk ratio {PRE[i]}", ci.ratio(d["early"][:, i, 1], d["early"][:, i, 0]))

    def distance(w):
        return ((w-w[:, 1:2])**2).sum(-1)

    initial, final = map(distance, (at, end))
    for i, k in enumerate(LABELS[2:], 2):
        ci.show(k+" / ordinary final distance", ci.ratio(final[:, i], final[:, 0]))
    for label, z in [("fork", initial), ("final", final)]:
        ci.show("T / K at "+label, ci.ratio(z[:, -1], z[:, -3]))
    ci.show("T / X at final", ci.ratio(final[:, -1], final[:, -2]))
    print("T worst individual ratio", np.max(final[:, -1]/final[:, 0]))
    slopes = (end[..., 6:8]-end[..., 8:])*end[..., :2]
    f = np.sum(slopes*(end[..., :2] > 0), -1)/slopes.sum(-1)
    err = distance(f[..., None])
    for k in "FHXT":
        ci.show("slope fraction "+k, ci.ratio(err[:, LABELS.index(k)], err[:, 0]))
    y, x, keep = (w-w[:, :1] for w in (end, pred, at))
    for label, ix in [("reversal", 1), ("ten edits", slice(2, None))]:
        loss = (y[:, ix]-x[:, ix])**2
        ci.show(label+" / no effect", ci.ratio(loss, y[:, ix]**2))
        ci.show(label+" / persistence", ci.ratio(loss, (y[:, ix]-keep[:, ix])**2))
    e = (x[:, -1]-x[:, 1])-(y[:, -1]-y[:, 1])
    ci.show("T residual prediction / T-R", ci.ratio(e**2, (y[:, -1]-y[:, 1])**2))


if __name__ == "__main__":
    with np.load(DATA) as z:
        data = dict(z)
    check(data)
    if len(sys.argv) == 3 and sys.argv[1] == "--replay":
        replay(data, int(sys.argv[2]))
    else:
        score(data)
