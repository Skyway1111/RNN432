"""Independent checks of screening, stock training, control updates and readout."""
import sys

import numpy as np
import torch
from scipy.special import expit

from az import tiny
from experiments.tiny_forecast import preflight, score
from experiment import (LR, N, OFFSET, advance, batch, edit, gradient, kernel, screen,
                        suffix)
from recount import side


def direct_screen(start, seed):
    run = tiny._kernel()
    rng = np.random.default_rng(seed+OFFSET)
    state = np.zeros((3, 10))
    state[0] = start
    flags = 0
    out = np.empty(10)
    for t in range(1, 2049):
        run(t-1, 1, 1, batch(rng, 1), state, out)
        a, b = out[:2]
        if a*b <= 0:
            continue
        w, m, v = state
        p = int(np.sign(a))
        j = int(abs(b) < abs(a))
        if p*w[j] <= LR[t]*p*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8):
            label = score(w)[0]
            flags |= {p: 1, 0: 2, -p: 4, 2: 8}[label]
            if label == p:
                return (seed, t, j, p, flags), state
    return (seed, 0, -1, 0, flags), None


def torch_path(arms, t, raw):
    w = torch.nn.Parameter(torch.from_numpy(arms[:, 0].copy()))
    opt = torch.optim.AdamW([w], weight_decay=.001, foreach=False)
    opt.state[w].update(step=torch.tensor(float(t)), exp_avg=torch.from_numpy(arms[:, 1].copy()),
                        exp_avg_sq=torch.from_numpy(arms[:, 2].copy()))
    path = []
    for i, (x, y) in enumerate(torch.from_numpy(raw)):
        rate = LR[t+i]
        opt.param_groups[0]["lr"] = rate
        a, R, O = w[:, :2], w[:, 2:6].reshape(-1, 2, 2), w[:, 6:].reshape(-1, 2, 2)
        h = torch.relu(a[:, :, None]*x)
        h2 = torch.relu(R@h + a[:, :, None]*y)
        logits = (O@h2).transpose(1, 2)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(logits.reshape(-1, 2), (y < x).long().repeat(N),
                                          reduction="sum").div(1024).backward()
        base = w.detach()*(1-.001*rate)
        if i == 0:
            g = w.grad.clone().numpy()
            w.grad[12:14] = w.grad[8]
            w.grad[14:16] = w.grad[[0, 3]]
        opt.step()
        with torch.no_grad():
            if i < 256:
                u = w-base
                k = torch.linalg.vector_norm(u, dim=1)
                w[18:22] = base[18:22]+u[18:22]*(k[[16, 17, 0, 3]]/k[18:22])[:, None]
            path.append(w.detach().clone().numpy())
    return g, np.stack(path)


def invariance(meta, arms, data, pre):
    _, _, j, p, _ = meta
    a = arms[:12, 0, :2, None]
    R = arms[:12, 0, 2:6].reshape(-1, 2, 2)
    O = arms[:12, 0, 6:].reshape(-1, 2, 2)
    X, Y = p*data
    first = np.maximum(a*data[0], 0)
    gates = R@first + a*data[1]
    logits = O@np.maximum(gates, 0)
    assert ((gates > 0) == (gates[9] > 0)).all()
    assert all(side(w) == p for w in arms[:12, 0])
    d = p*(O[9, 1]-O[9, 0])
    delta = expit(p*(logits[9, 1]-logits[9, 0]))-(Y < X)
    coeff = d*((gates[9] > 0)*(np.maximum(X, 0)*delta)).mean(1)
    predicted = np.repeat(pre[9:10], len(pre), axis=0)
    predicted[:, :2] += p*(coeff@(R-R[9]))
    sizes = np.linalg.norm(arms[[0, 3, 10, 11], 0]-arms[8, 0], axis=1)
    errors = [np.max(abs(logits-logits[9])), np.max(abs(pre-predicted)), np.ptp(sizes)]
    assert max(errors) < 1e-12, errors
    return errors


def check(meta, state, lib):
    seed, t, j, p, _ = meta
    arms = edit(meta, state)
    data = batch(suffix(seed, t, False), 272)
    pre = np.stack([gradient(lib, w, data[0]) for w in arms[:12, 0]])
    errs = invariance(meta, arms, data[0], pre)
    g, path = torch_path(arms, t, data)
    early, err = advance(lib, t, data[:256], arms, True)
    rest, _ = advance(lib, t+256, data[256:], arms)
    actual = np.concatenate([early, rest])
    gerr = np.max(abs(pre-g[:12]))
    werr = np.max(abs(actual-path))
    assert gerr < 1e-13 and werr < 2e-9, (gerr, werr)
    # Independent stock trajectories omit the ten control arms.
    normal = edit(meta, state)[:12].copy()
    raw = np.empty((272, 12, 10))
    tiny._kernel()(int(t), 272, 12, data, normal, raw)
    np.testing.assert_array_equal(raw, actual[:, :12])
    return [*errs, err, gerr, werr]


def run(file):
    preflight()
    lib = kernel()
    z = np.load(file)
    meta = z["meta"]
    errors = []
    seen = np.r_[z["log"][:8, 0], meta[:, 0]]
    for seed in np.unique(seen):
        start = tiny.initial(int(seed))
        row, state = screen(lib, start, int(seed))
        other, ref = direct_screen(start, int(seed))
        assert other == row
        if state is not None:
            np.testing.assert_array_equal(state, ref)
            i = np.flatnonzero(meta[:, 0] == seed)[0]
            np.testing.assert_array_equal(meta[i], row)
            np.testing.assert_array_equal(z["state"][i], state)
            if len(errors) < 4:
                errors.append(check(row, state, lib))
    print(len(np.unique(seen)), "screen decisions vs every-step stock and exact rational sectors pass")
    print(len(errors), "x 22 arms x 272 updates incl restoration. 12 ordinary arms bitwise vs stock.")
    print("max abs error logits, affine gradient, matched edit norms, step length, torch gradient, weights",
          np.max(errors, axis=0))


if __name__ == "__main__":
    run(sys.argv[1])
