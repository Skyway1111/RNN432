"""How much of a paired perturbation is retained or transmitted during subsequent training?
Finding: research/findings/connections.md
"""
import sys
from pathlib import Path

import numpy as np

from az import coupling, field, response
from experiments.gate_overlap import Paired

DATA = Path(__file__).resolve().parents[1]/"results/experiments/retention.npz"
SHAPES = [(2, 2), (4, 3), (16, 3), (4, 10), (16, 10)]
STEPS = (0, 1, 4, 16, 64, 256, 1024)
AGE = 4096
EPS = .005


def design(z, j, index):
    d, n = SHAPES[j]
    state = z[f"cut{j}"][index]
    s = int(z["seed"][j, index])
    assert s == 3450000+index
    x = np.random.default_rng([3459000, s, d, n]).normal(size=(4096, n))
    rng = np.random.default_rng([3459001, s, d, n])
    sites, edits, pred = coupling.interventions(state, d, n, AGE, STEPS, x, rng)
    assert np.allclose(np.linalg.norm(edits, axis=1), 1.)
    np.testing.assert_array_equal(sites, z["at"][j, index])
    np.testing.assert_allclose(pred[:, np.arange(8), sites], z["model"][j, index, 0], atol=1e-9)
    return s, state, sites, edits, pred


def check(z, count):
    for j, shape in enumerate(SHAPES):
        for i in range(count):
            design(z, j, i)
        print("Verified", count, "designs and forecasts at", shape, flush=True)


def replay(z, index, limit):
    """Independent stock AdamW replay of all eight paired edits and the four state resets."""
    import torch
    torch.set_num_threads(1)
    j = 4
    s, state, sites, edits, pred = design(z, j, index)
    e = int(sites[0])
    q = np.broadcast_to(state, (12, 2, 3, 432)).copy()
    q[:, :, 0] += EPS*np.array([1., -1.])[:, None]*edits[[*range(8), 4, 5, 4, 5], None]
    w = torch.nn.Parameter(torch.tensor(q[:, :, 0]))
    opt = torch.optim.AdamW([w], weight_decay=.001, foreach=False)
    opt.state[w].update(step=torch.tensor(float(AGE)), exp_avg=torch.tensor(q[:, :, 1]),
                        exp_avg_sq=torch.tensor(q[:, :, 2]))
    rng = np.random.default_rng([3459003, s, 16, 10])
    for t, rate in enumerate(response.rates(16, AGE, limit), 1):
        x = torch.tensor(rng.normal(size=(1024, 10)))
        y = x.topk(2, dim=1).indices[:, -1]
        opt.zero_grad()
        opt.param_groups[0]["lr"] = rate
        a = w[..., None, :16]
        r = w[..., 16:272].reshape(12, 2, 16, 16)
        out = w[..., 272:].reshape(12, 2, 10, 16)
        h = torch.zeros_like(a)
        for col in x.T:
            h = torch.relu(h @ r.transpose(-1, -2)+a*col[:, None])
        logits = h @ out.transpose(-1, -2)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 10), y.repeat(24), reduction="sum")/len(x)
        loss.backward()
        opt.step()
        if t == 16:
            with torch.no_grad():
                for m in (w, opt.state[w]["exp_avg"], opt.state[w]["exp_avg_sq"]):
                    m[8:10, :, e] = m[8:10, :, e].mean(1, keepdim=True)
                    keep = m[10:, :, e].clone()
                    m[10:] = m[10:].mean(1, keepdim=True)
                    m[10:, :, e] = keep
        if t in STEPS:
            k = STEPS.index(t)
            delta = ((w[:, 0]-w[:, 1])/(2*EPS)).detach().numpy()
            np.testing.assert_allclose(delta[np.arange(8), sites], z["obs"][j, index, k], atol=1e-9)
            np.testing.assert_allclose(np.sum((delta[:8]-pred[k])**2, 1), z["resid"][j, index, 0, k], atol=1e-9)
            if t >= 16:
                np.testing.assert_allclose(delta[8:, e], z["pool"][j, index, k-3], atol=1e-9)
            if t in (64, 256, 1024):
                inputs = np.random.default_rng([3459004, s, 16, 10]).normal(size=(8192, 10))
                for arm, pair in enumerate(w[:8].detach().numpy()):
                    p, b = [field.states(field.unpack(v, 16, 10), inputs)[1] for v in pair]
                    kl = ((p-b)*(np.log(p)-np.log(b))).sum(1).mean()/(2*EPS)**2
                    np.testing.assert_allclose(kl, z["func"][j, index, k-3, arm, 0], atol=1e-10)
            print("Verified seed", s, "update", t, flush=True)


def pairing(z):
    """Route the two possible minibatch gradients differently while preserving each weight's pair."""
    g = z["flux"]
    ci = Paired(len(g), np.random.default_rng(883652))
    print("Paired batches, 128 starts, mean disagreements")
    for label in ("N", "L", "random", "strip"):
        ci.show(label, ci.mean(g[:, :, list(z["methods"]).index(label), 0]))
    for kind, k in [("target", 1), ("other", 2)]:
        ci.show("A / B "+kind, ci.ratio(g[:, :, 6, k], g[:, :, 7, k]))
    total = g[:, :, [0, 1, 12, 6, 7], 0].sum((1, 2))
    for label, error in zip(("boundary", "near tie"), z["comparison"]):
        ci.show(label+" absolute error / total", ci.ratio(error[:, 0], total))
        ci.show(label+" 45 pairs / total", ci.ratio(error[:, 1:].sum(1), total))
    for t, path in zip((1, 4, 16, 64), z["tail"].transpose(2, 0, 1, 3, 4)):
        ci.show(str(t)+" target A / B", ci.ratio(path[:, :, 3, 1], path[:, :, 4, 1]))


def steering(z):
    """Earlier changes to the assignment of input magnitudes, on familiar starts."""
    y = z["steer"]
    ci = Paired(len(y), np.random.default_rng(3440002))
    print("Steering by input magnitudes, 84 starts")
    for i in (3, 4, 5, 6):
        step = str(STEPS[i])
        f, immediate = y[:, i, :2].T
        ci.show(step+" remaining", ci.ratio(f, y[:, 0, 0]))
        ci.show(step+" future > immediate", ci.mean(f > immediate))
        err = z["steer_pred"][:, i, :2]-y[:, i, :2]
        ci.show(step+" MSE / zero", ci.ratio(err**2, y[:, i, :2]**2))
    direct, other = y[:, -1, 4:6].T
    for label, v in (("direct", direct), ("other", other), ("joint", immediate)):
        ci.show(label, ci.mean(v))
    ci.show("joint minus direct and other", ci.ratio((immediate-direct-other)**2, direct**2))


def score(z):
    pairing(z)
    steering(z)
    ci = Paired(96, np.random.default_rng(3459005))
    print("Direct edits, 96 starts per shape. Counts at +256")
    rev = []
    for j, (d, n) in enumerate(SHAPES):
        y = z["obs"][j]
        valid = z["pen"][j] > 1e-9
        changed = valid[:, None] & (y[:, 0, 6:] < -1e-9) & (y[:, 5, 6:] > 1e-9)
        rev.append(changed[:, 0].astype(float))
        _, h, l, sender, delayed, control, v, sham = y[:, 5].T
        print((d, n), "H>L", (h-l > 1e-9).sum(), "J>0", (sender > 1e-9).sum(),
              "reversed V,C", changed.sum(0), "fallback", int(z["fallback"][j].sum()))
        if j != 4:
            continue
        ci.show("H-L", ci.mean(h-l))
        ci.show("V reversal", ci.mean(changed[:, 0]))
        ci.show("C reversal", ci.mean(changed[:, 1]))
        ci.show("V-C", ci.mean(v-sham))
        ci.show("D>Q", ci.mean(delayed-control > 1e-9))
        for k in (1, 3, 5, 6):
            ci.show(f"{STEPS[k]} D-Q", ci.mean(y[:, k, 4]-y[:, k, 5]))
        for label, row in zip(("reset target", "keep only target"), (0, 2)):
            u = z["pool"][j, :, 2]
            ci.show(label, ci.ratio(u[:, row]-u[:, row+1], delayed-control))
        for k in (5, 6):
            prefix = str(STEPS[k])+" "
            values = y[:, k, :4]
            p = z["model"][j, :, :, k, :4]
            error = (p[:, 0]-values)**2
            ci.show(prefix+"target / zero", ci.ratio(error, values**2))
            for mode, tag in enumerate(("diagonal", "uniform", "scalar", "symmetry", "persistence"), 1):
                ci.show(prefix+"target / "+tag, ci.ratio(error, (p[:, mode]-values)**2))
            ci.show(prefix+"all coordinates / zero", ci.ratio(z["resid"][j, :, 0, k], z["norm"][j, :, k]))
            kl = z["func"][j, :, k-3, :4, 0]
            ci.show(prefix+"KL / initial", ci.ratio(kl, z["func"][j, :, 0, :4, 0]))
            ci.show(prefix+"KL / forecast", ci.ratio(kl, z["forecast"][j, :, 0, k, :4]))
    ci.show("reversal advantage vs (2,2)", ci.mean(rev[-1]-rev[0]))
    ci.show("reversal advantage vs (4,3)", ci.mean(rev[-1]-rev[1]))


if __name__ == "__main__":
    with np.load(DATA) as z:
        data = dict(z)
    if "--check" in sys.argv:
        check(data, int(sys.argv[2]))
    elif "--replay" in sys.argv:
        replay(data, int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1024)
    else:
        score(data)
