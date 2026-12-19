"""Native training and prospective assignment of the 16 clamped connections."""
from copy import deepcopy
from functools import lru_cache

import numpy as np
import torch

from az import field, response, teachers, zoo
from base import AGE, CUT, PRE, R, log, panel, read, seed, sobol, write

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def prefix(i, steps=AGE):
    state = zoo.training(zoo.initialize(seed(i)))
    stream = torch.Generator().manual_seed(seed(i, 1))
    for _ in range(steps):
        x = torch.randn(1024, 10, generator=stream)
        zoo.update(state, x, x.sort(dim=1, stable=True).indices[:, -2])
    return dict(root=zoo.snapshot(state).astype(np.float32), rng=stream.get_state().numpy())


def restore(i, snap, step):
    state = zoo.training(zoo.initialize(seed(i)))
    net, opt, schedule = state
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    schedule.step()
    for p, block in zip(net.parameters(), torch.from_numpy(snap).split((16,256,160), 1)):
        p.detach().copy_(block[0].view_as(p))
        for name, value in zip(("exp_avg", "exp_avg_sq"), block[1:]):
            opt.state[p][name].copy_(value.view_as(p))
        opt.state[p]["step"].fill_(step)
    schedule.last_epoch = step-1
    schedule.step()
    np.testing.assert_array_equal(zoo.snapshot(state), snap)
    return state


@lru_cache(2)
def quartets(s):
    return teachers.quartet(np.random.default_rng(s).standard_normal((16384, 10)))


def select(i, root):
    w, _, v = root.astype(float)
    model = field.unpack(w, 16, 10)
    h, _ = response.curvature(model, sobol(panel(i, 2), 13))
    p = response.scale(v, AGE)**2
    eig, q = response.modes(h, np.sqrt(p))
    cap = 36/max(PRE)
    if eig[0] > cap:
        h = (q*np.minimum(eig, cap)) @ q.T / np.sqrt(np.outer(p, p))
    forces = []
    for j in (0, 1):
        x, target = quartets(panel(i, j))
        e = np.eye(10)
        a = e[target["N"]]-e[target["Z"]]
        forces.append(response.gradients(model, x, a[:, None])[0])
    g = np.mean(forces, axis=0)
    delta, m = np.zeros((2, 432))
    for eta in PRE:
        m = .9*m+.1*(g+h @ delta)
        delta = (1-.001*eta)*delta-eta*p*m
    chosen = 16+np.argsort(-(delta*g)[R], kind="stable")[:16]
    return dict(O=chosen, contrast=np.array(forces), delta=delta, mode=eig[0]*max(PRE))


def clamp(i, fork, chosen):
    original = restore(i, fork["root"], AGE)
    states = [original, deepcopy(original), deepcopy(original)]
    rng = torch.Generator().set_state(torch.from_numpy(fork["rng"]))
    r = [state[0][0].weight_hh_l0.detach().numpy().ravel() for state in states]
    loc = chosen-16
    assert np.unique(loc).size == 16 and loc.min() >= 0 and loc.max() < 256
    for eta in PRE:
        x = torch.randn(1024, 10, generator=rng)
        labels = teachers.batch(x)
        for state, key in zip(states, "NZZ"):
            assert state[1].param_groups[0]["lr"] == eta
            zoo.update(state, x, labels[key])
        r[2][loc] = r[0][loc]
    assert all(s[2].last_epoch == CUT for s in states)
    n, a, c = map(zoo.snapshot, states)
    np.testing.assert_array_equal(c[0, chosen], n[0, chosen])
    b = a.copy()
    b[0] = c[0]
    b[0, chosen] = a[0, chosen]
    np.testing.assert_array_equal(b[:, chosen], a[:, chosen])
    np.testing.assert_array_equal(b[1:], a[1:])
    return dict(A=a, B=b, N=n, C=c)


def smoke():
    import scipy
    log("versions", np.__version__, scipy.__version__, torch.__version__,
        "threads", torch.get_num_threads(), torch.get_num_interop_threads())
    i = -1
    f = prefix(i, 8)
    v = restore(i, f["root"], 8)
    rng = torch.Generator().set_state(torch.from_numpy(f["rng"]))
    x = torch.randn(1024, 10, generator=rng)
    y = teachers.batch(x)
    for key, truth in teachers.labels(x.double().numpy()).items():
        np.testing.assert_array_equal(y[key], truth)
    zoo.update(v, x, y["N"])
    np.testing.assert_array_equal(zoo.snapshot(v), prefix(i, 9)["root"])
    assert len({seed(i,j) for i in range(-40,160) for j in range(5)}) == 1000
    log("seed isolation, labels, restored step OK")


if __name__=="__main__":
    smoke()
