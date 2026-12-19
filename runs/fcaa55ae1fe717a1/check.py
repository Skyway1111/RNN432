"""Independent gates, derivatives, optimizer steps and integer sector witnesses."""
import math
import time

import numpy as np
import torch
from scipy.integrate import quad

from az.zoo import checkpoint
import gauge as g
import sectors


def backward(w, data, mask=None):
    x = torch.tensor(data.T)
    z = torch.tensor(w, requires_grad=True)
    a, r, o = g.unpack(z)
    h = torch.relu(x[:, :1]*a)
    logits = torch.relu(x[:, 1:]*a+h@r.T) @ o.T
    loss = torch.nn.functional.cross_entropy(logits, x.argsort(-1)[:, -2], reduction='none')
    if mask is not None:
        loss = loss*torch.tensor(mask)
    loss.mean().backward()
    return z.grad.numpy()


def optimizer(params):
    opt = torch.optim.AdamW(params, lr=.04/math.sqrt(2), weight_decay=.001, foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1., t/g.WARM)*max(.01, .01**(2*t/2**20)))
    return opt, sched


def checks(lib):
    from torch.nn.utils import parameters_to_vector as flatten, vector_to_parameters as assign
    for s in range(5):
        np.testing.assert_array_equal(g.init(s), np.concatenate([a.ravel() for a in checkpoint(s, 0, (2, 2))]))
    models = [np.concatenate([a.ravel() for a in checkpoint(s, n, (2, 2))])
              for s in range(5) for n in [0, *(2**i for i in range(20, 31))]]
    np.testing.assert_array_equal([sectors.support(w) for w in models], sectors.classify(models)[0])
    print('Archive initializers 5/5 identical, 60/60 exact winner sets vs integer rays.', sectors.check_loss())
    errors = []
    for seed, j, c in [(0, 0, 2.), (1, 1, .5), (3, 0, .5), (4, 1, 2.)]:
        net = torch.nn.RNN(1, 2, nonlinearity='relu', bias=False, batch_first=True).double()
        head = torch.nn.Linear(2, 2, bias=False).double()
        params = [*net.parameters(), *head.parameters()]
        v, h = g.init(seed), g.scale(j, c)
        w = v*h
        assign(torch.from_numpy(w.copy()), params)
        opt, sched = optimizer(params)
        data = np.random.default_rng(seed).standard_normal((128, 2, 1024))
        scaled = g.advance(lib, 0, data, g.start([w]))[:, 0]
        equivalent = g.advance(lib, 0, data, g.start([v]), h[None])[:, 0]*h
        np.testing.assert_array_equal(scaled, equivalent)
        for step, xy in enumerate(data):
            x = torch.from_numpy(xy.T.copy())
            logits = head(net(x[..., None])[1][0])
            loss = torch.nn.functional.cross_entropy(logits, x.argsort(-1)[:, -2])
            loss.backward()
            grad = g.gradient(lib, flatten(params).detach().numpy(), xy)
            ref = flatten([p.grad for p in params]).numpy()
            opt.step()
            sched.step()
            opt.zero_grad()
            errors.append([abs(grad-ref).max(), abs(flatten(params).detach().numpy()-scaled[step]).max()])
        for p in (-1, 1):
            xy = data[-1]
            q = (p*xy < 0).all(0)
            pair = np.empty((2, 2, 1024))
            lib.masked(xy, p, *pair)
            other = np.zeros(1024, bool)
            other[np.where(~q)[0][:q.sum()]] = True
            for subset, mask in zip(pair, [q, other]):
                ref = backward(w, xy, ~mask)
                np.testing.assert_allclose(ref, g.gradient(lib, w, subset), atol=1e-14, rtol=0)
            for r in [-3., -.5, 0., .75, 1.5]:
                z = w.copy()
                z[2+3*j] = r
                def kernel(theta):
                    force = .5 if theta < math.pi/4 else -.5
                    return force*max(0., math.sin(theta)+r*math.cos(theta))
                area = quad(kernel, 0, math.pi/2, points=[math.pi/4, math.atan(max(0, -r))])[0]
                ref = -p*g.read(z)[j]*area/math.sqrt(8*math.pi)
                assert abs(ref-g.limit(z, j, p)) < 1e-14
    worst = np.max(errors, axis=0)
    assert worst.max() < 1e-11, worst
    print(f'Archive gauges 4x128 updates vs torch RNN, CE and AdamW max error gradient={worst[0]:.3g},'
          f' weight={worst[1]:.3g}. All transformed rates exact. Q masks vs autograd, 40 boundary integrals passed.')


def torch_replay(seeds, designs, steps=g.STEPS):
    """Independent float32 replay of eight gauge pairs, adapted from 1c25ac7."""
    rows, starts = [], []
    for s in seeds:
        j, count, arms = designs[s]
        for name in ['B', 'S']:
            rows.append([s, s+1700000, j, count, g.NAMES.index(name), -2, -2])
            starts.append(arms[name][0])
    rngs = [np.random.default_rng(s+1700000) for s in seeds]
    w = torch.nn.Parameter(torch.tensor(np.stack(starts), dtype=torch.float32))
    opt, sched = optimizer([w])
    snapshots = [w.detach().double().numpy()]
    for t in range(0, steps[-1], 64):
        data = np.stack([rng.standard_normal((64, 2, 1024)) for rng in rngs], 1)
        for i, x in enumerate(torch.from_numpy(data).float(), t+1):
            u, v = x.repeat_interleave(2, 0).unbind(1)
            a = w[:, None, :2]
            r, o = (m.reshape(-1, 2, 2).transpose(1, 2) for m in (w[:, 2:6], w[:, 6:]))
            h = torch.relu(u[..., None]*a)
            z = torch.relu(torch.bmm(h, r)+v[..., None]*a)
            logits = torch.bmm(z, o).reshape(-1, 2)
            loss = torch.nn.functional.cross_entropy(logits, (v < u).long().ravel(), reduction='sum')/1024
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            if i in steps:
                snapshots.append(w.detach().double().numpy())
    return np.array(rows), np.stack(snapshots, 1), np.empty((0, 22))


def smoke(lib):
    checks(lib)
    t = time.process_time()
    for s in range(5):
        d = g.design(g.init(s))
        meta, path, events = g.replay(lib, s, d, 'base')
        print('development', s, 'arms', len(meta), 'events', len(events))
        np.testing.assert_array_equal(sectors.classify(path[:, -1])[0], [sectors.support(w) for w in path[:, -1]])
    print(f'Development replay CPU={time.process_time()-t:.3f}s')


if __name__ == '__main__':
    smoke(g.build(g.HERE/'.cache'))
