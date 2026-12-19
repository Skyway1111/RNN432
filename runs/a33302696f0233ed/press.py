"""Factorial gradient combinations and equal-dose reference distillation."""
from copy import deepcopy
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils import vector_to_parameters

from base import data, digest, draw, generator, log, OBS, params, restore, save, vector, zoo
from train import cross_update

STREAM = 8000
DOSES = (1., .125)
NAMES = ('C','P','J','L','M','V','F','F0')


def output(net, x):
    return net[1](net[0](x[..., None])[1][0])


def adj(logits, y):
    u = logits.detach().requires_grad_()
    return torch.autograd.grad(cross_entropy(u, y), u)[0]


def backward(net, z, r):
    return torch.autograd.grad(z, tuple(net.parameters()), grad_outputs=r)


def gradient(k, b, a, o, u, ru, gu, x, y):
    if k == 'F0':
        v = u
    elif k != 'F':
        v = torch.cat([w.detach().flatten() for w in b.parameters()])
        v[o] = u[o]
    if k != 'F':
        vector_to_parameters(v, a.parameters())
        za = output(a, x)
    zb = output(b, x)
    rb = adj(zb, y)
    if k in ('F', 'F0'):
        extra = backward(b, zb, rb-ru) if k == 'F' else backward(a, za, rb-ru)
        return [r+d for r, d in zip(gu, extra)]
    ra = adj(za, y)
    la, lb = {'L': (rb-ra, ra), 'M': (ra, rb-ra), 'V': (ra-rb, rb)}[k]
    return [i+j for i, j in zip(backward(a, za, la), backward(b, zb, lb))]


def check(b, o, u, ru, gu, x, y):
    # Explicit four independent cross-entropy gradients at one real hybrid state.
    a = deepcopy(b)
    v = torch.cat([w.detach().flatten() for w in b.parameters()])
    v[o] = u[o]
    vector_to_parameters(v, a.parameters())
    stock = deepcopy(a)
    vector_to_parameters(u, stock.parameters())

    def r(i, j):
        z = output(i, x)
        surrogate = output(j, x).detach()+(z-z.detach())
        return torch.cat([g.flatten() for g in torch.autograd.grad(
            cross_entropy(surrogate, y), tuple(i.parameters()))])

    c, p, j, d = r(b,b), r(a,b), r(b,a), r(a,a)
    expected = dict(L=p+j-d, M=c-j+d, V=c-p+d, F=r(stock,stock)+c-r(b,stock),
                    F0=r(stock,b))
    errors = []
    for k, target in expected.items():
        gs = gradient(k,b,a,o,u,ru,gu,x,y)
        got = torch.cat([g.flatten() for g in gs])
        errors.append(float(abs(target-got).max()))
    assert max(errors) < 5e-6
    return errors


def train(seed, fork, o, audit=False):
    initial, _ = restore(seed, fork)
    rng = generator(seed+STREAM)
    n, z = deepcopy(initial), initial
    proxy = deepcopy(z[0])
    states = [[deepcopy(initial) for k in NAMES] for s in DOSES]
    history, unit, err = [], [], []
    for step in range(1, 65):
        x, label = draw(rng)
        y = label['Z']
        u = vector(z)
        ru = adj(output(z[0], x), y)
        zoo.update(n, x, label['N'])
        zoo.update(z, x, y)
        gu = tuple(p.grad for p in params(z))
        wn, wz = vector(n), vector(z)
        panels = []
        for dose, arms in zip(DOSES, states):
            imposed = torch.lerp(wz[o], wn[o], dose)
            if dose == 1:
                assert torch.equal(imposed, wn[o])
            for key, st in zip(NAMES, arms):
                net, opt, schedule = st
                if key == 'C':
                    if audit and step in (16,64):
                        err.append(check(net,o,u,ru,gu,x,y))
                    zoo.update(st, x, y)
                elif key in ('P','J'):
                    cross_update(key, st, o, u.numpy(), vector(st).numpy(), x, y)
                else:
                    g = gradient(key, net, proxy, o, u, ru, gu, x, y)
                    for p, val in zip(params(st), g):
                        p.grad = val
                    opt.step()
                    schedule.step()
                net[0].weight_hh_l0.detach().view(-1)[o-16] = imposed
                if step == 1:
                    ref = wz.clone()
                    ref[o] = imposed
                    assert torch.equal(vector(st), ref), key
            if step in OBS:
                panels.append(np.stack([vector(st).numpy() for st in arms]))
        if step in OBS:
            history.append(panels)
            unit.append(np.stack([wn.numpy(), wz.numpy()]))
    if err:
        log('independent gradient discrepancies L M V F F0', np.max(err, axis=0))
    return dict(w=np.array(history), base=np.array(unit), o=o)


if __name__ == '__main__':
    for seed in range(*map(int, sys.argv[1:])):
        o = data('pred', seed)['M_O']
        result = train(seed, data('fork', seed), o, seed%1000 == 0)
        save('pressure', seed, **result)
        log('pressure', seed, digest(*result.values()))
