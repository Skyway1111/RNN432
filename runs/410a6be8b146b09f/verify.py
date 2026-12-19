"""Independent small tests before training and on archived initializations."""
from copy import deepcopy
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as nn

from az import field, median, teachers, zoo
import signs
import train


def calibration():
    """Each sign cube keeps the observed one/two coordinates fixed in each group."""
    rng = np.random.default_rng(1649997)
    for n in (3, 10):
        base = rng.normal(size=(1024, n))
        x = signs.cubes(base)
        y = signs.labels(x)
        torch_y = signs.batch(torch.from_numpy(x))
        for k in y:
            np.testing.assert_array_equal(y[k], torch_y[k].numpy())
        for k in 'NZ':
            np.testing.assert_array_equal(y[k], teachers.labels(x)[k])
        ids = np.stack([y[k][:len(base)] for k in 'ABC'], 1)
        for k in 'ABC':
            np.testing.assert_array_equal(y[k], np.tile(y[k][:len(base)], 8))
        for pair in signs.PAIRS:
            assert np.all(y[pair[0]] != y[pair[1]])
        # Fix any two *input values*. In each conditional sign group sum all class contrasts.
        delta = np.eye(n)[y['P']]-np.eye(n)[y['Q']]
        delta = delta.reshape(8, -1, n)
        for a, b in combinations(range(n), 2):
            free = ((ids != a) & (ids != b)).argmax(1)
            row = np.arange(len(ids))
            flips = 1 << (2-free)
            cube = x.reshape(8, -1, n)
            for j in range(8):
                reflected = cube[j^flips, row]
                np.testing.assert_array_equal(reflected[:, [a,b]], cube[j][:, [a,b]])
                np.testing.assert_array_equal(delta[j]+delta[j^flips, row], 0)
        # Lower orders, conditional on the same rank information: k1 and k2 differ.
        k3 = delta[:, :, :].sum(0)
        np.testing.assert_array_equal(k3, 0)
        u = np.stack([np.eye(n)[y[k]][:len(base)] for k in 'BCA'])
        assert np.all(u.sum(0).max(1) == 1)
        if n == 3:
            np.testing.assert_array_equal(signs.labels(-x)['P'], y['Q'])
            np.testing.assert_array_equal(signs.labels(-x)['L'], y['D'])
            np.testing.assert_array_equal(signs.labels(-x)['N'], y['N'])
            for k in 'PNL':
                assert np.all(y[k] == np.where(
                    np.prod(np.sign(np.take_along_axis(x, np.tile(ids, (8,1)), 1)
                                    [:, :{'P':3,'N':2,'L':1}[k]]), 1)>0, y['B'], y['C']))
        print('label witnesses n, base orbits, fixed coordinate pairs, cubes:',
              n, len(base), n*(n-1)//2, len(x))


def geometry():
    p = np.array([field.pack(zoo.checkpoint(s, t, (4, 3)))
                  for s in range(5) for t in [0, 2**21, 2**30]])
    old, new = median.integrate(p), signs.integrate(p, 2)
    err = max(abs(a-b).max() for a,b in zip(old[1:], new[1:]))
    print('k2 vs 12 triangles 15 archived states max', err)
    assert err < 1e-10
    rng = np.random.default_rng(1649998)
    grad_err = []
    for k in (1, 2, 3):
        base = p[::3]
        direc = rng.normal(size=base.shape)
        eps = 1e-6
        a, b = [signs.integrate(base+e*eps*direc, k).score for e in [1, -1]]
        exact = signs.integrate(base, k)
        grad_err.append(abs((a-b)/(2*eps)-(exact.gradient*direc).sum(1)).max())
        assert np.max(abs(exact.gradient[:, 20:] @ np.ones(12))) < 1e-12
        nul = base.copy()
        nul[:, 4:20] = 0
        if k == 3:
            assert abs(signs.integrate(nul, k).gradient).max() < 1e-12
            inv = base.copy()
            inv[:, :4] *= -1
            np.testing.assert_allclose(signs.integrate(inv, k).preference, -exact.preference,
                                       atol=1e-12)
    print('gradient direction central difference errors k1,k2,k3', *grad_err)
    assert max(grad_err) < 1e-7
    x = rng.normal(size=(8192,3))
    x = np.vstack([x, x*[1,1,-1]])
    y = signs.labels(x)
    for pair in signs.PAIRS:
        d = np.array([signs.force(w, x, y, pair)[0] for w in p[::3]])
        rel = np.linalg.norm(d[:, 1]-d[:, 0])/np.linalg.norm(d[:, 0])
        print('archive 5 paired final signs relative force edit', pair, rel)
        assert (rel < 1e-12) == (pair == 'PQ')


def gradients():
    # Compute R as the sum of two unshared occurrences via direct differentiation.
    g = train.rng(1649999)
    max_err = max_mask = max_anti = max_dose = 0
    for s in range(5):
        net = zoo.initialize(s,(4,3)).double()
        x = torch.randn(128, 3, dtype=torch.float64, generator=g)
        x = torch.cat([x, x*torch.tensor([1,1,-1])])
        y = signs.batch(x)
        a, r, o = net.parameters()
        u = torch.rand(len(x), 4, generator=g)
        r2, r3 = r.detach().requires_grad_(), r.detach().requires_grad_()
        s1 = (x[:, :1]*a.T).relu()
        s2 = (x[:, 1:2]*a.T + s1 @ r2.T).relu()
        s3 = (x[:, 2:]*a.T + s2 @ r3.T).relu()
        alt = (-x[:, 2:]*a.T + s2 @ r3.T).relu()
        responsive = (s3>0) != (alt>0)
        losses = [nn.cross_entropy(s3 @ o.T, y[k]) for k in 'PQ']
        gp, gq = [torch.autograd.grad(l, s3, retain_graph=True)[0] for l in losses]
        ga, go = torch.autograd.grad(losses[0], [a,o], retain_graph=True)
        saved = {}
        for arm in ('H+', *train.EDIT):
            state = zoo.training(deepcopy(net))
            used, _, _ = train.mixed(state, x, y, arm, u, False, inspect=True)
            aa, rr, oo = state[0].parameters()
            if arm[0] in 'GMH':
                base = torch.ones_like(used) if arm[0]=='H' else responsive
                assert torch.equal(used, base ^ ((arm[1]=='-') != (arm[0]=='M')))
            else:
                for p in range(3):
                    for q in range(3):
                        for live in (False, True):
                            st = (((y['P']==p) & (y['Q']==q))[:, None] & ((s3>0)==live))
                            target = responsive ^ (arm[1]=='-')
                            err = ((used & st).sum(0) - (target & st).sum(0)).abs()
                            max_mask = max(max_mask, err.max().item())
            obs = torch.where(used, gp, gq)
            back = sum(torch.autograd.grad(s3, [r2,r3], obs, retain_graph=True))
            saved[arm] = rr.grad
            max_err = max(max_err, *(abs(i-j).max().item()
                          for i,j in ((aa.grad,ga),(rr.grad,back),(oo.grad,go))))
        for tail in '+-':
            max_anti = max(max_anti, abs(saved['G'+tail]-saved['H'+tail]).max().item())
        dose = [(saved[arm+'+']-saved[arm+'-']).abs() for arm in ('G','M')]
        max_dose = max(max_dose, abs(dose[0]-dose[1]).max().item())
    print('split backprop max err, count mismatch, G vs H paired signs, G vs M |dose|',
          max_err, max_mask, max_anti, max_dose)
    assert max(max_err,max_mask,max_anti,max_dose) < 1e-12

    stock, copied = (zoo.training(zoo.initialize(0, (4,3))) for _ in range(2))
    for _ in range(128):
        x = torch.randn(1024,3,generator=g)
        y = signs.batch(x)
        train.mixed(copied,x,y,'H+',None,None)
        zoo.update(stock,x,y['P'])
    np.testing.assert_array_equal(zoo.flat(stock[0]), zoo.flat(copied[0]))
    print('stock P vs H+ after 128 steps FP32 identical')


if __name__ == '__main__':
    torch.set_num_threads(1)
    calibration()
    geometry()
    gradients()
