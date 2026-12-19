"""Independent double targets, derivative and optimizer preflight."""
from itertools import combinations
import sys

import numpy as np
import scipy
from scipy.special import ndtr
import torch as th

from az.field import direction, pack, unpack
from az.zoo import checkpoint, flat
from exchange import ARMS, R, masses, probs, ranks
from fit import BATCH, fork, labels, logits, setup, state, step
from forecast import design


def enumerate_pairs(x):
    n = x.shape[1]
    out = np.eye(n)[x.argsort(axis=1)[:, -2]]
    u = ndtr(x)
    for i, j in combinations(range(n), 2):
        a, b = np.minimum(u[:, i], u[:, j]), np.maximum(u[:, i], u[:, j])
        rest = np.delete(u, [i, j], axis=1)
        low = (rest < a[:, None]).all(1)
        high = ((rest > b[:, None]).sum(1) == 1) & ((rest < a[:, None]).sum(1) == n-3)
        l = a**(n-2)
        h = (n-2)*(1-b)*a**(n-3)
        delta = (h*low-l*high)/(l+h)*np.sign(u[:, i]-u[:, j])
        out[:, i] += delta
        out[:, j] -= delta
    return out


def test():
    setup()
    print('torch', th.__version__, 'CUDA', th.cuda.is_available(), 'threads', th.get_num_threads(),
          'numpy', np.__version__, 'scipy', scipy.__version__, 'R', R)
    rng = np.random.default_rng(875090)
    errors = []
    for n in (3, 4, 5, 10, 15):
        x = rng.normal(size=(1024, n))
        err = np.abs(probs(x)-enumerate_pairs(x)).max()
        errors.append(err)
        assert err < 2e-14 and probs(x).min() >= 0
    print('row comparison vs explicit pair events n3,4,5,10,15', *errors)
    for i in range(5):
        np.testing.assert_array_equal(flat(state(i)[0]), pack(checkpoint(i, 0)))
    g1, g2, g3 = [th.Generator().manual_seed(s) for s in (1000000, 2000000, 2000000)]
    pair, native = state(0), state(0)
    model, opt = native
    schedule = th.optim.lr_scheduler.LambdaLR(opt, lambda t: min(t/16384, 1.)*max(.01**(2*t/2**20), .01))
    pmax, gmax, tie = 0, 0, 0
    for t in range(128):
        x = th.randn(BATCH, 10, generator=g1)
        y = x.argsort(-1)[:, -2]
        targets = labels(x, g2)
        tie += (x.sort(1).values.diff(dim=1)[:, -3:] == 0).any(1).sum().item()
        assert th.equal(targets['N'], y)
        if t < 8:
            xd = x.double().numpy()
            order, z = ranks(xd)
            coin = th.rand(BATCH, generator=g3, dtype=th.float64).numpy()
            r = (z.cumsum(axis=1) < coin[:, None]).sum(axis=1)
            labels_ref = dict(N=np.eye(10)[y.numpy()], E=enumerate_pairs(xd))
            for a, v in [('X', z[:, ::-1]), ('J', np.roll(z, -1, 0)), ('R', [R, 1-2*R, R])]:
                out = np.zeros_like(xd)
                np.put_along_axis(out, order, v, 1)
                labels_ref[a] = out
            labels_ref['K'] = np.full_like(xd, 2*R/9)
            labels_ref['K'][np.arange(BATCH), y.numpy()] = 1-2*R
            for a, index in [('H', r), ('I', 2-r)]:
                labels_ref[a] = np.eye(10)[order[np.arange(BATCH), index]]
            assert th.equal(targets['I']==y, targets['H']==y)
            for arm in ARMS:
                a = targets[arm]
                ref = labels_ref[arm]
                p = a.numpy() if a.ndim == 2 else np.eye(10)[a.numpy()]
                pmax = max(pmax, abs(p-ref).max())
                logits0 = th.tensor(rng.normal(size=(BATCH, 10)), dtype=th.float32, requires_grad=True)
                th.nn.functional.cross_entropy(logits0, a).backward()
                gmax = max(gmax, abs(logits0.grad.numpy()*BATCH-
                                      (logits0.detach().double().softmax(-1).numpy()-ref)).max())
        opt.zero_grad(set_to_none=True)
        loss = th.nn.functional.cross_entropy(model[1](model[0](x[..., None])[1].squeeze(0)), y)
        loss.backward()
        opt.step()
        schedule.step()
        step(pair, t, x, targets['N'])
    np.testing.assert_array_equal(flat(model), flat(pair[0]))
    clone = fork(pair)
    for arm in ('N', 'E', 'X'):
        step(pair, t+1, x, targets[arm])
        step(clone, t+1, x, targets[arm])
        np.testing.assert_array_equal(flat(pair[0]), flat(clone[0]))
    assert pmax < 3.1e-8 and gmax < 1e-6
    print('All 5 initializations + 128 N steps bitwise vs LambdaLR, nonzero state fork checked',
          'pilot tied rows', tie, 'max |p-ref|', pmax, 'max |gradient*B-ref|', gmax)
    data = design(0)
    x, ys, _ = data
    dev = state(0)[0].double()
    errors = []
    for arm in 'NEX':
        dev.zero_grad()
        target = th.tensor(ys[arm]+.1)
        th.nn.functional.cross_entropy(logits(dev, th.tensor(x)), target).backward()
        grad = th.nn.utils.parameters_to_vector(p.grad for p in dev.parameters()).numpy()
        direction0 = direction(unpack(flat(dev), 16, 10), data, arm)[0]
        errors.append(abs(direction0+grad).max())
    assert max(errors) < 1e-13
    print('NEX population gradient vs autograd max errors', *errors)


if __name__ == '__main__':
    test()
