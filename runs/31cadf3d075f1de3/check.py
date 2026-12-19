"""Development preflight against ARC's CPU loop and independently calculated teachers."""
from fractions import Fraction
from math import sqrt
import time

import numpy as np
import scipy
from scipy.special import ndtr
import torch as th
from torch import nn

from az.zoo import checkpoint
import pulse as p


def teachers():
    a2 = Fraction(100, 9)*(Fraction(162, 17*18*19)-Fraction(1, 100))
    assert a2/Fraction(9, 10) == Fraction(5770, 26163)
    print(f'A2={a2} B2={.9-float(a2):.10f} ratio={p.RATIO:.10f} scale={sqrt(p.RATIO):.10f}')
    x, y = p.batch(th.Generator().manual_seed(17))
    t, a, changes = p.edits(x, y, th.Generator().manual_seed(18))
    # Build the additive projection by explicitly summing all ten conditional posteriors.
    m = ndtr(x.double().numpy())
    own = 9*(1-m)*m**8
    baseline = np.zeros_like(m)
    for j in range(10):
        conditional = np.repeat((1-own[:, j:j+1])/9, 10, axis=1)
        conditional[:, j] = own[:, j]
        baseline += conditional-.1
    rng = th.rand(len(x), 11, dtype=th.float64, generator=th.Generator().manual_seed(18)).numpy()
    pi = rng[:, :-1].argsort(axis=1)
    target = np.eye(10)[x.numpy().argsort(axis=1)[:, -2]] - .1
    b = target-baseline
    pb = np.take_along_axis(b, pi, axis=1)
    pa = np.take_along_axis(baseline, pi, axis=1)
    sham = np.where(rng[:, -1:] < p.RATIO, target, np.take_along_axis(target, pi, axis=1))
    truth = dict(M=baseline+pb, S=sham, C=sqrt(p.RATIO)*target+pb, A=baseline,
                 F=target+pb, K=sqrt(p.RATIO)*target, D=b+pa)
    err = max(abs(t.numpy()+changes[k].numpy()-v).max() for k, v in truth.items())
    assert err < 2e-6
    z = th.randn(len(x), 10, dtype=th.float64, requires_grad=True, generator=th.Generator().manual_seed(19))
    gradient = 0.
    for k, v in truth.items():
        loss = nn.functional.cross_entropy(z, y) - (z*changes[k]).sum()/len(x)
        actual = th.autograd.grad(loss, z)[0]*len(x)
        expected = z.detach().softmax(1) - th.tensor(v+.1)
        gradient = max(gradient, (actual-expected).abs().max().item())
    assert gradient < 2e-6
    print(f'Independent double conditional posteriors and permuted teachers max error={err:.3g}, '
          f'logit gradient × batch max error={gradient:.3g} vs softmax−signed target')
    g, h = th.Generator().manual_seed(20), th.Generator().manual_seed(21)
    trials = np.mean([p.audit(*p.edits(*p.batch(g), h))[:, :4] for _ in range(128)], axis=0)
    ea, eb, r, u = float(a2), .9-float(a2), p.RATIO, sqrt(p.RATIO)
    expected = np.array([[.9, 2*eb, ea, ea], [.9, 2*eb, ea, r*ea], [.9, 1.8*(1-u), .9*u, ea*u],
                         [ea, eb, ea, ea], [.9+eb, eb, .9, ea], [ea, .9*(1-u)**2, .9*u, ea*u],
                         [.9, 2*ea, eb, 0.]])
    np.testing.assert_allclose(trials, expected, atol=.012)
    print(f'131072 examples: max absolute energy/edit/dot(T)/dot(A) discrepancy={abs(trials-expected).max():.5f}')


def stock():
    for seed in range(5):
        net, _ = p.model(seed)
        np.testing.assert_array_equal(p.vector(net), np.concatenate([v.ravel() for v in checkpoint(seed, 0)]))
    print('All five archive starts agree on every weight.')
    # Same schedule and exact stock hard-label steps, including first nonzero fork.
    tic = time.process_time()
    path = p.train(0, 1024)
    stop = time.process_time()-tic
    assert path['failures'].item() == '{}'
    net, _ = p.model(0)
    opt = th.optim.AdamW(net.parameters(), lr=.01, weight_decay=.001)
    sched = th.optim.lr_scheduler.LambdaLR(opt, lambda i: min(i/16384, 1)*max(.01**(2*i/2**20), .01))
    g = th.Generator().manual_seed(1000000)
    for step in range(1024):
        x = th.randn(1024, 10, generator=g)
        _, h = net[0](x[..., None])
        loss = nn.functional.cross_entropy(net[1](h.squeeze(0)), x.argsort(-1)[:, -2])
        loss.backward()
        assert opt.param_groups[0]['lr'] == p.RATE[step]
        opt.step()
        sched.step()
        opt.zero_grad()
        if step+1 in p.TIMES:
            np.testing.assert_array_equal(p.vector(net), path['weights'][p.KEYS.index(('N', step+1))])
    net2, opt2 = p.fork((net, opt))
    x, y = p.batch(g)
    for state in ((net, opt), (net2, opt2)):
        p.update(state, 1024, x, y, None, [0, 0., 0., 0., 0., 0., np.inf, 0])
    np.testing.assert_array_equal(p.vector(net2), p.vector(net))
    print(f'1024 natural steps bitwise vs stock LambdaLR, nonzero optimizer fork exact, '
          f'all development branches steps={int(path["health"][:, 0].sum())} cpu={stop:.3f}s')


if __name__ == '__main__':
    p.setup()
    print(f'torch={th.__version__} numpy={np.__version__} scipy={scipy.__version__} '
          f'threads={th.get_num_threads()} CUDA={th.cuda.is_available()}')
    teachers()
    stock()
