"""Independent stock optimizer, per-example autograd and timing checks. Archive seeds only."""
import time

import numpy as np
import scipy
import torch as th

from az.field import pack
from az.zoo import checkpoint, flat, initialize
from core import BATCH, WIDTH, fork, labels, logits, model, rate, setup, teachers, update
from future import design, moment, predict


def check_moment(n):
    d = WIDTH[n]
    net = initialize(0, (d, n)).double()
    x, targets = design(n, 0)
    worst = 0
    for arm in 'NZ':
        y = targets[arm]
        ref = []
        for row, t in zip(x[:31], y[:31]):
            net.zero_grad(set_to_none=True)
            z = logits(net, th.from_numpy(row[None]))
            z.log_softmax(1)[0, t].backward()
            ref.append(th.cat([p.grad.flatten() for p in net.parameters()]).numpy())
        g, v = moment(checkpoint(0, 0, (d, n)), x[:31], y[:31])
        g0 = np.mean(ref, axis=0)
        v0 = np.var(ref, axis=0)/BATCH + g0**2
        worst = max(worst, abs(g-g0).max(), abs(v-v0).max())
    assert worst < 1e-14
    print('iid gradient and second moment vs autograd', n, worst)


def stock(n):
    d = WIDTH[n]
    for i in range(5):
        np.testing.assert_array_equal(pack(checkpoint(i, 0, (d, n))), flat(initialize(i, (d, n))))
    root = model(n, 0)
    ref = initialize(0, (d, n))
    opt = th.optim.AdamW(ref.parameters(), lr=.04/np.sqrt(d), weight_decay=.001)
    clock = th.optim.lr_scheduler.LambdaLR(opt, lambda t: min(t/16384, 1)*max(.01, .01**(2*t/2**20)))
    g = th.Generator().manual_seed(31415)
    for t in range(160):
        x = th.randn(BATCH, n, generator=g)
        ys = labels(x)
        exact = teachers(x.double().numpy())
        for k, y in ys.items():
            np.testing.assert_array_equal(y.numpy(), exact[k])
            if k != 'N':
                assert (y != ys['N']).all()
        if t == 80:
            root = fork(root)
        a = 'Z' if t < 80 else 'N'
        update(root, rate(n, t), x, ys[a])
        opt.zero_grad(set_to_none=True)
        out = ref[1](ref[0](x.unsqueeze(2))[0][:, -1])
        th.nn.functional.cross_entropy(out, th.tensor(exact[a])).backward()
        opt.step()
        clock.step()
        np.testing.assert_array_equal(flat(root[0]), flat(ref))
        for p, q in zip(root[0].parameters(), ref.parameters()):
            for k, val in root[1].state[p].items():
                assert th.equal(val, opt.state[q][k])
    print('archive identities, labels vs CDF, 80 Z + 80 N fork stock optimizer exact', n)


if __name__ == '__main__':
    setup()
    print('torch', th.__version__, 'numpy', np.__version__, 'scipy', scipy.__version__)
    for n in WIDTH:
        stock(n)
        check_moment(n)
        t = time.process_time()
        for k in 'NZ':
            assert np.isfinite(predict(n, flat(initialize(0, (WIDTH[n], n))), k)[0]).all()
        print('forecast pilot', n, round(time.process_time()-t, 3), 'cpu_s')
        design.cache_clear()
