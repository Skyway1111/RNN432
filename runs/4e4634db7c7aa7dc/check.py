"""Compare the intervention loop with literal first-state detachment."""
import numpy as np
import torch

from az import tiny
from az.zoo import checkpoint
from train import CUT, OFFSET, TIMES, kernel, restore, run


def direct_grad(w, x, y):
    # Untie the first input copy. Its gradient is the path excluded by detach().
    a, R, O = w[:, :2], w[:, 2:6].view(-1, 2, 2), w[:, 6:].view(-1, 2, 2)
    b = a.detach().clone().requires_grad_()
    h = torch.relu(x[:, None] * b[:, None, :])
    z = torch.relu(h @ R.mT + y[:, None] * a[:, None, :])
    logits = z @ O.mT
    target = (y < x).long().repeat(len(w))
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target, reduction='sum')/len(x)
    return torch.autograd.grad(loss, (w, b))


def check_gradients():
    so = kernel()
    rng = np.random.default_rng(133)
    errors = []
    for i in range(32):
        w = tiny.initial(i)
        if i % 4 == 1:
            w[0] = 0
        if i % 4 == 2:
            w[0] = 1e-21
        if i % 4 == 3:
            w[1] = -1e-21
        data = rng.standard_normal((2, 1024))
        g, f = np.empty(10), np.empty(2)
        so.gradient(w, data, g)
        so.split(w, g, f)
        t = torch.from_numpy(w[None]).requires_grad_()
        direct, first = direct_grad(t, *torch.from_numpy(data))
        g[:2] -= f
        errors.append([np.max(abs(g-direct.numpy())), np.max(abs(f-first.numpy()))])
    diff = np.max(errors, axis=0)
    print('32 starts incl zero and tiny Wi, detached & feedback gradient max errors', diff)
    assert np.max(diff) < 1e-12


def check_steps(start):
    n = 2*CUT+2
    path = np.concatenate([run(start, OFFSET, 8, np.arange(n+1))[0],
                           run(start, OFFSET, times=np.arange(n+1), target=1)], axis=1)
    w = torch.nn.Parameter(torch.from_numpy(path[0].copy()))
    shadow = torch.nn.Parameter(w.detach()[5:7].clone())
    opt = torch.optim.AdamW([w, shadow], lr=0., weight_decay=.001, foreach=False)
    rng = np.random.default_rng(OFFSET)
    err = np.zeros(12)
    for t in range(n):
        lr = .04/np.sqrt(2) * (t/tiny.WARMUP) * .01**(2*t/2**20)
        opt.param_groups[0]['lr'] = lr
        data = rng.standard_normal((2, 1024))
        direct, f = direct_grad(w, *torch.from_numpy(data))
        g = direct.clone()
        g[:, :2] += f
        if t < CUT:
            g[1] = direct[1]
            g[2, :2] += f[2]
            g[3, :2] += torch.stack([-f[3, 1], f[3, 0]])
            g[4, :2] += torch.stack([f[4, 1], -f[4, 0]])
            g[8, 1] = direct[8, 1]
            g[9, 0] = direct[9, 0]
            g[10, 0] += f[10, 1]
            g[11, 0] -= f[11, 1]
        elif t < 2*CUT:
            g[7] = direct[7]
        w.grad = g
        with torch.no_grad():
            old = w[5:7, :2] * (1.-.001*lr)
            shadow.copy_(w[5:7])
            shadow.grad = direct[5:7]
            opt.step()
            if t < CUT and t:
                u, d = old-w[5:7, :2], old-shadow[:, :2]
                w[5, :2] = old[0] - (2*u[0].dot(d[0])/u[0].dot(u[0])*u[0]-d[0])
                w[6, :2] = old[1] - u[1]*d[1].norm()/u[1].norm()
        err = np.maximum(err, np.max(abs(w.detach().numpy()-path[t+1]), axis=1))
    print(f'{n} independent torch AdamW updates on all 8 main + 4 local arms max errors', err)
    assert err.max() < 1e-9


def check_restore(start):
    _, fork, _ = run(start, OFFSET, 2, np.array([0, CUT+1]))
    st = np.tile(fork, (3, 1, 1))
    st[:, 1] = 0
    st[2:4, 2, :2] = 0
    st[4:, 2] = 0
    w = torch.from_numpy(st[:, 0].copy()).requires_grad_()
    data = np.random.default_rng(OFFSET).standard_normal((CUT+1, 2, 1024))[-1]
    direct, first = direct_grad(w, *torch.from_numpy(data))
    g = direct.numpy()
    g[:, :2] += first.numpy()
    t = np.array([CUT+1]*4+[1]*2)[:, None]
    rate = .04/np.sqrt(2)*(CUT/tiny.WARMUP)*.01**(2*CUT/2**20)
    moment = .1*g/(1-.9**t)
    rms = np.sqrt((.999*st[:, 2]+.001*g*g)/(1-.999**t))
    expected = st[:, 0]*(1-.001*rate) - rate*moment/(rms+1e-8)
    err = abs(restore(fork, OFFSET, CUT+1)-expected).max()
    print('post-score moment ablations first-step max error vs direct autograd', err)
    assert err < 1e-12


def check():
    torch.set_num_threads(1)
    print('torch', torch.__version__, 'numpy', np.__version__)
    for i in range(5):
        np.testing.assert_array_equal(tiny.initial(i), np.concatenate([p.ravel() for p in checkpoint(i, 0, (2, 2))]))
    check_gradients()
    start = tiny.initial(0)
    check_steps(start)
    check_restore(start)
    times = np.arange(129)
    smoke = stock(start[None], [OFFSET], times)[0]
    np.testing.assert_allclose(smoke, run(start, OFFSET, 2, times)[0], atol=1e-12, rtol=0)
    ref = tiny.train(start, OFFSET)[TIMES, 0]
    pair = run(start, OFFSET, 2)[0]
    full = run(start, OFFSET, 12)[0]
    np.testing.assert_array_equal(ref, pair[:, 0])
    np.testing.assert_array_equal(pair, full[:, :2])
    print('5/5 starts archive exact. U stock, pair vs forks, bitwise equal at', len(TIMES), 'times through 16384')


def stock(starts, data_seeds, times=TIMES):
    """Independent paired replay with a literal detach and stock AdamW through warmup."""
    torch.set_num_threads(1)
    w = torch.nn.Parameter(torch.from_numpy(np.repeat(starts, 2, axis=0)))
    stop = torch.arange(len(w))[:, None, None] % 2 == 1
    opt = torch.optim.AdamW([w], lr=0., weight_decay=.001, foreach=False)
    rngs = [np.random.default_rng(s) for s in data_seeds]
    path = np.empty((len(starts), len(times), 2, 10))
    path[:, 0] = starts[:, None]
    watch = {e: i for i, e in enumerate(times)}
    for begin in range(0, times[-1], 64):
        n = min(times[-1]-begin, 64)
        batches = np.stack([r.standard_normal((n, 2, 1024)) for r in rngs], axis=1)
        for t, data in enumerate(torch.from_numpy(batches), begin):
            x, y = data.repeat_interleave(2, dim=0).unbind(1)
            a, R, O = w[:, None, :2], w[:, 2:6].view(-1, 2, 2), w[:, 6:].view(-1, 2, 2)
            h = torch.relu(x[..., None]*a)
            if t < CUT:
                h = torch.where(stop, h.detach(), h)
            logits = torch.relu(h @ R.mT + y[..., None]*a) @ O.mT
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), (y < x).long().ravel(), reduction='sum')
            (loss/1024).backward()
            opt.param_groups[0]['lr'] = .04/np.sqrt(2)*(t/tiny.WARMUP)*.01**(2*t/2**20)
            opt.step()
            if t+1 in watch:
                path[:, watch[t+1]] = w.detach().numpy().reshape(-1, 2, 10)
    return path


if __name__ == '__main__':
    check()
