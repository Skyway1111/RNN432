"""Matched training pairs for the crossed teacher experiment."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch as th
from az.field import terms
from az.zoo import flat, initialize

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'.cache'
CELLS = [(d, n) for n in (3, 10) for d in (4, 16)]
FIRST, BATCH = 947000, 1024
STEPS = (128, 256, 512, 1024, 2048)
RATES = {4: .02, 16: .01}


def setup():
    th.set_num_threads(1)
    th.set_num_interop_threads(1)
    assert th.get_num_threads() == th.get_num_interop_threads() == 1
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not th.cuda.is_available()
    assert th.get_default_dtype() == th.float32
    CACHE.mkdir(exist_ok=True)


def pairs(n, t):
    main = 'H' if n == 3 else 'HE'
    return main + ('ABXOU' + ('KML' if n == 10 else '') + main.lower() if t <= 1024 else '')


def arms(n, t):
    both = [p+q for p in pairs(n, t) for q in 'YZ']
    repeats = (['HR'] if n == 3 else ['HR', 'ER']) if t <= 1024 else []
    return both + repeats


def keys(n):
    return [('I', 0)] + [(arm, t) for t in STEPS for arm in arms(n, t)]


def split(d, n):
    return dict(all=slice(None), i=slice(d), r=slice(d, d+d*d), o=slice(-d*n, None))


def rate(d, t):
    return RATES[d] * (min(t/16384, 1)*max(.01**(2*t/2**20), .01))


def base(x, counts=None):
    """Stable ascending order, reversed at upper end. Reuse order for reflection."""
    val, idx = x.sort(dim=1, stable=True)
    n = x.size(1)
    hi, lo = idx[:, -1], idx[:, 0]
    if n == 3:
        m, t = -val[:, -1], val[:, 0]
        up = m > t
        z = th.where(up, hi, lo)
        y = idx[:, 1]
        yr, zr, borders = y, z, (m == t)
    else:
        tail = th.special.erfc(th.cat((val[:, -4:], -val[:, :4].flip(1)), 1).double()/2**.5)
        a, b, _, c, e, f, _, g = tail.unbind(1)
        up, down = c > a-b, g > e-f
        y, yr = idx[:, -2], idx[:, 1]
        z = th.where(up, hi, idx[:, -3])
        zr = th.where(down, lo, idx[:, 2])
        borders = (c == a-b) | (g == e-f)
    if counts is not None:
        counts += np.array([len(x), (val[:, 1:] == val[:, :-1]).any(1).sum().item(),
                            borders.sum().item(), up.sum().item(), (zr == z).sum().item()])
    return y, z, yr, zr, idx


def targets(x, eye, coins, sham, counts):
    """Y,Z are the two forks. Signed sources exclude the model correction."""
    n = x.size(1)
    y, z, yr, zr, order = base(x, counts)
    r = dict(HY=y, HZ=z, hY=y, hZ=z)
    if n == 3:
        ey, ez = eye[y], eye[z]
    else:
        ey, ez = (eye[y]+eye[yr])*.5, (eye[z]+eye[zr])*.5
        coin = th.randint(2, (len(x),), generator=coins, dtype=th.bool)
        c = th.where(z == order[:, -1], order[:, -3], order[:, -1])
        aux = th.cat([order[:, :-3], c[:, None]], 1)
        i = th.randint(n-2, (len(x), 1), generator=sham)
        j = th.randint(n-3, (len(x), 1), generator=sham)
        first = aux.gather(1, i).flatten()
        second = aux.gather(1, j+(j >= i)).flatten()
        linear = terms(n)[2]*(x-x.mean(1, keepdim=True))
        r.update(EY=ey, EZ=ez, eY=ey, eZ=ez,
                 KY=th.where(coin, y, yr), KZ=th.where(coin, z, zr),
                 MY=(eye[y]+eye[first])*.5, MZ=(eye[z]+eye[second])*.5,
                 LY=eye[y]-1/n-linear, LZ=eye[z]-1/n-linear)
    common, diff = (ey+ez)*.5-1/n, (ey-ez)*.5
    if n == 3:
        odd = th.where(z == order[:, -1], 1., -1.)[:, None]*common
    else:
        odd = (.6**.5/4)*(eye[y]+eye[z]-eye[yr]-eye[zr])
    rand = odd*(2*th.randint(2, (len(x), 1), generator=coins)-1)
    r.update(AY=ey-1/n, AZ=ez-1/n, BY=diff, BZ=-diff, XY=diff, XZ=-diff,
             OY=odd+diff, OZ=odd-diff, UY=rand+diff, UZ=rand-diff)
    return r


def generator(seed):
    return th.Generator(device='cpu').manual_seed(seed)


def state(d, n, seed):
    net = initialize(seed, (d, n))
    return net, th.optim.AdamW(net.parameters(), lr=RATES[d], weight_decay=.001)


def backward(net, x, k, target):
    z = net[1](net[0](x[..., None])[1][0])
    if k[0] in 'AX':
        (-target*z).sum().div_(len(x)).backward()
    elif k[0] in 'BOUL':
        z.backward((z.detach().softmax(1)-1/x.size(1)-target)/len(x))
    else:
        th.nn.functional.cross_entropy(z, target).backward()


def update(pair, lr, x, k, target):
    net, opt = pair
    opt.zero_grad(set_to_none=True)
    backward(net, x, k, target)
    opt.param_groups[0]['lr'] = lr
    opt.step()


class Group:
    """AdamW is elementwise. Share one optimizer clock across independent equal-rate trajectories."""

    def __init__(self, labels, d, n, seed):
        self.nets = {k:initialize(seed,(d,n)) for k in labels}
        params = [p for net in self.nets.values() for p in net.parameters()]
        self.sizes = [p.numel() for p in params]
        self.w = th.nn.Parameter(th.nn.utils.parameters_to_vector(params).detach())
        th.nn.utils.vector_to_parameters(self.w, params)
        self.w.grad = th.zeros_like(self.w)
        for p,g in zip(params,self.w.grad.split(self.sizes)):
            p.grad = g.view_as(p)
        self.opt = th.optim.AdamW([self.w],lr=RATES[d],weight_decay=.001)

    def step(self, lr, x, fresh, q):
        self.w.grad.zero_()
        for k,net in self.nets.items():
            backward(net, fresh if k.endswith('R') else x, k, q[k])
        self.opt.param_groups[0]['lr'] = lr
        self.opt.step()

    def snapshot(self,t):
        o = self.opt.state[self.w]
        assert o['step'].item()==t
        buffers = iter(zip(self.w.grad.split(self.sizes),o['exp_avg'].split(self.sizes),
                           o['exp_avg_sq'].split(self.sizes)))
        for k,net in self.nets.items():
            norms = []
            for p in net.parameters():
                g,a,b = next(buffers)
                assert p.grad.data_ptr()==g.data_ptr()
                m = a.view_as(p)/(1-.9**t)
                v = (b.view_as(p)/(1-.999**t)).sqrt()
                norms.append([z.norm().item() for z in (p.grad,m,v,m/(v+1e-8))])
            yield k,(flat(net),norms)


def train(d, n, seed, stop=STEPS[-1]):
    rng, rep, coins, sham = [generator(seed+1_000_000*i) for i in range(1, 5)]
    eye = th.eye(n)
    main = arms(n,2048)
    aux = [k for k in arms(n,1) if k not in main]
    groups = [Group(keys,d,n,seed) for keys in
              (main,[k for k in aux if k[0].isupper()],[k for k in aux if k[0].islower()])]
    initial = flat(groups[0].nets['HY'])
    assert all(np.array_equal(flat(net),initial) for group in groups for net in group.nets.values())
    snaps = {('I', 0): initial}
    diagnostics = [np.zeros((3, 4))]
    counts = np.zeros((2, 5), np.int64)
    for t in range(stop):
        x = th.randn(BATCH, n, generator=rng)
        if t < 1024:
            q = targets(x, eye, coins, sham, counts[0])
            fresh = th.randn(BATCH, n, generator=rep)
            _, z, _, zr, _ = base(fresh, counts[1])
            q['HR'] = z
            if n == 10:
                q['ER'] = (eye[z]+eye[zr])*.5
        else:
            y, z, yr, zr, _ = base(x, counts[0])
            q = dict(HY=y, HZ=z)
            if n == 10:
                q.update(EY=(eye[y]+eye[yr])*.5, EZ=(eye[z]+eye[zr])*.5)
        lr = rate(d, t)
        groups[0].step(lr,x,None,q)
        if t < 1024:
            groups[1].step(lr,x,fresh,q)
            groups[2].step(rate(20-d,t),x,None,q)
        if t+1 in STEPS:
            active = groups if t<1024 else groups[:1]
            records = dict(item for group in active for item in group.snapshot(t+1))
            for arm in arms(n,t+1):
                w,norms = records[arm]
                snaps[arm,t+1] = w
                diagnostics.append(norms)
    assert list(snaps) == [k for k in keys(n) if k[1] <= stop]
    w = np.stack(list(snaps.values())).astype('f')
    g = np.array(diagnostics, dtype='f')
    assert np.isfinite(w).all() and np.isfinite(g).all()
    return dict(w=w, g=g, counts=counts)


def pack(count, dest):
    for d, n in CELLS:
        store = [dict(np.load(CACHE/f'{d}_{n}_{seed}.npz')) for seed in range(FIRST, FIRST+count)]
        block = {k: np.stack([data[k] for data in store]) for k in store[0]}
        print('pack', d, n, block['w'].shape, block['counts'].sum(0).tolist())
        np.savez_compressed(dest/f'weights{d}_{n}.npz', **block)


def run(mode, seed, stop):
    start = time.process_time()
    for d, n in CELLS:
        t = time.process_time()
        data = train(d, n, seed, stop)
        file = CACHE/f'{d}_{n}_{seed}.npz'
        if mode == 'train':
            assert seed >= FIRST and stop == STEPS[-1]
            np.savez(file, **data)
        elif mode == 'replay':
            with np.load(file) as ref:
                for k in data:
                    np.testing.assert_array_equal(data[k], ref[k])
        else:
            assert mode == 'pilot' and seed < FIRST
        print(mode, seed, d, n, stop, 'snaps', len(data['w']),
              'cpu_s', round(time.process_time()-t, 3), flush=True)
    print('total', seed, round(time.process_time()-start, 3), flush=True)


if __name__ == '__main__':
    setup()
    action = sys.argv[1]
    if action == 'pack':
        pack(int(sys.argv[2]), Path(sys.argv[3]))
    elif action == 'pilot':
        run('pilot', 0, int(sys.argv[2]))
    else:
        for arg in sys.argv[2:]:
            run(action, int(arg), STEPS[-1])
