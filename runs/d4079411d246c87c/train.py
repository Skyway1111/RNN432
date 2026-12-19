"""ARC CUDA-graph prefix, adapting 614d470 training-forecast. The only edit is to targets."""
import os
import resource
import sys
import time
from hashlib import sha256
from math import sqrt

START = time.monotonic()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch as th
from torch import nn

from az.zoo import checkpoint
from spec import CACHE, PILOT, SPLIT, STOP, SWITCH, TIMES

t = np.arange(STOP)
RATES = (.01 * np.minimum(t/16384, 1.) * np.maximum(.01**(2*t/2**20), .01)).astype('f')


def model(seed):
    th.manual_seed(seed)
    return nn.ModuleList([nn.RNN(1, 16, nonlinearity='relu', bias=False, batch_first=True),
                          nn.Linear(16, 10, bias=False)])


def weights(net):
    return nn.utils.parameters_to_vector([p.detach() for p in net.parameters()])


def labels(x, j, sampler=None):
    order = x.argsort(-1)
    y = order[:, -2:]
    if j is None:
        return y[:, 0]
    # A record at j shifts both remaining candidates down one rank.
    last = x[:, j:j+1]
    second = x.gather(1, y[:, :1])
    pos = th.where(last > second, order[:, -3:-1], y)  # second, max of remaining
    vals = x.gather(1, pos)
    h = th.erfc(vals[:, 1:] * (1/sqrt(2)))
    l = th.erfc(vals[:, :1] * (-1/sqrt(2)))
    p = th.where(last != second, h/(h+l), 0.)
    if sampler is not None:
        pick = th.rand(p.shape, device=x.device, generator=sampler) < p
        return th.where(pick[:,0], pos[:,1], pos[:,0])
    return th.zeros_like(x).scatter_(1, pos, th.cat((1-p, p), 1))


def update(net, opt, j, sampler=None):
    opt.zero_grad(set_to_none=True)
    x = th.randn(1024, 10, device='cuda')
    target = labels(x, j, sampler)
    _, h = net[0](x[..., None])
    loss = nn.functional.cross_entropy(net[1](h.squeeze(0)), target)
    loss.backward()
    opt.step()
    return x, loss


def independent(x, j):
    """Reference teacher from only the other nine, including ties."""
    from scipy.special import ndtr
    rows = np.arange(len(x))
    keep = np.delete(np.arange(10), j)
    b, a = keep[x[:, keep].argsort(axis=1)[:, -2:].T]
    m, s = x[rows, a], x[rows, b]
    h, l = ndtr(-m), ndtr(s)
    y = np.zeros_like(x)
    y[rows, a], y[rows, b] = h/(h+l), l/(h+l)
    middle = (s <= x[:, j]) & (x[:, j] <= m)
    y[middle] = np.eye(10)[x[middle].argsort(axis=1)[:, -2]]
    return y


def check_init():
    for seed in range(5):
        source = np.concatenate([w.ravel() for w in checkpoint(seed, 0)])
        np.testing.assert_array_equal(weights(model(seed)).numpy(), source)
    stock = [.01*(min(i/16384, 1)*max(.01**(2*i/2**20), .01)) for i in range(STOP)]
    np.testing.assert_array_equal(RATES, np.asarray(stock, 'f'))
    print('Init s0..4 exact, all LR against ARC exact float32, LR t=0,16384,65536,last', RATES[[0,16384,SWITCH,-1]])
    x = np.random.default_rng(PILOT).normal(size=(8192, 10))
    for j in (9, 8):
        y = labels(th.tensor(x), j).numpy()
        np.testing.assert_allclose(y, independent(x, j), atol=2e-15)
        np.testing.assert_allclose(y.sum(1), 1, atol=2e-15)
        p = np.arange(10)
        p[8:] = [9, 8]
        np.testing.assert_array_equal(y, labels(th.tensor(x[:, p]), 17-j).numpy()[:, p])
    print('CPU labels equal explicit other-nine scipy teacher and permutation control on 8192 pilot draws')


class Trainer:
    def __init__(self):
        self.net = model(PILOT).cuda()
        self.t = th.zeros(1, device='cuda', dtype=th.long)
        self.lr = th.zeros(1, device='cuda')
        self.opt = th.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=.001,
                                 fused=True, capturable=True)
        self.rates = th.tensor(RATES, device='cuda')
        self.graph, self.x, self.loss = {}, {}, {}
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for j in [None, 9, 8, None]:
                update(self.net, self.opt, j)
        th.cuda.current_stream().wait_stream(stream)
        for j in [None, 9, 8]:
            self.capture(j, j)

    def capture(self, name, j, sampler=None):
        graph = th.cuda.CUDAGraph()
        if sampler is not None:
            graph.register_generator_state(sampler)
        with th.cuda.graph(graph):
            self.lr.copy_(self.rates.gather(0, self.t))
            self.t.add_(1)
            self.x[name], self.loss[name] = update(self.net, self.opt, j, sampler)
        self.graph[name] = graph

    def reset(self, seed):
        self.net.load_state_dict(model(seed).state_dict())
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()
        self.t.zero_()
        th.cuda.manual_seed(seed)

    def state(self):
        return [self.t, self.lr, *(p.detach() for p in self.net.parameters()),
                *(v for s in self.opt.state.values() for v in s.values())]

    def run(self, j, grid):
        w, probes, losses = [], [], []
        replay = self.graph[j].replay
        for a, b in zip(grid, grid[1:]):
            for _ in range(b-a):
                replay()
            w.append(weights(self.net))
            probes.append(self.x[j][0].clone())
            losses.append(self.loss[j].clone())
        assert self.t.item() == grid[-1] and self.lr.item() == RATES[grid[-1]-1]
        assert all(s['step'].item() == grid[-1] for s in self.opt.state.values())
        assert th.isfinite(th.stack(losses)).all().item()
        return th.stack(w), th.stack(probes)

    def save_state(self):
        return [v.cpu() for v in self.state()], th.cuda.get_rng_state()

    def restore(self, snapshot):
        state, rng = snapshot
        for a, b in zip(self.state(), state, strict=True):
            a.copy_(b)
        th.cuda.set_rng_state(rng)

    def train(self, seed, save=False, grid=TIMES, split=SPLIT):
        draws, snapshots, starts = [], [], []
        for j in (None, 9, 8):
            self.reset(seed)
            initial = weights(self.net)
            pre, x0 = self.run(j, grid[:split+1])
            starts.append(self.save_state())
            post, x1 = self.run(None, grid[split:])
            draws.append(th.cat((x0, x1)))
            snapshots.append(th.cat((initial[None], pre, post)))
        if save:
            th.save(starts, CACHE / f'fork{seed}.pt')
        self.restore(starts[1])
        keep, xk = self.run(9, grid[split:])
        assert th.equal(draws[0][split:], xk)
        assert all(th.equal(draws[0], z) for z in draws[1:])
        assert all(th.equal(snapshots[0][0], z[0]) for z in snapshots[1:])
        snapshots.append(th.cat((snapshots[1][:split+1], keep)))
        out = th.stack(snapshots).cpu().numpy()
        assert np.isfinite(out).all()
        return out


def pilot(trainer):
    for j in (None, 9, 8):
        seed = PILOT + (j == 8)
        net = model(seed).cuda()
        opt = th.optim.AdamW(net.parameters(), lr=.01, weight_decay=.001)
        schedule = th.optim.lr_scheduler.LambdaLR(
            opt, lambda t: min(t/16384, 1)*max(.01**(2*t/2**20), .01))
        batches, ws, max_y = [], [], 0.
        for i in range(32):
            assert np.float32(opt.param_groups[0]['lr']) == RATES[i]
            x = th.randn(1024, 10, device='cuda')
            y = x.argsort(-1)[:, -2] if j is None else th.tensor(
                independent(x.cpu().double().numpy(), j), dtype=x.dtype, device=x.device)
            max_y = max(max_y, (labels(x, j)-y).abs().max().item())
            loss = nn.functional.cross_entropy(net[1](net[0](x[..., None])[1].squeeze(0)), y)
            loss.backward()
            opt.step()
            schedule.step()
            opt.zero_grad()
            batches.append(x)
            ws.append(weights(net))
        trainer.reset(seed)
        max_w = 0.
        for i in range(32):
            trainer.graph[j].replay()
            assert trainer.lr.item() == RATES[i] and th.equal(batches[i], trainer.x[j])
            max_w = max(max_w, (ws[i]-weights(trainer.net)).abs().max().item())
        print(f'pilot {seed} j={j} zero-based, 32 stock eager steps, batches and LR exact, max target err {max_y:.3g} weight err {max_w:.3g}')
        assert max_w < 2e-5 and max_y < 2e-6
    for j in (None, 9, 8):
        trainer.reset(PILOT)
        start = time.monotonic()
        _, probes = trainer.run(j, [0, 1024, 4096, 8192])
        elapsed = time.monotonic()-start
        if j is None:
            ref = probes
        assert th.equal(ref, probes)
        print(f'pilot j={j} 8192 steps {elapsed:.3f}s {elapsed/8192*1e6:.2f} us/update')


def fork_check(trainer):
    grid = np.array([0, 128, 256, 257, 512])
    out = trainer.train(PILOT, grid=grid, split=2)
    trainer.reset(PILOT)
    uninterrupted, _ = trainer.run(9, grid)
    np.testing.assert_array_equal(out[3, 1:], uninterrupted.cpu().numpy())
    assert not np.array_equal(out[3, -1], out[1, -1])
    print('Pilot fork t256: all paired, K exact vs uninterrupted T, resuming natural labels changes weights')


def setup():
    assert th.cuda.is_available()
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.8, 7*2**30/th.cuda.get_device_properties(0).total_memory))
    print(f'torch={th.__version__} cuda={th.version.cuda} cudnn={th.backends.cudnn.version()} '
          f'gpu={th.cuda.get_device_name()} threads={th.get_num_threads()}')


def cost():
    th.cuda.synchronize()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    mem = th.cuda.max_memory_reserved()/2**20
    print(f'process={time.monotonic()-START:.3f}s RSS_peak={rss:.1f}MiB cuda_reserved_peak={mem:.1f}MiB')
    assert rss < 4096 and mem < 8192


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        check_init()
        raise SystemExit
    setup()
    trainer = Trainer()
    fork_check(trainer)
    if mode == 'pilot':
        pilot(trainer)
    else:
        assert mode in ('train', 'replay')
        first, count = map(int, sys.argv[2:4])
        for seed in range(first, first+count):
            start = time.monotonic()
            out = trainer.train(seed, save=True)
            path = CACHE / f'{seed}.npy'
            if mode == 'replay':
                np.testing.assert_array_equal(out, np.load(path))
                trainer.reset(seed)
                continuous, _ = trainer.run(9, TIMES)
                np.testing.assert_array_equal(out[3, 1:], continuous.cpu().numpy())
                print('Exact replay at every checkpoint, four arms and K uninterrupted')
            else:
                np.save(path, out)
            print(f'seed={seed} sha256={sha256(out.tobytes()).hexdigest()} paired=all {time.monotonic()-start:.3f}s')
    cost()
