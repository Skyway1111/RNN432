"""ARC prefix at the original decay horizon. Capture one update on the GPU."""
import argparse
import hashlib
import os
import resource
import time
from pathlib import Path

START = time.monotonic()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch as th
from torch import nn

from az.zoo import checkpoint
from forecast import ARMS, WARM, schedules

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
GRID = 512
ALL = (*ARMS, 'wd')
RATES = schedules()[:, :WARM]
N = (WARM, WARM, WARM, WARM, 4096)
TRACK = [f'w{i}' for i in range(5)]


def model(seed):
    th.manual_seed(seed)
    return nn.ModuleList([nn.RNN(1, 16, nonlinearity='relu', bias=False, batch_first=True),
                          nn.Linear(16, 10, bias=False)])


def update(net, opt):
    opt.zero_grad(set_to_none=True)
    x = th.randn(1024, 10, device='cuda')
    y = x.argsort(-1)[:, -2]
    _, h = net[0](x[..., None])
    loss = nn.functional.cross_entropy(net[1](h.squeeze(0)), y)
    loss.backward()
    opt.step()
    return x, loss


def weights(net):
    return nn.utils.parameters_to_vector([p.detach() for p in net.parameters()])


class Trainer:
    def __init__(self, wd):
        self.net = model(43190).cuda()
        self.rates = th.zeros(WARM, device='cuda')
        self.t = th.zeros(1, device='cuda', dtype=th.long)
        self.lr = th.zeros(1, device='cuda')
        self.opt = th.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=wd,
                                 fused=True, capturable=True)
        stream = th.cuda.Stream()
        stream.wait_stream(th.cuda.current_stream())
        with th.cuda.stream(stream):
            for _ in range(4):
                update(self.net, self.opt)
        th.cuda.current_stream().wait_stream(stream)
        self.graph = th.cuda.CUDAGraph()
        with th.cuda.graph(self.graph):
            self.lr.copy_(self.rates.gather(0, self.t))
            self.t.add_(1)
            self.x, self.loss = update(self.net, self.opt)

    def reset(self, seed, rates):
        self.net.load_state_dict(model(seed).state_dict())
        for state in self.opt.state.values():
            for value in state.values():
                value.zero_()
        self.rates.copy_(th.as_tensor(rates))
        self.t.zero_()
        th.cuda.manual_seed(seed)

    def run(self, seed, rates, n):
        self.reset(seed, rates)
        ws = [weights(self.net)]
        samples = []
        for _ in range(n // GRID):
            for _ in range(GRID):
                self.graph.replay()
            ws.append(weights(self.net))
            samples.append(self.x[0].clone())
        assert self.t.item() == n and all(s['step'].item() == n for s in self.opt.state.values())
        assert self.lr.item() == np.float32(rates[n-1])
        result = th.stack(ws).cpu().numpy()
        assert np.isfinite(result).all() and np.isfinite(self.loss.item())
        return result, th.stack(samples).cpu().numpy()


def check_init():
    for seed in range(5):
        source = np.concatenate([w.ravel() for w in checkpoint(seed, 0)])
        np.testing.assert_array_equal(weights(model(seed)).numpy(), source)
    print('All 432 initial weights exact vs archived s0..4')
    np.testing.assert_array_equal(RATES[0, :4096] * .001, RATES[1, :4096] * .00025)
    print('Fast with .00025 decay matches all 4096 ARC shrink factors')


def check_update(trainer, seed, wd, warmup):
    # Compare to the published loop, including stock eager AdamW and LambdaLR.
    net = model(seed).cuda()
    opt = th.optim.AdamW(net.parameters(), lr=.01, weight_decay=wd)
    scheduler = th.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(t / warmup, 1) * max(.01 ** (2*t / 2**20), .01))
    xs, ws, rs = [], [], []
    for _ in range(32):
        rs.append(opt.param_groups[0]['lr'])
        x, _ = update(net, opt)
        scheduler.step()
        xs.append(x)
        ws.append(weights(net))

    rates = RATES[int(warmup == 4096)]
    trainer.reset(seed, rates)
    errors = []
    for x, w, r in zip(xs, ws, rs):
        trainer.graph.replay()
        assert trainer.lr.item() == np.float32(r) and th.equal(x, trainer.x)
        errors.append((w - weights(trainer.net)).abs().max().item())
    print(f'pilot={seed} wd={wd} warmup={warmup} 32 updates: all batches/rates exact, '
          f'peak |delta weight| vs eager stock={max(errors):.3g}')
    assert max(errors) < 2e-5


def train_seed(seed, trainers, mode):
    samples, tensors = None, {}
    start = time.monotonic()
    for j, (name, n) in enumerate(zip(ALL, N)):
        w, probe = trainers[int(name == 'wd')].run(seed, RATES[j if j < 4 else 1], n)
        if samples is None:
            samples = probe
        else:
            np.testing.assert_array_equal(probe, samples[:len(probe)])
            np.testing.assert_array_equal(w[0], tensors['w0'][0])
        tensors[TRACK[j]] = w
    path = CACHE / f'{seed}.npz'
    digest = hashlib.sha256(b''.join(v.tobytes() for v in tensors.values())).hexdigest()
    if mode == 'replay':
        with np.load(path) as first:
            for key in TRACK:
                np.testing.assert_array_equal(tensors[key], first[key])
        print('Replay bit-identical for every checkpoint, every arm')
    else:
        np.savez(path, **tensors)
    print(f'seed={seed} weights_sha256={digest} paired probes=all elapsed={time.monotonic()-start:.3f}s')


def setup():
    assert th.cuda.is_available()
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False
    th.cuda.set_per_process_memory_fraction(min(.8, 6*2**30/th.cuda.get_device_properties(0).total_memory))
    print(f'torch={th.__version__} cuda={th.version.cuda} cudnn={th.backends.cudnn.version()} '
          f'gpu={th.cuda.get_device_name()} threads={th.get_num_threads()}')
    CACHE.mkdir(exist_ok=True)


def cost():
    th.cuda.synchronize()
    elapsed = time.monotonic() - START
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    mem = th.cuda.max_memory_reserved()/2**20
    print(f'process={elapsed:.3f}s RSS_peak={rss:.1f}MiB cuda_reserved_peak={mem:.1f}MiB')
    assert rss < 4096 and mem < 8192


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['init', 'pilot', 'train', 'replay'])
    p.add_argument('first', type=int, nargs='?', default=43200)
    p.add_argument('count', type=int, nargs='?', default=1)
    args = p.parse_args()
    if args.mode == 'init':
        check_init()
        raise SystemExit
    setup()
    trainers = [Trainer(.001), Trainer(.00025)]
    if args.mode == 'pilot':
        check_init()
        check_update(trainers[0], 43190, .001, 16384)
        check_update(trainers[1], 43191, .00025, 4096)
        start = time.monotonic()
        w, _ = trainers[0].run(43190, RATES[0], 4096)
        elapsed = time.monotonic() - start
        print(f'pilot 4096 updates {elapsed:.3f}s projected 64x69632={elapsed*1088:.1f}s')
    else:
        for i in range(args.first, args.first + args.count):
            train_seed(i, trainers, args.mode)
    cost()
