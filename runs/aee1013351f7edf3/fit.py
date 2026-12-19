"""Matched CPU training and release. Audit before reading any outcomes."""
from copy import deepcopy
from hashlib import sha256
import os
import resource
import sys
import time

import numpy as np
import torch as th
from torch.nn.functional import cross_entropy

from az.zoo import initialize
from exchange import AFTER, ARMS, CACHE, CUT, END, KEYS, LR, POST, R, TIMES
from forecast import suffix

BATCH = 1024


def setup():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['OMP_NUM_THREADS'] == '2' and os.environ['OPENBLAS_NUM_THREADS'] == '1'
    th.set_num_threads(1)
    th.set_num_interop_threads(1)
    assert not th.cuda.is_available() and th.get_default_dtype() == th.float32
    CACHE.mkdir(exist_ok=True)


def state(seed):
    model = initialize(seed)
    return model, th.optim.AdamW(model.parameters(), lr=.01, weight_decay=.001)


def fork(pair):
    net, opt = deepcopy(pair)
    for p, q, s in zip(pair[0].parameters(), net.parameters(), opt.param_groups[0]['params'], strict=True):
        assert q is s and p.data_ptr() != q.data_ptr() and th.equal(p, q)
        for k, v in pair[1].state.get(p, {}).items():
            w = opt.state[q][k]
            assert th.equal(v, w) and v.data_ptr() != w.data_ptr()
    return net, opt


def params(pair, moments=False):
    model, opt = pair
    w = th.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
    if not moments:
        return w
    vectors = [[opt.state[p][k] for p in model.parameters()] for k in ('exp_avg', 'exp_avg_sq')]
    return np.stack([w]+[th.cat([v.ravel() for v in row]).numpy() for row in vectors])


def labels(x, g, post=False):
    u, ix = x.topk(3, dim=1)
    m, s, t = th.special.ndtr(u.double()).unbind(1)
    a, b = 8*(1-m), 8*(1-s)
    a = a/(a+s)
    b = t/(t+b)
    v = th.stack((a, (1-a)-b, b), 1).float()
    if not (v.min() >= 0 and v.max() <= 1):
        raise ValueError('exchange outside simplex')
    def put(z):
        return th.zeros_like(x).scatter_(1, ix, z)
    y = ix[:, 1].contiguous()
    e, mirror = put(v), put(v.flip(1))
    if post:
        return dict(N=y, E=e, U=y, V=mirror)
    coin = th.rand(len(y), dtype=th.float64, generator=g)
    sampled_rank = (coin >= a).long() + (coin >= 1-b).long()
    def pick(r):
        return ix.gather(1, r[:, None]).flatten()
    return dict(N=y, E=e, X=mirror, H=pick(sampled_rank), I=pick(2-sampled_rank),
                J=put(v.roll(-1, 0)), R=put(x.new_tensor([R, 1-2*R, R]).expand_as(v)),
                K=th.full_like(x, 2*R/9).scatter_(1, y[:, None], 1-2*R))


def logits(model, x):
    return model[1](model[0](x[..., None])[1][0])


def step(pair, t, x, target):
    model, opt = pair
    opt.zero_grad(set_to_none=True)
    z = logits(model, x)
    loss = cross_entropy(z, target)
    loss.backward()
    opt.param_groups[0]['lr'] = LR[t]
    opt.step()
    return loss.item(), z.detach().abs().max().item()


def digest(data):
    return sha256(data.tobytes()).hexdigest()


def train(seed, stop=END, freeze=False):
    g, coin = (th.Generator().manual_seed(seed+j*1000000) for j in (1, 2))
    models = {'N': state(seed)}
    for a in ARMS[1:]:
        models[a] = fork(models['N'])
    weights = [params(models['N'])]
    health = [(0., 0., 0., 0.)]
    extras = {}
    counts = {}
    ties = 0
    for t in range(stop):
        if t == CUT:
            models = {a: models[a] for a in 'NE'}
            models.update({a: fork(models['E']) for a in 'UV'})
            extras['state'] = params(models['E'], True)
            extras['post'] = suffix(extras['state'])
            if freeze:
                path = CACHE / f'suffix{seed}.npy'
                np.save(path, extras['post'])
                print(f'before suffix seed={seed} SHA256={digest(extras["post"])}', flush=True)
        x = th.randn(BATCH, 10, generator=g)
        targets = labels(x, coin, t>=CUT)
        assert tuple(targets) == tuple(models)
        if t % 128 == 0:
            ties += (x.topk(4, 1).values.diff(dim=1) == 0).any(1).sum().item()
        save = t+1 in TIMES or t+1-CUT in AFTER
        for arm, pair in models.items():
            loss, top = step(pair, t, x, targets[arm])
            if not (0 <= loss < float('inf') and top < float('inf')):
                raise FloatingPointError((seed, arm, t, loss, top))
            n, s, peak, maxz = counts.get(arm, (0, 0., 0., 0.))
            counts[arm] = n+1, s+loss, max(peak, loss), max(maxz, top)
            if save:
                w = params(pair)
                assert np.isfinite(w).all() and all(v['step'].item() == t+1 for v in pair[1].state.values())
                assert KEYS[len(weights)] == (arm, t+1)
                weights.append(w)
                n, s, peak, maxz = counts.pop(arm)
                health.append((s/n, peak, maxz, abs(w).max()))
    assert len(weights) == sum(t<=stop for _, t in KEYS)
    return dict(weights=np.stack(weights), health=np.asarray(health), ties=np.asarray(ties), **extras)


def run(mode, seeds):
    setup()
    for seed in seeds:
        before = time.process_time()
        data = train(seed, 1024 if mode == 'pilot' else END, mode == 'train')
        path = CACHE / f'train{seed}.npz'
        if mode == 'train':
            np.savez(path, **data)
        elif mode == 'replay':
            with np.load(path) as old:
                for k, v in data.items():
                    np.testing.assert_array_equal(v, old[k])
        print(f'{mode} seed={seed} cpu={time.process_time()-before:.3f}s '
              f'rss={resource.getrusage(0).ru_maxrss/1024:.1f}MiB', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], map(int, sys.argv[2:]))
