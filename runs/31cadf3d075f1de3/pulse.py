"""Fork only the centered teacher. All models use the stock CPU optimizer and forward pass."""
from copy import deepcopy
from math import isfinite, sqrt
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch as th
from torch import nn

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache'
FIRST = 785000
BATCH = 1024
RATIO = 5770 / 26163
TIMES = (0, 128, 512, 1024, 1536, 2048, 2176, 2560, 3072, 4096, 4224, 4608, 5120, 6144)
# Fork source, first unshared step (zero-based), pulse end (exclusive), end of observation.
ARMS = {'N': (None, 0, 0, 6144), 'R': ('N', 0, 0, 4096),
        **{a: ('N', 0, 2048, 4096 if a in 'MSCA' else 2560) for a in 'MSCAFKD'},
        'E': ('M', 512, 512, 4096),
        **{'L'+a: ('N', 2048, 4096, 4608 if a == 'K' else 6144) for a in 'MSCAFK'}}
EXTRA = {'N': (None, 0, 0, 2176),
         **{'J'+a: ('N', 2048, 2176, 3072) for a in 'MC'},
         **{'V'+a: ('N', 2048, 4096, 4608) for a in 'MCAK'}}


def keys(arms):
    return [('N', 0)] + [(a, t) for t in TIMES for a, (_, start, _, end) in arms.items() if start < t <= end]


KEYS = keys(ARMS)
MORE = keys(EXTRA)
TOTAL = sum(end-start for _, start, _, end in ARMS.values())
HEALTH = ('steps', 'grad2_mean', 'grad_peak', 'logit_peak', 'CE_mean', 'CE_peak',
          'objective_min', 'negative_batches', 'parameter_peak')
TEACH = ('power', 'edit2', 'dot_T', 'dot_A', 'negative_entry', 'over_one_entry',
         'outside_row', 'min_target', 'max_target', 'sum_error_peak')
RATE = [.01 * (min(t/2**14, 1) * max(.01**(2*t/2**20), .01)) for t in range(6144)]


def setup():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    th.set_num_threads(1)
    th.set_num_interop_threads(1)
    assert not th.cuda.is_available() and th.get_default_dtype() == th.float32
    CACHE.mkdir(exist_ok=True)


def model(seed):
    th.random.default_generator.manual_seed(seed)
    net = nn.ModuleList([nn.RNN(1, 16, bias=False, batch_first=True, nonlinearity='relu'),
                         nn.Linear(16, 10, bias=False)])
    return net, th.optim.AdamW(net.parameters(), lr=.01, weight_decay=.001)


def fork(state):
    net, opt = deepcopy(state)
    for p, q, s in zip(state[0].parameters(), net.parameters(), opt.param_groups[0]['params'], strict=True):
        assert q is s and p.data_ptr() != q.data_ptr() and th.equal(p, q)
        for k, v in state[1].state.get(p, {}).items():
            u = opt.state[q][k]
            assert th.equal(u, v) and u.data_ptr() != v.data_ptr()
    return net, opt


def vector(net):
    return nn.utils.parameters_to_vector(net.parameters()).detach().numpy()


def logits(net, x):
    return net[1](net[0](x[..., None])[1].squeeze(0))


def batch(g):
    x = th.randn(BATCH, 10, generator=g)
    return x, x.argsort(-1)[:, -2]


def draws_for_edits(x, g):
    return th.rand(len(x), 11, dtype=th.float64, generator=g)


def edits(x, y, g):
    """Return each centered teacher minus T, using the same permutation within a row."""
    u = th.special.ndtr(x)
    p = 9*(1-u)*u**8
    a = (10/9)*(p-p.mean(1, keepdim=True))
    t = th.full_like(x, -.1).scatter_(1, y[:, None], .9)
    b = t-a
    draws = draws_for_edits(x, g)
    perm = draws[:, :10].argsort(1)
    pb = b.gather(1, perm)
    k = (sqrt(RATIO)-1)*t
    return t, a, {'M': pb-b, 'S': (draws[:, 10:] >= RATIO)*(t.gather(1, perm)-t),
                  'C': k+pb, 'A': -b, 'F': pb, 'K': k, 'D': a.gather(1, perm)-a}


def audit(t, a, changes):
    rows = []
    for name, edit in changes.items():
        c = t.double() + edit
        q = c + .1
        # Ignore FP32 roundoff at the simplex boundary.
        neg, hi = q < -1e-6, q > 1+1e-6
        vals = [(v.sum(1)).mean().item() for v in (c*c, edit.double()**2, c*t, c*a)]
        vals += [z.double().mean().item() for z in (neg, hi, (neg|hi).any(1))]
        rows.append(vals + [q.min().item(), q.max().item(), c.sum(1).abs().max().item()])
    return np.array(rows)


def update(state, step, x, y, change, counts):
    net, opt = state
    opt.zero_grad(set_to_none=True)
    z = logits(net, x)
    ce = nn.functional.cross_entropy(z, y)
    loss = ce if change is None else ce - (z*change).sum()/len(y)
    loss.backward()
    top = z.detach().abs().max().item()
    value, objective = ce.item(), loss.item()
    grad2 = sum(p.grad.square().sum().item() for p in net.parameters())
    if not isfinite(top+value+objective+grad2) or top > 1e4:
        raise FloatingPointError((top, value, objective, grad2))
    counts[0] += 1
    counts[1] += grad2
    counts[2] = max(counts[2], sqrt(grad2))
    counts[3] = max(counts[3], top)
    counts[4] += value
    counts[5] = max(counts[5], value)
    counts[6] = min(counts[6], objective)
    counts[7] += objective < 0
    opt.param_groups[0]['lr'] = RATE[step]
    opt.step()


def train(seed, stop=6144, extra=False):
    arms = EXTRA if extra else ARMS
    streams = [th.Generator().manual_seed(seed+j*1000000) for j in (1, 2, 3)]
    states = {'N': model(seed)}
    weights = [vector(states['N'][0])]
    health = [np.zeros(len(HEALTH))]
    checks = []
    failed = {}
    counts = {}
    for step in range(stop):
        for arm, (source, start, _, end) in arms.items():
            if step == end:
                states.pop(arm, None)
            if step == start and source is not None:
                if source in states:
                    states[arm] = fork(states[source])
                else:
                    failed[arm] = (step, 'source failed')
        x, y = batch(streams[0])
        if extra and step < 2048:
            draws_for_edits(x, streams[2])
        elif step < 4096:
            t, a, changes = edits(x, y, streams[2])
            if extra:
                valid = {k: .18*(t+changes[k])-t for k in 'MCAK'}
                if step % 64 == 0:
                    audit_row = audit(t, a, valid)
                    assert (audit_row[:, 7] > 0).all()
                    checks.append(audit_row)
            elif step % 64 == 0:
                checks.append(audit(t, a, changes))
        for arm in list(states):
            if arm not in counts:
                counts[arm] = [0, 0., 0., 0., 0., 0., np.inf, 0]
            data, label = batch(streams[1]) if arm == 'R' else (x, y)
            change = None
            if step < arms[arm][2]:
                change = (valid if arm.startswith('V') else changes)[arm[-1]]
            try:
                update(states[arm], step, data, label, change, counts[arm])
            except FloatingPointError as error:
                failed[arm] = (step+1, str(error))
                del states[arm]
        if step+1 in TIMES:
            for arm, (_, start, _, end) in arms.items():
                if start <= step < end:
                    if arm not in states:
                        weights.append(np.full(432, np.nan, np.float32))
                        health.append(np.full(len(HEALTH), np.nan))
                        continue
                    net, opt = states[arm]
                    assert all(v['step'].item() == step+1 for v in opt.state.values())
                    w = vector(net)
                    assert np.isfinite(w).all()
                    weights.append(w)
                    row = counts.pop(arm)
                    row[1] /= row[0]
                    row[4] /= row[0]
                    health.append(row+[np.abs(w).max().item()])
    assert len(weights) == sum(t <= stop for _, t in keys(arms))
    return dict(weights=np.stack(weights), health=np.stack(health),
                audits=np.stack(checks), failures=np.array(str(failed)))


def run(seed, stage):
    then = time.process_time()
    extra = stage == 'extra'
    row = train(seed, 4608 if extra else 6144, extra)
    path = CACHE / f'{seed}.npz'
    if extra:
        with np.load(path) as raw:
            for j, (arm, t) in enumerate(MORE):
                if arm == 'N' or (arm in ('JM', 'JC') and t == 2176):
                    ix = KEYS.index((arm.replace('J', 'L'), t))
                    np.testing.assert_array_equal(row['weights'][j], raw['weights'][ix])
        np.savez(CACHE / f'extra{seed}.npz', **row)
    elif stage == 'replay':
        with np.load(path) as raw:
            for key, value in row.items():
                np.testing.assert_array_equal(value, raw[key])
    else:
        np.savez(path, **row)
    print(f'seed={seed} stage={stage} failures={row["failures"]} '
          f'cpu={time.process_time()-then:.3f}s rss={resource.getrusage(0).ru_maxrss/1024:.1f}MiB', flush=True)


if __name__ == '__main__':
    setup()
    for arg in sys.argv[2:]:
        run(int(arg), sys.argv[1])
