"""Recount the held-out choices from saved FP32 weights, using double precision."""
import argparse
from ast import literal_eval
from functools import cache
import time

import numpy as np
from scipy.special import logsumexp, ndtr

from az.model import W
from az.zoo import checkpoint
from experiments.common import order_stat_means
from experiments.reversal import cases, measure, wins
from experiments.reversal_loss import entropy, score as check_loss
import pulse as p

CHOICES = ['acc', 'agree', 'wrongAgree', 'order', 'orderAgree', 'top', 'rank', 'Avalue', 'Bvalue',
           'CE', 'zScale', 'zMax', 'tie', 'margWork', 'intWork', 'margSlope']
REVERSAL = ['high', 'low', 'pair4', 'all4', 'positive', 'gain', 'force', 'I', 'Irel']
DATES = (0, 512, 1024, 1536, 2048, 2176, 2560, 3072, 4096, 4608, 6144)
FIELDS = CHOICES + REVERSAL


def unpack(w):
    return W(w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16))


def pack(count, extra=False):
    prefix = 'extra' if extra else ''
    arms, keys = (p.EXTRA, p.MORE) if extra else (p.ARMS, p.KEYS)
    seeds = np.arange(p.FIRST, p.FIRST+count)
    rows = []
    failure = np.zeros((count, len(arms), 5))
    for i, seed in enumerate(seeds):
        with np.load(p.CACHE / f'{prefix}{seed}.npz') as raw:
            failed = literal_eval(raw['failures'].item())
            for arm, (t, detail) in failed.items():
                failure[i, list(arms).index(arm)] = [t, *literal_eval(detail)]
            for (arm, t), w, h in zip(keys, raw['weights'], raw['health'], strict=True):
                missing = arm in failed and t >= failed[arm][0]
                if missing:
                    assert np.isnan(w).all() and np.isnan(h).all()
                else:
                    assert np.isfinite(w).all() and np.isfinite(h).all()
                    if t:
                        assert h[0] == t-p.TIMES[p.TIMES.index(t)-1]
            assert np.isfinite(raw['audits']).all()
            rows.append({k: raw[k] for k in ['weights', 'health', 'audits']})
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    names, steps = zip(*keys)
    np.savez_compressed(p.ROOT / f'{prefix}data.npz', **data, seeds=seeds, names=names, steps=steps,
                        health_fields=p.HEALTH, teacher_fields=p.TEACH, teacher_arms=list('MCAK' if extra else 'MSCAFKD'),
                        failure=failure, arms=list(arms), failure_fields=['step', 'maxlogit', 'CE', 'signedLoss', 'grad2'])
    print('packed', {k: a.shape for k, a in data.items()}, flush=True)


@cache
def inputs(offset):
    x = np.random.default_rng(785100+offset).normal(size=(8192, 10))
    rank = (-x).argsort(1).argsort(1)
    order = order_stat_means()[rank]
    assert np.array_equal(order.argsort(1), x.argsort(1))
    u = ndtr(x)
    v = 9*(1-u)*u**8
    a = 10/9*(v-v.mean(1, keepdims=True))
    return np.concatenate((x, order)), rank, a, cases(7, 3, 785101+offset, 4096)


def forward(w, x, h=None):
    if h is None:
        h = np.maximum(x[:, :1]*w.Wi, 0)
        x = x[:, 1:]
    for col in x.T:
        h = h @ w.Wh.T
        h += col[:, None] * w.Wi
        np.maximum(h, 0, out=h)
    return h


def decisions(w, data, reference):
    x, rank, a, _ = data
    i = np.arange(len(rank))
    both = forward(w, x) @ w.Wo.T
    z = both[:len(rank)]
    choice = both.argmax(1)
    if reference is None:
        reference = choice
    c, d = np.split(choice, 2)
    ref, ref_order = np.split(reference, 2)
    wrong = rank[i, ref] != 1
    r = rank[i, c]
    acc = (r == 1).mean()
    marginal = a[i, c].mean()
    correct = z[i, (rank == 1).argmax(1)]
    ce = (logsumexp(z, axis=1) - correct).mean()
    work = (z*a).sum(1).mean()
    residual = (correct-z.mean(1)).mean()-work
    slope = (z.max(1)-z.mean(1)).mean()-work
    tied = (z == z[i, c, None]).sum(1) > 1
    return choice, [acc, (c == ref).mean(), (c[wrong] == ref[wrong]).mean(),
                    (rank[i, d] == 1).mean(), (d == ref_order).mean(), (r == 0).mean(),
                    r.mean()+1, marginal, acc-.1-marginal, ce, np.sqrt(z.var(1).mean()),
                    np.abs(z).max(), tied.mean(), work, residual, slope]


def reversal(w, q):
    n = q.target.shape[-1]
    h = forward(w, q.prefix.reshape(2*n, 7)).reshape(2, n, 16)
    z = np.stack([forward(w, x, h[o]) @ w.Wo.T for o in range(2) for x in q.suffix])
    z = z.reshape(2, 2, n, 10)
    margin, ok = wins(z, q.target)
    hi, lo = q.mass
    weight = np.minimum(hi, lo)
    weight /= weight.sum()
    high, low = (ok.mean(0)*q.mass).sum(1)/q.mass.sum(1)
    pair = (margin > 0).all((0, 1))
    joint = ok.all((0, 1))
    interaction = margin.sum((0, 1))
    scale = np.abs(margin).sum((0, 1))
    positive = interaction > 1e-10*(1+scale)
    binary = (np.logaddexp(0, -margin).mean(0)*q.mass).sum(0)
    gain = entropy(hi, lo) - binary
    force = hi*lo/(2*(hi+lo))*interaction
    assert (gain <= force+1e-10).all() and (~joint | pair).all()
    return [high, low, weight @ pair, weight @ joint, weight @ positive,
            gain.mean(), force.mean(), weight @ interaction, (weight @ interaction)/(weight @ scale)]


def evaluate(weights, keys, offset):
    data = inputs(offset)
    scores = []
    for data_row in weights:
        reference = {}
        row = []
        for (name, t), vector in zip(keys, data_row, strict=True):
            if np.isnan(vector).all():
                row.append([np.nan]*len(FIELDS))
                continue
            w = unpack(vector.astype(float))
            if t not in reference:
                assert name == 'N'
            choice, metrics = decisions(w, data, reference.get(t))
            reference.setdefault(t, choice)
            row.append(metrics + reversal(w, data[-1]))
        scores.append(row)
    result = np.array(scores)
    np.testing.assert_array_equal(np.isfinite(result).all(-1), np.isfinite(weights).all(-1))
    return result


def study():
    with np.load(p.ROOT/'data.npz') as raw:
        w = raw['weights']
        assert list(zip(raw['names'], raw['steps'])) == p.KEYS
        seeds = raw['seeds']
    with np.load(p.ROOT/'extradata.npz') as raw:
        sub = len(raw['seeds'])
        np.testing.assert_array_equal(raw['seeds'], seeds[:sub])
        assert list(zip(raw['names'], raw['steps'])) == p.MORE
        added = [j for j, (a, t) in enumerate(p.MORE) if a != 'N']
        other = np.full((len(w), len(added), 432), np.nan, w.dtype)
        other[:sub] = raw['weights'][:, added]
        w = np.concatenate([w, other], axis=1)
    keys = p.KEYS + [p.MORE[j] for j in added]
    names, steps = zip(*keys)
    tables = dict(fields=FIELDS, seeds=seeds, names=names, steps=steps, extra_count=sub)
    for offset, dates in ((0, DATES), (10, (512, 4096))):
        ix = np.array([j for j, (_, t) in enumerate(keys) if t in dates])
        start = time.process_time()
        tables[f'index{offset}'] = ix
        tables[f'values{offset}'] = evaluate(w[:, ix], [keys[j] for j in ix], offset)
        print(f'offset={offset} weights={len(seeds)*len(ix)} cpu={time.process_time()-start:.3f}s', flush=True)
    np.savez_compressed(p.ROOT/'scores.npz', **tables)


def smoke():
    _, rank, _, q = inputs(50)
    x = inputs(50)[0][:len(rank)]
    y = (rank == 1).argmax(1)
    for a in (0, 2**20, 2**22, 2**30):
        w = checkpoint(0, a)
        got = np.array(reversal(w, q))
        target = np.array(measure(w, q))[[0, 1, 4, 5, 8]]
        np.testing.assert_allclose(got[:5], target, atol=1e-11)
        np.testing.assert_allclose(got[5:7], np.array(check_loss(w, q, (x[:4096], y[:4096])))[[2, 6]], atol=1e-11)
        _, row = decisions(w, inputs(50), None)
        assert abs(row[0] - ((forward(w, x) @ w.Wo.T).argmax(1) == y).mean()) < 1e-13
    ix = [key for key in p.KEYS if key[1] in DATES]
    t0 = time.process_time()
    evaluate(np.broadcast_to(np.concatenate([v.ravel() for v in w]), (1, len(ix), 432)), ix, 50)
    print(f'Independent quartet scoring matches reversal.py and reversal_loss.py on 4 archive states. '
          f'Development {len(ix)} weights cpu={time.process_time()-t0:.3f}s')


if __name__ == '__main__':
    p.setup()
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['pack', 'smoke', 'study', 'extra'])
    parser.add_argument('count', type=int, nargs='?')
    a = parser.parse_args()
    if a.action in ('pack', 'extra'):
        pack(a.count, a.action == 'extra')
    elif a.action == 'smoke':
        smoke()
    else:
        study()
