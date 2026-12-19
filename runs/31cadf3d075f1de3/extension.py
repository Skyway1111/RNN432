"""Post hoc K extension, not part of the primary comparisons. See extension.txt."""
from math import sqrt
import sys
import time

import numpy as np
import torch as th

import pulse as p

HERE = p.ROOT/'extension.npz'


def extend(i, w, stop=4096):
    state = p.model(p.FIRST+i)
    g = th.Generator().manual_seed(p.FIRST+i+1000000)
    counts = [0, 0., 0., 0., 0., 0., np.inf, 0]
    for t in range(stop):
        x, y = p.batch(g)
        change = None
        if t < 2048:
            target = th.full_like(x, -.1).scatter_(1, y[:, None], .9)
            change = (sqrt(p.RATIO)-1)*target
        p.update(state, t, x, y, change, counts)
        if t+1 in p.TIMES and t+1 <= 2560:
            np.testing.assert_array_equal(p.vector(state[0]), w[i, p.KEYS.index(('K', t+1))])
    return p.vector(state[0]), counts


def train():
    with np.load(p.ROOT/'data.npz') as raw:
        w = raw['weights']
    start = time.process_time()
    new = []
    for i in range(8):
        new.append(extend(i, w))
        elapsed = time.process_time()-start
        print(f'K replay through 2560 exact, extended to 4096 seed={p.FIRST+i} cumulative_cpu={elapsed:.3f}', flush=True)
    endpoints, health = map(np.stack, zip(*new))
    np.savez(p.CACHE/'extension_raw.npz', weights=endpoints, health=health)


def score():
    from score import FIELDS, evaluate, inputs, forward, unpack
    with np.load(p.ROOT/'data.npz') as raw, np.load(p.CACHE/'extension_raw.npz') as new:
        w, seeds, endpoints, health = raw['weights'], raw['seeds'], new['weights'], new['health']
    n = len(endpoints)
    keys = [(a, 4096) for a in 'NCSK']
    base = w[:, [p.KEYS.index(key) for key in keys[:-1]]]
    k = np.full((len(seeds), 1, 432), np.nan, dtype=base.dtype)
    k[:n, 0] = endpoints
    values = evaluate(np.concatenate([base, k], axis=1), keys, 40)
    x, ranks, _, _ = inputs(40)
    x = x[:len(ranks)]
    with np.load(p.ROOT/'extradata.npz') as raw:
        weights = raw['weights']
    bounded = []
    for t in [4096, 4608]:
        preds = []
        for a in ('VM', 'VC', 'VA', 'VK'):
            arms = weights[:, p.MORE.index((a, t))]
            out = []
            for row in arms:
                w = unpack(row.astype(float))
                out.append((forward(w, x) @ w.Wo.T).argmax(1))
            preds.append(out)
        bounded.append(preds)
    rank = ranks[np.arange(len(x)), np.array(bounded)]
    # At fixed x each distinct class has a distinct rank.
    np.savez_compressed(HERE, weights=endpoints, health=health, seeds=seeds, fields=FIELDS, values=values,
                        arms=list('NCSK'), choice_rank=rank.astype(np.int8), bounded_arms=['VM','VC','VA','VK'],
                        dates=[4096,4608])


def report():
    from report import interval, fmt, test
    with np.load(HERE) as raw:
        v, fields, n = raw['values'], list(raw['fields']), len(raw['weights'])
        ranks = raw['choice_rank']
    print('Exploratory K extension, first', n, 'paired starts, PCG64 785140/1, forecasts in extension.txt')
    print('K uses ordinary label smoothing 1−sqrt(r) followed by natural labels. All earlier K states exact.')
    print('4096 paired mean differences and 95% intervals. N,C,S use all 40, K comparisons use first', n)
    for a, b in [('C','N'), ('S','N'), ('C','S'), ('K','N'), ('K','C'), ('K','S')]:
        upto = n if a == 'K' else len(v)
        left, right = (v[:upto, 'NCSK'.index(q)] for q in (a,b))
        for field in ('acc', 'order', 'top', 'pair4', 'all4', 'gain', 'force'):
            j = fields.index(field)
            delta = left[:, j]-right[:, j]
            print(a+'-'+b, field, 'arms', fmt([left[:, j].mean(), right[:, j].mean()]),
                  'delta', fmt(interval(delta)), 'positive', (delta > 0).sum())
            if a == 'K' and b == 'N' and field in ('acc','order','pair4','all4'):
                test('4096 K-N '+field, delta, '>', dict(acc=.08, order=.10, pair4=.04, all4=.01)[field])
            if a == 'K' and b == 'C' and field == 'acc':
                test('4096 K-C acc', delta, '>', .02)
    print('New independent bounded-control choices, first 24. Disagreement and rank-frequency differences.')
    for i, (label, a, b) in enumerate([('VM-VC', 0, 1), ('VA-VK', 2, 3), ('VM-VA', 0, 2), ('VC-VK', 1, 3)]):
        x, y = ranks[:, a], ranks[:, b]
        diff = (x != y).mean(-1)
        acc = (x == 1).mean(-1)-(y == 1).mean(-1)
        top = (x == 0).mean(-1)-(y == 0).mean(-1)
        for j, t in enumerate((4096, 4608)):
            print(label, t, 'different choice, accuracy, max', fmt([*interval(diff[j]), *interval(acc[j]), *interval(top[j])]))
        if i == 0:
            test('4096 VM VC different choice', diff[0], '>', .25)
            test('4096 VM-VC acc', acc[0], 'abs<', .04)
            test('4096 VM-VC max', top[0], '>', .1)
            test('disagreement falls', diff[0]-diff[1])
            test('max gap falls', top[0]-top[1])


if __name__ == '__main__':
    p.setup()
    if sys.argv[1] == 'check':
        with np.load(p.ROOT/'data.npz') as raw:
            extend(0, raw['weights'], 128)
        print('K step 128 exact')
    elif sys.argv[1] == 'train':
        train()
    elif sys.argv[1] == 'score':
        score()
    else:
        report()
