"""Recount all registered primary endpoints with az.model.logits and fresh Torch indexing."""
import sys

import numpy as np
import torch as th

from az.model import W, logits
from experiments.common import order_stat_means
from experiments.reversal import cases
import pulse as p


def forward(x, vectors):
    models = [W(w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)) for w in vectors]
    return logits(models, x.expand(len(vectors), -1, -1))


def audit():
    with np.load(p.ROOT/'data.npz') as raw, np.load(p.ROOT/'extradata.npz') as extra:
        main, supplement = raw['weights'].astype(float), extra['weights'].astype(float)
        weights = {key: main[:, j] for j, key in enumerate(p.KEYS)}
        n = len(raw['seeds'])
        for j, key in enumerate(p.MORE):
            if key[0] != 'N':
                weights[key] = supplement[:, j]
        for key, u in weights.items():
            assert np.array_equal(np.isnan(u).any(1), np.isnan(u).all(1))
    with np.load(p.ROOT/'scores.npz') as raw:
        fields = list(raw['fields'])
        keys = list(zip(raw['names'], raw['steps']))
        scores = {(off, keys[k]): v for off in (0, 10)
                  for k, v in zip(raw[f'index{off}'], raw[f'values{off}'].transpose(1, 0, 2))}
    for arm in ('M', 'S'):
        base = weights['N', 0]
        product = (weights['N', 512]-base)*(weights[arm, 512]-base)
        hit = 2*(product > 0).sum(1)+(product == 0).sum(1)
        print(f'512 {arm} sign independent count (doubled) {hit.sum()}/{2*product.size}')
    for off in (0, 10):
        x = th.tensor(np.random.default_rng(785100+off).normal(size=(8192, 10)))
        q = cases(7, 3, 785101+off, 4096)
        quartet = th.tensor(np.stack([np.c_[a, b] for a in q.prefix for b in q.suffix]).reshape(-1, 10))
        rank = x.argsort(1, descending=True)
        profile = th.tensor(order_stat_means())[rank.argsort(1)]
        labels = rank[:, 1]
        pair_label = quartet.argsort(1, descending=True)[:, 1]
        np.testing.assert_array_equal(pair_label.numpy(), q.target.ravel())
        rival = th.tensor(q.target[::-1].copy().ravel())
        ix = th.arange(len(rival))
        weight = th.tensor(q.mass.min(0))
        verified = 0
        for i in range(n):
            early = ['N', 'M', 'S', 'A', 'D', 'C', 'F', 'K', 'R']
            a = forward(x, [weights[k, 512][i] for k in early]).argmax(-1)
            for arm, choices in zip(early, a):
                row = scores[off, (arm, 512)][i]
                for name, truth in [('agree', a[0]), ('acc', labels)]:
                    assert (choices == truth).sum().item() == len(x)*row[fields.index(name)]
                    verified += 1
            late = []
            for arm in ['N', 'LM', 'LC', 'VM', 'VC', 'VA', 'VK']:
                w = weights[arm, 4096]
                if i >= len(w) or not np.isfinite(w[i]).all():
                    assert np.isnan(scores[off, (arm, 4096)][i]).all()
                else:
                    late.append(arm)
            vectors = [weights[k, 4096][i] for k in late]
            order = forward(profile, vectors).argmax(-1)
            margins = forward(quartet, vectors)
            for name, pred, z in zip(late, order, margins):
                row = scores[off, (name, 4096)][i]
                assert (pred == labels).sum().item() == len(x)*row[fields.index('order')]
                gap = z[ix, pair_label] - z[ix, rival]
                hits = (gap > 0).reshape(4, -1).all(0)
                pair = weight[hits].sum()/weight.sum()
                assert abs(pair.item()-row[fields.index('pair4')]) < 1e-12
                verified += 2
        print(f'offset={off} independent Torch recount verified {verified} choice, rank and pair statistics, '
              'including missingness at stopped endpoints')


def extension():
    with np.load(p.ROOT/'extension.npz') as raw, np.load(p.ROOT/'data.npz') as ref:
        w = raw['weights']
        n = len(w)
        target = raw['values'][:n, :, list(raw['fields']).index('acc')]
        base = ref['weights'][:n, p.KEYS.index(('N', 4096))]
    x = th.tensor(np.random.default_rng(785140).standard_normal((8192, 10)))
    y = x.argsort(1)[:, -2]
    for j, group in [(0, base), (3, w)]:
        hit = (forward(x, group).argmax(-1) == y).double().mean(1)
        np.testing.assert_array_equal(hit.numpy(), target[:, j])
    print(f'K extension independent Torch recount verified all {2*n} accuracy counts')


if __name__ == '__main__':
    p.setup()
    if 'extension' not in sys.argv:
        audit()
    extension()
