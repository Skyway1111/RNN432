"""Post hoc diagnosis of the temporary early dip in reflection disagreements."""
import sys

import numpy as np
import torch as th

from measure import CACHE, GRID, HERE, SEEDS, TRACK, cost, forward, setup

FIELDS = 'accuracy suffix prefix constant largest change_first change_last label_first label_last'.split()


def sample(seed, device, n):
    x = th.randn(n, 10, generator=th.Generator().manual_seed(seed), dtype=th.float64)
    return x.to(device)


def maxima(x):
    return th.stack([x[:, 10-k:].argmax(1) + 10-k for k in range(1, 11)], -1), x.cummax(1).indices


def fit(w, x):
    suffix, prefix = maxima(x)
    models = []
    for block in w.split(16):
        a = forward(block, x)
        def best(label):
            return (a[..., None] == label).sum(1).argmax(1)
        models.append(th.stack([best(suffix)+1, best(prefix)+1, best(th.arange(10, device=x.device))], -1))
    return th.cat(models).cpu().numpy()


def replace(x, donor, k):
    new = donor[:, :10-k]
    return th.cat([new, x[:, 10-k:]], 1), th.cat([x[:, :k], new], 1)


def outcome(w, x, donor, params):
    suffix, prefix = maxima(x)
    q = x.argsort(1)[:, -2]
    stats = np.empty((len(w), len(FIELDS)))
    for k in np.unique(params[:, 0]):
        first, last = replace(x, donor, k)
        label = [(v.argsort(1)[:, -2] != q).double().mean() for v in [first, last]]
        group = np.flatnonzero(params[:, 0] == k)
        for j in range(0, len(group), 16):
            rows = group[j:j+16]
            subset = w[rows]
            p = th.as_tensor(params[rows], device=x.device)
            a = forward(subset, x)
            values = [a == q, a == suffix[:, k-1], a == prefix.T[p[:, 1]-1], a == p[:, 2, None],
                      a == suffix[:, -1], a != forward(subset, first), a != forward(subset, last)]
            stats[rows] = th.stack([v.double().mean(1) for v in values] +
                                   [v.expand(len(rows)) for v in label], 1).cpu().numpy()
    return stats


def check():
    x, donor = [sample(seed, 'cpu', 128) for seed in (302156, 302159)]
    suffix, prefix = maxima(x)
    for k in range(1, 11):
        a, b = replace(x, donor, k)
        assert (a != x).sum().item() == (b != x).sum().item() == (10-k)*len(x)
        assert th.equal(suffix[:, k-1], maxima(a)[0][:, k-1])
        assert th.equal(prefix[:, k-1], maxima(b)[1][:, k-1])
    w = th.randn(5, 432, dtype=th.float64, generator=th.Generator().manual_seed(1))
    scores = outcome(w, x, donor, fit(w, x))
    assert np.all((scores >= 0) & (scores <= 1))
    print('k=1..10 equal replacements preserve suffix/prefix maximum on the untouched side')


if __name__ == '__main__':
    check()
    if sys.argv[1:] == ['check']:
        raise SystemExit
    setup()
    times = np.array([1024, 2048, 4096, 8192, 16384])
    fit_x, test_x, donor = [sample(seed, 'cuda', 65536) for seed in [302156, 302157, 302159]]
    fits, results = [], []
    for arm in (0, 1):
        raw_weights = []
        for seed in SEEDS:
            with np.load(CACHE/f'{seed}.npz') as raw:
                raw_weights.append(raw[TRACK[arm]][(times >> arm)//GRID])
        w = th.as_tensor(np.array(raw_weights), device='cuda', dtype=th.float64)
        pars = fit(w[:, 0], fit_x)
        scores = [outcome(block, test_x, donor, pars) for block in w.unbind(1)]
        fits.append(pars)
        results.append(scores)
        print(f'arm={arm} first-checkpoint choices fixed, times={times >> arm}')
    np.savez_compressed(HERE/'shortcut.npz', fits=fits, scores=results, fields=FIELDS, times=times)
    cost()
