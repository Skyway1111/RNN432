"""Estimate local changes over an octave on development starts. Recur without new observations."""
from hashlib import sha256
import sys

import numpy as np
from scipy.special import ndtr

from probe import BASIC, CACHE, DEV, STEPS, TARGET, TEST, PERFECT

STATE = ['G', 'swapcos', 'allcount', 'Pthreshold', 'Hbias', 'neg']
SIMPLE = ['persist', 'mean', 'drift', 'accuracy', 'current', 'basic']
PRED = 'clock'


def sustained(g):
    return np.logical_and.accumulate((g[:, ::-1] >= TARGET), axis=1)[:, ::-1]


def ridge(x, y, query, penalty):
    mu, sig = x.mean(0), x.std(0)+1e-12
    a = (x-mu)/sig
    beta = np.linalg.solve(a.T @ a + penalty*np.eye(x.shape[1]), a.T @ (y-y.mean(0)))
    return y.mean(0) + (query-mu)/sig @ beta


def roll(train, query, hit, penalty=4):
    # Allow less dispersion near perfect sorting. Its contribution is a reference value.
    def transform(x):
        x = x.copy()
        x[..., 0] = np.sqrt(np.maximum(PERFECT-x[..., 0], 0))
        return x
    x = transform(train)
    p = transform(query)
    g, prob = [], []
    for t in range(6):
        z = ridge(x[:, t], np.column_stack([x[:, t+1], hit[:, t]]), p, penalty)
        p = z[:, :-1]
        g.append(PERFECT - np.maximum(p[:, 0], 0)**2)
        # Blend a transition estimate of the sustained event with a noisy threshold.
        sd = .012 if t < 3 else .015
        prob.append(.5*z[:, -1] + .5*ndtr((g[-1]-TARGET)/sd))
    return np.array(g).T, np.array(prob).T


def forecast(train, start, names):
    g = train[:, :, 0]
    hit = sustained(g)[:, 1:]
    current = start[:, :1]
    now = np.broadcast_to(current, (len(start), 6))
    out = {}

    def put(name, v, p):
        p = np.maximum.accumulate(np.clip(p, 0, 1), axis=1)
        out[name] = np.stack([v, p], axis=2)

    put('persist', now, now >= TARGET)
    put('mean', np.broadcast_to(g[:, 1:].mean(0), now.shape),
        np.broadcast_to(hit.mean(0), now.shape))
    delta = g[:, 1:]-g[:, :1]
    put('drift', now+delta.mean(0), sustained((current[:, None]+delta).reshape(-1,6))
        .reshape(len(start),len(train),6).mean(1))

    def pick(keys):
        idx = [names.index(k) for k in keys]
        return train[:, :, idx], start[:, idx]

    for name, keys, penalty in [
        ('accuracy', ['acc'], 10), ('current', ['G'], 1), ('basic', BASIC, .3),
        ('direct', STATE, 10), ('angular', ['swapcos'], 1),
        ('nuisance', BASIC+['Hbias', 'Pthreshold', 'neg', 'logscale', 'strict'], 4),
    ]:
        x, q = pick(keys)
        y = ridge(x[:, 0], np.column_stack([g[:, 1:], hit]), q, penalty)
        put(name, y[:, :6], y[:, 6:])

    for name, keys in [
        (PRED, STATE), ('currentRoll', ['G']), ('basicRoll', BASIC),
        ('noRouting', ['G', 'Pthreshold', 'Hbias', 'neg']),
        ('noPolarity', STATE[:3]), ('withAngle', STATE[:2]),
        ('withCount', ['G','allcount']), ('oldCode', ['G','oldcos','allcount']),
    ]:
        put(name, *roll(*pick(keys), hit))
    return out


def cross_validate(data, names):
    out = {}
    for j in range(8):
        val = np.arange(len(data)) % 8 == j
        for name, pred in forecast(data[~val], data[val, 0], names).items():
            out.setdefault(name, np.empty((len(data), 6, 2)))[val] = pred
    return out


def load(mode):
    z = np.load(CACHE/f'{mode}.npz')
    np.testing.assert_array_equal(z['ids'], DEV if mode=='develop' else TEST)
    names = z['names'].tolist()
    data = z['obs']
    return data, names


if __name__ == '__main__':
    dev, labels = load('develop')
    if sys.argv[1] == 'develop':
        obs = dev[:, 1:, 0]
        hit = sustained(obs)
        for name, pair in cross_validate(dev, labels).items():
            pred, cdf = pair.transpose(2, 0, 1)
            print(name, 'CV8 G MSE x1e4, sustained Brier, mean future correlation',
                  *np.round([np.mean((pred-obs)**2)*1e4,np.mean((cdf-hit)**2),
                             np.corrcoef(pred.mean(1),obs.mean(1))[0,1]], 6))
    else:
        start, other = load('start')
        assert labels == other and start.shape[1] == 1
        preds = forecast(dev, start[:, 0], labels)
        joined = np.stack(list(preds.values()))
        assert np.isfinite(joined).all()
        print('clock forecasts', joined.shape, sha256(joined.tobytes()).hexdigest())
        np.savez(CACHE/'clock.npz', ids=TEST, steps=STEPS, names=list(preds), forecast=joined,
                 start=start[:, 0], labels=labels)
