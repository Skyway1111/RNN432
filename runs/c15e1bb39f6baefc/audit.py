"""Recount primary endpoints from committed weights using independent geometry and Torch."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

import numpy as np
from scipy.special import erfc, erfcinv
import torch as th

from az.zoo import flat, initialize
from core import FIRST, KEY, LAST, ROOT, WIDTH, keys, setup, times
import report


def labels(x):
    order = np.argsort(-x, axis=1)
    values = np.take_along_axis(erfc(-x/np.sqrt(2.)), order, axis=1)
    m, s, t = order[:, :3].T
    def near(twice_v):
        b = 1 + twice_v/2
        return np.where(abs(values[:, 0]-b) < abs(values[:, 2]-b), m, t)
    y = {'N': s, 'Z': near(0 if x.shape[1] == 3 else values[:, 3])}
    y['C'] = np.where(y['Z'] == m, t, m)
    if x.shape[1] == 10:
        for j, k in enumerate('HI', 3):
            y[k] = near(values[:, 2]-(values[:, j]-values[:, j+1]))
    return y


def design(n, offset, test):
    seed = {'x':929100, 'q':929200, 'g':929300, 'r':929700}[test]+n+offset
    size = 16384
    x = np.random.default_rng(seed).standard_normal((size*2 if test in 'gr' else size, n))
    if test=='x':
        return x, labels(x)
    a, b = {'q':'NZ', 'g':'ZH', 'r':'HI'}[test]
    y = labels(x)
    x = x[y[a]!=y[b]][:size//4]
    y = labels(x)
    rows = np.arange(len(x))
    u = erfc(-x/np.sqrt(2.))
    order = np.argsort(-x, axis=1)
    if test=='q':
        pivot = y['C']
        delta = 0 if n == 3 else u[rows, order[:, 3]]
        replacement = erfc(x[rows, pivot]/np.sqrt(2.))+delta
    else:
        j = 3 if test=='g' else 4
        pivot = order[:, j]
        replacement = u[rows, order[:, j+1]]+(u[rows, order[:, j-1]]-u[rows, pivot])
    # Interleave rows, independently relabel the edited values.
    out = np.repeat(x[:, None], 4, axis=1)
    out[rows, 2:, pivot] = (-np.sqrt(2.)*erfcinv(replacement))[:, None]
    out[rows, 1::2, y[a]] = x[rows, y[b], None]
    out[rows, 1::2, y[b]] = x[rows, y[a], None]
    out = out.reshape(size, n)
    yy = labels(out)
    assert np.array_equal(yy[a].reshape(-1, 4), np.stack([y[a], y[b], y[b], y[a]], 1))
    return out, yy


def forward(w, x):
    n = x.shape[1]
    net = initialize(0, (WIDTH[n], n)).double()
    th.nn.utils.vector_to_parameters(th.tensor(w, dtype=th.float64), net.parameters())
    return net[1](net[0](th.tensor(x).unsqueeze(-1))[0][:, -1]).numpy()


def agreement(x, y):
    return ((x*y>0).sum(1) + .5*((x==0) | (y==0)).sum(1))/x.shape[1]


def audit(n, folder, offset, first=FIRST):
    actual = np.load(folder/f'actual{n}.npz')['w'].astype(float)
    count = len(actual)
    with np.load(folder/f'future{n}.npz') as data:
        forecast, initial = data['w'][:count], data['initial'][:count]
    index = keys(n)
    def w(k, t):
        return actual[:, index.index((k, t))]
    base = w('N', 0)
    if not offset:
        digest = sha256(forecast.tobytes()+initial.tobytes()).hexdigest()
        print('forecast SHA256', n, digest)
        if (folder/'result.txt').exists():
            assert digest in (folder/'result.txt').read_text()
        for j, p in enumerate(base):
            np.testing.assert_array_equal(p, flat(initialize(first+j, (WIDTH[n], n))))
    result = {}
    for k in 'ZC':
        result['512.eN'+k] = agreement(w('N', 512)-base, w(k, 512)-base)
    x, y = design(n, offset, 'x')
    i = np.arange(len(x))
    if n==10:
        choices = {k: np.stack([forward(p, x).argmax(1) for p in w(k, 512)]) for k in 'NZC'}
        for k in 'ZC':
            result['512.sameN'+k] = (choices[k]==choices['N']).mean(1)
    t = LAST[n]
    for test in ('qg' if n==10 else 'q'):
        xx, yy = design(n, offset, test)
        a, b = 'NZ' if test=='q' else 'ZH'
        for k in ('NZCUB' if test=='q' else 'ZH'):
            prefix = f'{t}.{k}.'
            gaps = np.stack([forward(p, xx) for p in w(k, t)])
            gap = gaps[:, i, yy[a]] - gaps[:, i, yy[b]]
            result[prefix+test] = ((gap>0).sum(1)-(gap<0).sum(1))/len(xx)
            result[prefix+test+'.raw'] = gap.mean(1)
            result[prefix+test+'.norm'] = gap.sum(1)/abs(gap).sum(1)
            for direction, sign in [('plus', 1), ('minus', -1)]:
                result[prefix+test+'.'+direction] = ((sign*gap).reshape(count, -1, 4).min(2)>0).mean(1)
        del gaps
    for k in ('NZHUB' if n==10 else 'NZUB'):
        pred = np.stack([forward(p, x) for p in w(k,t)])
        choice = pred.argmax(2)
        normalizer = np.logaddexp.reduce(pred, axis=2)
        for z in ('NZH' if n==10 else 'NZ'):
            result[f'{t}.{k}.a{z}'] = (choice==y[z]).mean(1)
            result[f'{t}.{k}.ce{z}'] = (normalizer-pred[:, i, y[z]]).mean(1)
    if not offset:
        for t in (*KEY,LAST[n]):
            f = forecast[:, :, times(n).index(t)]
            result[f'{t}.dc'] = agreement(w('Z',t)-w('N',t), f[:, 1]-f[:, 0])
            for j, k in enumerate('NZ'):
                def signs(rows):
                    z = np.stack([forward(p, x) for p in rows])
                    return np.sign(z[:, i, y['N']]-z[:, i, y['Z']])
                obs = signs(w(k,t))
                result[f'{t}.{k}.p.F'] = agreement(obs, signs(f[:,j]))
                result[f'{t}.{k}.p.loo'] = agreement(obs, np.sign(obs.sum(0)-obs))
    scores = folder/f'scores{n}_{offset}.npz'
    if scores.exists():
        with np.load(scores) as s:
            tests = [(k,x) for k,x in result.items() if k in s]
            err = max(abs(s[k]-v).max() for k,v in tests)
            assert err < 1e-10, err
            print('direct score checks', n, offset, 'series', len(tests), 'max absolute error', err)
    return result


if __name__ == '__main__':
    setup()
    th.set_grad_enabled(False)
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    for offset in (0, 20):
        data = {n: audit(n, folder, offset) for n in WIDTH}
        count = len(data[3]['512.eNZ'])
        report.draws = np.random.default_rng(929400).integers(count, size=(20000, count))
        log = StringIO()
        with redirect_stdout(log):
            report.primary(data, offset)
        print(log.getvalue(), end='')
        if (folder/'result.txt').exists():
            assert log.getvalue() in (folder/'result.txt').read_text()
    print('Primary audit passed on both panels')
