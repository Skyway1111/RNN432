"""Fast gates for training loss, finite arity, identity, label production and exact conflicts."""
from itertools import product
from time import process_time

import numpy as np
from scipy.special import logsumexp
from data import choices, normal, weights
from learn import SPECS, scores, pin
from student import Design


def check():
    rng = np.random.default_rng(1779911)
    x = normal(1779912, 4093)
    y = choices(weights('s0'), x)
    task = x.argsort(1)[:, -2]
    np.testing.assert_array_equal(pin(x).argmax(1), task)
    for method in SPECS:
        scale = 0 if method == 'A' else .5
        a = Design(x, method, scale)
        v, d = rng.normal(size=(2, a.width))*.025
        w = a.transform(v)
        z = scores(x, method, scale, w)/np.sqrt((x*x).mean(1, keepdims=True))
        test = a.objective(w, y, 0, True)
        diff = abs(z-test).max()
        np.testing.assert_allclose(z, test, atol=3e-5, rtol=1e-5)
        dp = scores(x, method, 0, a.transform(d))/np.sqrt((x*x).mean(1, keepdims=True))
        delta = []
        for cap in (0, 2):
            def obj(t):
                s = z+t*dp
                ce = logsumexp(s, axis=1)-s[np.arange(len(y)), y]
                return np.mean(-cap*np.expm1(-ce/cap) if cap else ce)
            loss, g = a.objective(w, y, cap)
            grad = a.transform(g, True)@d
            est = (obj(.0001)-obj(-.0001))/.0002
            np.testing.assert_allclose([obj(0), est], [loss, grad], atol=2e-6, rtol=1e-5)
            delta.append(abs(est-grad))
        # Four disjoint groups of switches, including all ten inputs.
        alpha = np.array(list(product((0, 1), repeat=4)))
        u = normal(1779913, 64*2).reshape(64, 2, 10)
        cube = np.where(alpha[None, :, np.arange(10)%4], u[:, 1, None], u[:, 0, None])
        vals = scores(cube.reshape(-1, 10), method, scale, w).reshape(-1, 16, 10)
        diffs = [np.max(abs(np.einsum('b,abc->ac', (-1)**alpha[:, :k].sum(1), vals))) for k in (3,4)]
        if method in ('A','B','P','Wide','U','V','Z'):
            assert diffs[0] < 1e-10
        if method != 'S':
            assert diffs[1] < 1e-10
        if method in ('T','W','PT','TP'):
            assert diffs[0] > 1e-3
        if method == 'S':
            assert diffs[1] > 1e-3
        t = process_time()
        w1, log = a.fit(y, 5, 2e-6, 2)
        print('preflight', method, a.width, 'raw-vs-fast', f'{diff:.3g}', 'max directional error',
              f'{max(delta):.3g}', 'order3/4 differences', *(f'{v:.3g}' for v in diffs),
              'fit5', log[:2], 'cpu', round(process_time()-t,3))
    print('Exact sorter, optimizer derivative, label separation and finite arity passed.')


if __name__=='__main__':
    check()
