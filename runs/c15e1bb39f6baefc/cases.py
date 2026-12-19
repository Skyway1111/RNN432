"""Four equally likely inputs from two commuting reflections."""
import numpy as np
from scipy.special import ndtr, ndtri

from core import teachers


def with_i(x):
    y = teachers(x)
    p = x.argsort(1)[:, ::-1]
    u = ndtr(np.take_along_axis(x, p, axis=1))
    y['I'] = np.where(u[:, 0]+u[:, 4] < 1+u[:, 5], p[:, 0], p[:, 2])
    return y


def cases(x, key='q'):
    label = with_i if key == 'r' else teachers
    y = label(x)
    pair = {'q': 'NZ', 'g': 'ZH', 'r': 'HI'}[key]
    a, b = (y[k] for k in pair)
    assert (a != b).all()
    i = np.arange(len(x))
    order = x.argsort(1)[:, ::-1]
    v = 0 if x.shape[1] == 3 else ndtr(x[i, order[:, 3]])
    f = x.copy()
    if key != 'q':
        idx = 3 if key == 'g' else 4
        upper, mid, lower = (ndtr(x[i, order[:, j]]) for j in (idx-1, idx, idx+1))
        f[i, order[:, idx]] = ndtri(upper+lower-mid)
    else:
        c = y['C']
        f[i, c] = ndtri(1+v-ndtr(x[i, c]))
    out = np.stack([x, f, x, f])
    out[2:, i, a], out[2:, i, b] = out[2:, i, b], out[2:, i, a]
    out = out.reshape(-1, x.shape[1])
    a4 = np.concatenate([a, b, b, a])
    b4 = np.concatenate([b, a, a, b])
    ref = label(out)
    assert np.array_equal(ref[pair[0]], a4) and np.array_equal(ref[pair[1]], b4)
    if key != 'q':
        assert np.array_equal(ref['N'], np.tile(y['N'], 4))
    else:
        assert np.array_equal(ref['C'], np.tile(y['C'], 4))
    return out, a4, b4


def panels(n, size, offset=0, suffix=False):
    def draw(base, count):
        return np.random.default_rng(base+n+offset).normal(size=(count, n))
    x = draw(929100, size)
    q = cases(draw(929200, size//4))
    tests = {'q': q}
    if n == 10:
        v = draw(929300, 2*size)
        y = teachers(v)
        v = v[y['Z'] != y['H']][:size//4]
        assert len(v) == size//4
        tests['g'] = cases(v, 'g')
    if suffix:
        v = draw(929700, 2*size)
        y = with_i(v)
        v = v[y['H'] != y['I']][:size//4]
        assert len(v) == size//4
        tests['r'] = cases(v, 'r')
        return x, with_i(x), tests
    return x, teachers(x), tests
