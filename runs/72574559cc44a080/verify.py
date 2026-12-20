"""Independent statements of the choices. No thresholds or gate spans enter the score swaps."""
from io import BytesIO
from subprocess import check_output
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri
import torch as t

from panel import A, B, HERE

t.set_num_threads(1)
t.set_default_dtype(t.float64)


def data():
    def read(path):
        return np.load(BytesIO(check_output(['git', 'cat-file', 'blob', path])))
    with read(A) as a, read(B+'prefix.npz') as b, read(B+'late_end.npz') as e:
        triples = np.stack([a['earlier'][16:, 20], a['earlier'][16:, 26], a['W'][16:]], axis=1)
        second = np.stack([b['state'][:, 2, 0], b['state'][:, 3, 0], e['w'][:128, 0, 11]], axis=1)
        assert np.array_equal(a['steps'][[20, 26, -1]], [16384, 65536, 1048576])
        assert np.array_equal(b['ages'][[2, 3]], [16384, 65536])
        assert e['steps'][11] == 1048576 and e['arms'][0] == 'N'
        assert np.array_equal(second[:, 1], e['w'][:128, 0, 0])
    return t.tensor(np.vstack((triples, second)), dtype=t.float64)


def rows(seed, n):
    r = np.random.Generator(np.random.PCG64(seed))
    x = r.normal(size=(n, 9))
    u = x.copy()
    i = np.arange(n)
    a = u.argmax(1)
    u[i, a] = -np.inf
    b = u.argmax(1)
    u[i, b], u[i, a] = x[i, a], x[i, b]
    ph, pl = ndtr(-x[i, a]), ndtr(x[i, b])
    ends = (-ndtri(r.uniform(size=n)*ph), ndtri(r.uniform(size=n)*pl))
    w = t.from_numpy(np.minimum(ph, pl))
    seq = t.from_numpy(np.stack([np.c_[f, tail] for tail in ends for f in [x, u]], 1))
    targets = seq.topk(2, dim=2).indices[:, :, 1]
    assert np.array_equal(targets.numpy(), np.stack([a, b, b, a], 1))
    return seq, targets, w/w.sum()


def integer(x, w):
    # Integer forward for the exact binary-rational inputs and weights, including ndtri output.
    def numer(v):
        ratios = [float(y).as_integer_ratio() for y in v.ravel()]
        scale = max(d for n, d in ratios)
        return np.array([n*(scale//d) for n, d in ratios], dtype=object).reshape(v.shape), scale
    a, base = numer(w)
    v, _ = numer(x)
    r, o = a[16:272].reshape(16, 16), a[272:].reshape(10, 16)
    h = np.zeros((4, 16), dtype=object)
    for j in range(10):
        pre = h@r.T + v[:, j:j+1]*a[:16]*base**j
        h = np.maximum(pre, 0)
    z = h@o.T
    j, k = x[0, :9].argsort()[-2:]
    d = z[:, k]-z[:, j]
    val = d[0]-d[1]-d[2]+d[3]
    return (val > 0)-(val < 0)


def verify_start(ws, seed, expected, n, exact=False):
    x, truth, weight = rows(seed, n)
    i, j = t.arange(n)[:, None], t.arange(4)
    other = truth[:, [1, 0, 3, 2]]
    assert (other != truth).all()
    arms, extra = [], {}
    checked, ints = 0, np.zeros(3, int)

    def rate(hit):
        return float(weight@hit.double())

    def verify(name, value):
        nonlocal checked
        if abs(value-expected[name]) > 1e-10:
            raise ValueError((seed, name, value, expected[name]))
        checked += 1

    def wins(z, delta=0):
        s = z.clone()
        s[i, j, truth] += delta/2
        s[i, j, other] -= delta/2
        top = s[i, j, truth]
        s[i, j, truth] = -t.inf
        return (top > s.amax(-1)).all(1)

    def signed(z):
        return (z[i, j, truth]-z[i, j, other]).mean(1)

    for label, flat in zip('WMF', ws):
        a, r, o = flat[:16], flat[16:272].view(16, 16), flat[272:].view(10, 16)
        h = t.zeros(n*4, 16)
        for token in x.view(-1, 10).T[:-1]:
            h = t.relu(t.addmm(token[:, None]*a, h, r.T))
        state = h.view(n, 4, 16)
        drive = (h@r.T).view(n, 4, 16)
        tail = x[:, :, -1:]*a
        pre = drive+tail
        z = t.relu(pre)@o.T
        c = o[truth[:, 0]]-o[truth[:, 1]]
        dif = (state[:, 0]-state[:, 1])@r.T
        span = (pre.amax(1) > 0) & (pre.amin(1) < 0) & (dif != 0) & (a != 0)
        no = ~span.any(1)
        d = signed(z)
        d[no] = 0
        if exact:
            for k, target in enumerate([-1, 0, 1]):
                ix = t.where(t.sign(d) == target)[0]
                if len(ix):
                    assert integer(x[ix[0]].numpy(), flat.numpy()) == target
                    ints[k] += 1
        verify(label+'.pos', rate(d > 0))
        verify(label+'.noSpan', rate(no))
        verify(label+'.Y', rate(wins(z)))
        q = z.var(-1, correction=0).mean(1).sqrt()
        cap = (c*dif).abs().sum(1)/4
        end = ((x[:, 0, 9]-x[:, 2, 9])*(c*a).abs().sum(1))/4
        u = (weight@(q*q)).sqrt()
        scales = {k: t.where(s > 0, s, 1.) for k, s in dict(C=cap, Q=q, U=u, X=end).items()}
        arms.append((z, d, scales))
        for key, scale in [('boost', 1.25), ('damp', .75)]:
            center = drive.mean(1, keepdim=True)
            z2 = t.relu(center + scale*(drive-center) + tail)@o.T
            verify(label+'.'+key+'.actual', rate(wins(z2)))
            verify(label+'.'+key+'.predicted', rate(wins(z, (signed(z2)-d)[:, None])))

        # Closest common shift yielding maximal positive mixed contrast in every contributing row.
        mid = pre.mean(1)
        e = (tail[:, 0]-tail[:, 2])
        aligned = c*dif*e > 0
        radius = (dif.abs()-e.abs()).abs()/2
        edge = (dif.abs()+e.abs())/2
        shift = t.where(aligned, -(mid.abs()-radius).relu(), (edge-mid.abs()).relu())
        shift *= t.where(mid >= 0, 1., -1.)
        shift[(c*dif*e) == 0] = 0
        upper = t.relu(pre+shift[:, None])@o.T
        k = (t.where(aligned, c.abs(), 0.)*t.minimum(dif.abs(), e.abs())).sum(1)/4
        err = ((signed(upper)-k).abs()/(1+q)).max()
        assert err < 1e-10
        predicted = wins(z, (k-d)[:, None])
        actual = wins(upper)
        verify(label+'.bestGate', rate(predicted))
        for name, val in dict(oracle=actual, mismatch=predicted != actual, rescued=actual & ~wins(z),
                              harmed=~actual & wins(z), moved=(shift != 0).double().mean(1)).items():
            extra[label+'.'+name] = rate(val)
        extra[label+'.error'] = float(err)
    for label, start in zip(('WF.', 'MF.'), arms[:2]):
        for scale in ('C', 'Q', 'U', 'X'):
            for kind, src, dst in [('y10', arms[2], start), ('y01', start, arms[2])]:
                delta = src[1]*dst[2][scale]/src[2][scale]-dst[1]
                verify(label+scale+'.'+kind, rate(wins(dst[0], delta[:, None])))
    return checked, ints, extra


def main(quick):
    start = time.process_time()
    weights = data()
    with np.load(HERE/'main.npz') as main:
        keys, results = main['keys'], main['data']
    indices = [0, 176] if quick else list(range(304))
    count, exact = 0, np.zeros(3, int)
    rows = []
    for i in indices:
        n, signs, row = verify_start(weights[i], 5180000+i, dict(zip(keys, results[i])), 8192, True)
        count += n
        exact += signs
        rows.append(row)
        if i % 64 == 0:
            print('independent', i+1, 'cpu', time.process_time()-start, flush=True)
    print('torch', t.__version__, 'cpu fp64. All', count, 'checks passed. Exact (-,0,+)', exact)
    print('max oracle error', max(row[label+'.error'] for row in rows for label in 'WMF'))
    if not quick:
        np.savez_compressed(HERE/'oracle.npz', **{k: [r[k] for r in rows] for k in rows[0]})


if __name__ == '__main__':
    main('quick' in sys.argv)
