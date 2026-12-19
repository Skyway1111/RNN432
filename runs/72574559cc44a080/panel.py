"""Independent quartet audit on fixed archives. Axes are (+H,+L,-H,-L), prefix, unit or class."""
from hashlib import sha256
from io import BytesIO
from math import comb
from pathlib import Path
from subprocess import check_output
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
A = '144c9320f1f5ffa892745c7d0361045589662024:runs/a0f121497e34cbd7/ordinary.npz'
B = 'e446af8670b16cb9cb44cd9d18c63e25e04e9b46:runs/2231b09a2ca17ca1/'
AGES = (4096, 16384, 65536, 1048576)
S = np.array([1., 1., -1., -1.])[:, None]
T = np.array([1., -1., 1., -1.])[:, None]
ST = S*T
BASE = ('C', 'Q', 'U')
ROOT = 5180000


def archive(path):
    raw = check_output(['git', 'show', path])
    print(path, sha256(raw).hexdigest())
    return np.load(BytesIO(raw))


def learners(pilot=False):
    with archive(A) as a:
        assert np.array_equal(a['init'], 2160000+np.arange(192))
        ix = list(a['steps']).index
        wa = np.concatenate((a['earlier'][:, list(map(ix, AGES[:-1]))], a['W'][:, None]), axis=1)
        assert a['steps'][-1] == AGES[-1]
    with archive(B+'prefix.npz') as b, archive(B+'late_end.npz') as e:
        ix, j = list(b['ages']).index, list(e['arms']).index('N')
        start = b['state'][:, list(map(ix, AGES[:-1])), 0]
        end = e['w'][:128, j]
        assert tuple(e['steps'][[0, -1]]) == AGES[-2:]
        assert start[:, -1].tobytes() == end[:, 0].tobytes()
        wb = np.concatenate((start, end[:, -1:]), axis=1)
    print('B common W at 65536 byte identical', len(wb))
    if pilot:
        return np.arange(2160000, 2160004), wa[:4].astype(float)
    seeds = np.r_[2160016:2160192, 2322000:2322128]
    return seeds, np.concatenate((wa[16:], wb)).astype(float)


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


class Panel:
    def __init__(self, n, seed, prefix=None):
        r = rng(seed)
        self.x = x = r.standard_normal((n, 9)) if prefix is None else prefix
        self.i = i = np.arange(n)
        self.a, self.b = a, b = x.argsort()[:, -1:-3:-1].T
        y = x.copy()
        y[i, a], y[i, b] = x[i, b], x[i, a]
        self.orders = np.vstack((x, y))
        hi, lo = ndtr(-x[i, a]), ndtr(x[i, b])
        self.mass = np.minimum(hi, lo)
        self.w = self.mass/self.mass.sum()
        u, v = r.random((2, n))
        self.h, self.l = -ndtri(hi*u), ndtri(lo*v)
        assert np.all(self.h > x[i, a]) and np.all(self.l < x[i, b])

    def summary(self, z, d=None):
        a, b = z[:, self.i, self.a], z[:, self.i, self.b]
        outside = z.copy()
        outside[:, self.i, self.a] = outside[:, self.i, self.b] = -np.inf
        best = outside.max(-1)
        m = ST*(a-b)
        y = np.where(ST > 0, a, b)
        pair = m.min(0) > 0
        access = (np.maximum(a, b) > best).all(0)
        hit = (m > 0) & (y > best)
        strict = hit.all(0)
        assert np.array_equal(strict, pair & access)
        if d is None:
            return strict
        threshold = d - np.minimum(m.min(0), 2*(y-best).min(0))
        assert np.all(threshold > -1e-10)
        threshold = np.maximum(threshold, 0)
        assert np.array_equal(strict, d > threshold)
        return strict, threshold, pair, access, hit, m, 2*best-a-b, (m == 0) | (y == best)

    def drive(self, w):
        wi, r, o = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
        h = np.zeros((len(self.orders), 16))
        for x in self.orders.T:
            h = np.maximum(h@r.T + x[:, None]*wi, 0.)
        p, m = np.split(h@r.T, 2)
        return p, m, wi, o

    def final(self, p, m, wi):
        h, l = self.h[:, None]*wi, self.l[:, None]*wi
        return np.maximum(np.array([p+h, p+l, m+h, m+l]), 0.)

    def overlap(self, p, m, wi, o):
        h, l = -self.h[:, None]*wi, -self.l[:, None]*wi
        left = np.maximum(np.minimum(p, m), np.minimum(h, l))
        right = np.minimum(np.maximum(p, m), np.maximum(h, l))
        span = np.maximum(right-left, 0.)
        b = (o[self.a]-o[self.b])*np.sign((p-m)*wi)/4
        return (b*span).sum(1), span, b


def rms(z):
    return np.sqrt(((z-z.mean(-1, keepdims=True))**2).mean((0, 2)))


def positive(q):
    return np.where(q > 0, q, 1.)


class Audit:
    def __init__(self, p, w, out):
        self.p = p
        self.drive = x, y, wi, o = p.drive(w)
        self.hidden = h = p.final(x, y, wi)
        d, span, b = p.overlap(x, y, wi, o)
        z = h.reshape(-1, 16)@o.T
        z = z.reshape(4, -1, 10)
        ret = p.summary(z, d)
        self.y, self.t, self.pair, self.access, hit, m, rival, tie = ret
        self.d = d
        self.terms = (d, (ST*m).mean(0), (T*m).mean(0), (S*m).mean(0), np.maximum(rival, 0))
        c = o[p.a]-o[p.b]
        dr, dx = np.abs(x-y), np.abs(wi)*(p.h-p.l)[:, None]
        limit = np.minimum(dr, dx)
        cap = (np.abs(c)*dr).sum(1)/4
        end = (np.abs(c)*dx).sum(1)/4
        joint = (np.abs(c)*limit).sum(1)/4
        up = (np.maximum(b, 0)*limit).sum(1)
        assert np.all(d <= up+1e-10) and np.all(up <= joint+1e-10)
        assert np.all(joint <= np.minimum(cap, end)+1e-10)
        q = rms(z)
        u = np.sqrt(p.w@(q*q))
        gap = np.partition(z, -2, axis=-1)[:, :, -2:]
        noise = np.sqrt(((h*c)**2).sum(2).mean(0))
        self.scales = dict(C=positive(cap), Q=positive(q), U=positive(u), X=positive(end),
                           J=positive(joint), P=positive(np.sqrt((m*m).mean(0))),
                           G=positive(np.sqrt(((gap[:, :, 1]-gap[:, :, 0])**2).mean(0))),
                           V=positive(noise), R=1.)
        raw = m.mean(0)
        none = ~(span > 0).any(1)
        tol = np.abs(d) <= 1e-11*q
        assert np.all(d[none] == 0)
        assert np.max(np.abs(raw-d)/(1+q)) < 1e-11
        self.hits = hit@p.w
        for k, val in dict(Y=self.y, pair=self.pair, access=self.access, pos=d > 0,
                           rawpos=raw > 0, zero=d == 0, noSpan=none, faux=none & (raw > 0),
                           tiny=tol, missedZero=tol != none, extraZero=(d == 0) != none,
                           tie=tie.any(0), zeroC=cap == 0, zeroQ=q == 0, zeroT=self.t == 0,
                           zeroX=end == 0, bestGate=up > self.t, bestJoint=joint > self.t,
                           posCap=cap > self.t, half=.5*d > self.t, twice=2*d > self.t,
                           meanDQ=d/self.scales['Q'], meanTQ=self.t/self.scales['Q'],
                           C=cap, Q=q, X=end, J=joint).items():
            out[k] = p.w@val
        out.update(U=float(u), product=self.hits.prod(), prodAccess=out['pair']*out['access'],
                   rawError=np.max(np.abs(raw-d)/(1+q)), zeros=int(none.sum()),
                   fakeCount=int((none & (raw > 0)).sum()), ties=int(tie.any(0).sum()),
                   tinyDiff=int((tol != none).sum()), extraCount=int(((d == 0) != none).sum()))

    def change(self, out, key, h, o, d):
        z = h.reshape(-1, 16)@o.T
        z = z.reshape(4, -1, 10)
        real = self.p.summary(z)
        score = d > self.t
        w = self.p.w
        for k, v in dict(actual=real, predicted=score, disagree=real != score,
                         plus=real & ~self.y, minus=self.y & ~real, inc=d > self.d,
                         meanDelta=(d-self.d)/self.scales['Q']).items():
            out[key+'.'+k] = w@v

    def edit(self, out, sham, calibration):
        x, y, wi, o = self.drive
        for name, factor in [('boost', .25), ('damp', -.25), ('sham', sham*.25)]:
            delta = factor*(x-y)/2
            h = self.p.final(x+delta, y-delta, wi)
            d = self.p.overlap(x+delta, y-delta, wi, o)[0]
            self.change(out, name, h, o, d)
        delta = train_readout(calibration, o)
        u = (ST[:, :, None]*self.hidden).mean(0)
        for name, do in [('up', delta), ('down', -delta), ('perm', np.roll(delta[:9], 1, 0))]:
            if name == 'perm':
                do = np.vstack((do, delta[9]))
            d = self.d + ((do[self.p.a]-do[self.p.b])*u).sum(1)
            self.change(out, name, self.hidden, o+do, d)
            dz = (self.hidden.reshape(-1, 16)@do.T).reshape(4, -1, 10)
            out[name+'.dose'] = np.sqrt(self.p.w@rms(dz)**2)/self.scales['U']


def train_readout(cal, o):
    """Maximize calibrated E[D/Q] at 10% output RMS. All nine prefix labels sum to zero."""
    p, h = cal.p, cal.hidden
    u = (ST[:, :, None]*h).mean(0)
    grad = np.zeros_like(o)
    rows = (p.w/cal.scales['Q'])[:, None]*u
    np.add.at(grad, p.a, rows)
    np.add.at(grad, p.b, -rows)
    flat = h.reshape(-1, 16)
    cov = flat.T@(h*p.w[None, :, None]).reshape(-1, 16)/4
    delta = grad@np.linalg.pinv(cov, rcond=1e-12, hermitian=True)
    size = np.sqrt(np.sum((delta@cov)*delta)/10)
    assert size > 0
    return delta*(.1*cal.scales['U']/size)


def independent(d, t, w):
    """Exact product coupling probability for strict D > T."""
    i = t.argsort()
    cdf = np.r_[0., w[i].cumsum()]
    return w@cdf[np.searchsorted(t[i], d)]


def reorder(d0, t0, d1, t1, w, reverse):
    """Match quantiles of normalized difficulty, splitting atoms with differing mass."""
    a = (d0-t0).argsort()
    b = (d1-t1).argsort()
    if reverse:
        b = b[::-1]
    x, y = w[a].cumsum(), w[b].cumsum()
    x[-1] = y[-1] = 1.
    ends = np.sort(np.r_[x, y])
    widths = np.diff(ends, prepend=0.)
    i, j = a[np.searchsorted(x, ends)], b[np.searchsorted(y, ends)]
    return widths@(d1[j] > t0[i]), widths@(d0[i] > t1[j])


def factorial(a, b, q, r, out, name):
    """Five coordinates of the old contrast and outsider hurdle, 32 exact combinations."""
    options = [[v/g for v in s.terms] for s, g in ((a, q), (b, r))]
    value = []
    for mask in range(32):
        d, bias, order, high, rival = [options[(mask >> j) & 1][j] for j in range(5)]
        m = d + ST*bias + T*order + S*high
        good = (m > rival).all(0)
        if mask in (0, 31):
            assert np.array_equal(good, (a if mask == 0 else b).y)
        value.append(a.p.w@good)
    for j, key in enumerate(('D', 'bias', 'order', 'high', 'rival')):
        v = sum((value[k | 1 << j]-value[k])/(5*comb(4, k.bit_count()))
                for k in range(32) if not k & (1 << j))
        out[name+'.five.'+key] = v
    assert abs(sum(out[name+'.five.'+k] for k in ('D', 'bias', 'order', 'high', 'rival'))
               - value[-1]+value[0]) < 1e-12


def compare(a, b, redraw, out):
    w = a.p.w
    gain = w@b.y - w@a.y
    out['gain'] = gain
    out['support'] = w@(b.y & (a.d <= 0)) - w@(a.y & (b.d <= 0))
    out['supportUp'] = w@(b.y & (a.d <= 0))
    out['bothPos'] = w@((a.d > 0) & (b.d > 0))
    out['pairPart'] = .5*(gain+w@(b.pair & a.access)-w@(a.pair & b.access))
    out['redrawGain'] = w@redraw.y - w@a.y
    out['fixOnly'] = w@(b.y & ~a.y)
    out['breakOnly'] = w@(a.y & ~b.y)
    for name, q in a.scales.items():
        r = b.scales[name]
        d0, t0, d1, t1 = a.d/q, a.t/q, b.d/r, b.t/r
        y10, y01 = w@(d1 > t0), w@(d0 > t1)
        out[name+'.y10'] = y10
        out[name+'.y01'] = y01
        out[name+'.part'] = .5*(gain+y10-y01)
        if name not in (*BASE, 'X', 'J'):
            continue
        rr = redraw.scales[name]
        out[name+'.redraw'] = .5*(out['redrawGain'] + w@(redraw.d/rr > t0) - w@(d0 > redraw.t/rr))
        out[name+'.indep'] = .5*(gain+independent(d1, t0, w)-independent(d0, t1, w))
        for reverse in [False, True]:
            x, y = reorder(d0, t0, d1, t1, w, reverse)
            out[name+('.opp' if reverse else '.same')] = .5*(gain+x-y)
        for z in [.8, .9, .95, 1.05, 1.1, 1.25]:
            out[f'{name}.temp{z}'] = .5*(gain+w@(d1 > t0*z) - w@(d0*z > t1))
        factorial(a, b, q, r, out, name)
    for f in [.25, .5, .75]:
        q, r = [s.scales['C']**(1-f)*s.scales['X']**f for s in (a, b)]
        out[f'blend{f}'] = .5*(gain+w@(b.d/r > a.t/q)-w@(a.d/q > b.t/r))


def one(ws, n, key, calkey, shamkey, redrawkey):
    p = Panel(n, key)
    cal = Panel(2048, calkey)
    sham = rng(shamkey).choice([-1., 1.], (n, 16))
    out = dict(effective=1/(p.w@p.w), mass=p.mass.mean())
    stages = []
    for j, (w, label) in enumerate(zip(ws, 'EWMF')):
        row = {}
        s = Audit(p, w, row)
        if j:
            s.edit(row, sham, Audit(cal, w, {}))
            stages.append(s)
        out.update({label+'.'+k: v for k, v in row.items()})
    redraw = Audit(Panel(n, redrawkey, p.x), ws[-1], {})
    for s, lab in zip(stages[:2], 'WM'):
        row = {}
        compare(s, stages[-1], redraw, row)
        out.update({lab+'F.'+k: v for k, v in row.items()})
    return out


def acquire(mode):
    pilot = mode == 'pilot'
    seeds, ws = learners(pilot)
    n = 8192 if mode in ('main', 'replay') else 4096
    rows = []
    start = time.process_time()
    for i, (seed, w) in enumerate(zip(seeds, ws)):
        if pilot:
            keys = [5189200+4*i+j for j in range(4)]
        else:
            repeat = mode == 'repeat'
            keys = [ROOT+offset+i for offset in (1000*repeat, 2000, 3000, 4000+1000*repeat)]
        rows.append(one(w, n, *keys))
        if i % 32 == 0 or i+1 == len(ws):
            print(mode, i+1, seed, 'cpu', round(time.process_time()-start, 2), flush=True)
    keys = list(rows[0])
    data = np.array([[r[k] for k in keys] for r in rows])
    assert np.isfinite(data).all()
    print('rows, features', data.shape, 'n', n, 'sha256', sha256(data.tobytes()).hexdigest())
    if mode == 'replay':
        with np.load(HERE/'main.npz') as old:
            assert np.array_equal(old['seeds'], seeds) and np.array_equal(old['keys'], keys)
            np.testing.assert_array_equal(old['data'], data)
        print('full replay exact')
    else:
        np.savez_compressed(HERE/f'{mode}.npz', seeds=seeds, keys=keys, data=data)
    for k in ('W.pos', 'W.Y', 'F.Y', 'WF.gain', 'WF.C.part', 'WF.Q.part', 'WF.U.part', 'WF.X.part',
              'W.boost.predicted', 'W.boost.actual'):
        print(k, data[:, keys.index(k)].mean())


if __name__ == '__main__':
    assert sys.argv[1] in ('pilot', 'main', 'repeat', 'replay')
    acquire(sys.argv[1])

