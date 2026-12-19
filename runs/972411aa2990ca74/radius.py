"""Transfer to two ordinary batches coupled by a Gaussian-measure-preserving edit of one row."""
import argparse
from functools import cache
from hashlib import sha256
import resource
import time

import numpy as np
from scipy.special import gammainc, gammaincinv, softmax
import torch

from az import jumps, response
from core import AGE, BATCH, CACHE, DIM, N, ROOT, STEPS, STOP, hazard, network, residuals, train, update
from follow import PANEL
from run import COUNT, digest, get, location
from tangent import check_step, hessian_vector, shifts, update_delta

BINS = 16
NAMES = 'AERBSDF'


def stream_seed(i, control=False):
    return (1972000+i+1000*control if i>=0 else 1978600+50*control-1-i)


def draw(rng):
    x = rng.standard_normal((BATCH,N))
    return x, x.argsort(1, kind='stable')[:, -2]


def reflect(x, bins):
    half = (x@x)/2.
    u = gammainc(N/2, half)
    v = (2*np.floor(u*bins)+1)/bins-u
    assert 0 < v < 1
    other = gammaincinv(N/2,v)
    # Independent CDF for chi-square with ten degrees of freedom.
    cdf = 1.-np.exp(-other)*(1.+other+other**2/2.+other**3/6.+other**4/24.)
    assert abs(cdf-v)<1.e-13
    return np.sqrt(other/half)


def initial(state, bins, rng):
    x, y = draw(rng)
    c = reflect(x[0], bins)
    w = network(state[0])
    h, e, f = residuals(w, x, y)
    g = jumps.gradient(w, x, h, e, f)
    z = h[-1, 0] @ w.Wo.T
    adj = c*softmax(c*z)-softmax(z)
    adj[y[0]] -= c-1
    delta = jumps.gradient(w, x[:1], h[:,:1], adj[None], f[:,:1])/BATCH
    base = update(state, g, 1)
    return c, base, update(state, g+delta, 1)-base, delta


def calibrate():
    grid = (4, 8, 16, 32, 64, 128, 256)
    risk = []
    for i in range(-8,0):
        b = get('cut', i)
        s = b['s']
        val, U = response.modes(b['H'], s)
        rows = []
        for n in grid:
            _, _, (w, m, _), _ = initial(b['state'], n, np.random.default_rng(stream_seed(i)))
            z = response.propagate(val, STEPS[1:STOP-1], AGE+1, (w/s) @ U, (m*s) @ U) @ U.T
            rows.append(-np.expm1(-hazard(b['c'], z).sum()))
        risk.append(rows)
    p = np.mean(risk,axis=0)
    print('Dev only -8..-1: bin counts', grid, 'projected event fractions', p)
    print('closest to .80', grid[int(np.argmin(abs(p-.8)))])


def predict(i, bank):
    rng = np.random.default_rng(stream_seed(i))
    c, A, delta, delta_g = initial(bank['state'], BINS, rng)
    crossing = np.full(4, -1)
    pulse = np.zeros(DIM)
    t = STOP+1
    for k in range(2, STOP+1):
        x, y = draw(rng)
        if k > t:
            A, _ = train(A, x, y, k)
            continue
        w = network(A[0])
        h, p, f = data = residuals(w, x, y)
        g = jumps.gradient(w, x, *data)
        post = update(A, g, k)
        sites, dh = shifts(w, x, h, f, delta[:1])
        if sites[0,0] >= 0:
            t = k
            crossing = sites[0]
            mask = f.copy()
            mask[tuple(crossing[:3])] ^= True
            pulse = jumps.gradient(w, x, h, p, mask)-g
        else:
            dg = hessian_vector(w, x, y, data, delta[0], dh[0])
            d = update_delta(delta, post, g, dg, k)
            if k == 2 and (i < 0 or i%24 == 0):
                check_step(A, x, y, k, delta, dg, d)
            delta = d
        A = post
    scrambled = pulse*(2*np.random.default_rng(stream_seed(i, True)).integers(2, size=DIM)-1)
    np.testing.assert_array_equal(abs(pulse), abs(scrambled))
    return dict(c=c, delta=delta_g, t=t, site=crossing, pulse=pulse, scrambled=scrambled, end=A[0])


@cache
def panel(dev):
    start = 1978750 if dev else 1974000
    x = np.vstack([np.random.default_rng(start+j).normal(size=(PANEL, N)) for j in (0,1)])
    return x, x.argsort(1, kind='stable')[:, -2]


def choices(i, states):
    x,y = panel(i<0)
    predictions = []
    for w, _, _ in states:
        a,r,o = network(w)
        h = np.zeros((len(x),len(a)))
        for v in x.T:
            h = np.maximum(h @ r.T+v[:,None]*a, 0.)
        predictions.append((h @ o.T).argmax(1))
    c = np.stack(predictions)
    a,e = c[:2]
    moved = c!=a
    vals = (moved, moved & (c==e), moved & (c==y), moved & (a==y), c!=y, c!=e)
    return np.stack(vals, 1).reshape(len(states),len(vals),2,PANEL).sum(-1)


def measure(i, bank, p):
    rng = np.random.default_rng(stream_seed(i))
    x,y = draw(rng)
    v = x.copy()
    v[0] *= reflect(x[0], BINS)
    np.testing.assert_array_equal(v[0].argsort(kind='stable'), x[0].argsort(kind='stable'))
    w = network(bank['state'][0])
    a, b = residuals(w, x, y), residuals(w, v, y)
    np.testing.assert_array_equal(a[2], b[2])
    g, h = jumps.gradient(w, x, *a), jumps.gradient(w, v, *b)
    err = np.linalg.norm(h-g-p['delta'])
    A, E = (update(bank['state'], z, 1) for z in (g,h))
    R, B, S, D, F = E, A, A, A, E
    actual = np.full(4, -1)
    jump = np.zeros(DIM)
    t, many = STOP+1, 0
    u = int(p['t'])
    for k in range(2, STOP+1):
        x,y = draw(rng)
        A, ref = train(A, x, y, k)
        w = network(E[0])
        data = residuals(w, x, y)
        ge = jumps.gradient(w, x, *data)
        if t > STOP and not np.array_equal(ref, data[2]):
            t = k
            diff = np.argwhere(ref!=data[2])
            many = len(diff)
            actual[:3] = diff[0]
            actual[3] = 1-2*int(ref[tuple(diff[0])])
            jump = ge-jumps.gradient(w, x, data[0], data[1], ref)
        E = update(E, ge, k)
        F = E if k < t else train(F, x, y, k, ref)[0]
        if k == u:
            address = tuple(p['site'][:3])
            assert 1-2*int(ref[address])==p['site'][3]
            repaired = data[2].copy()
            repaired[address] = ref[address]
            R = update(R, jumps.gradient(w, x, data[0], data[1], repaired), k)
            changed = ref.copy()
            changed[address] ^= True
            B = train(B, x, y, k, changed)[0]
            S = train(S, x, y, k, add=p['scrambled'])[0]
        elif k < u:
            R, B, S = E, A, A
        else:
            R, B, S = (train(a, x, y, k)[0] for a in (R,B,S))
        D = A if k < u+8 else train(D, x, y, k, add=p['pulse'] if k == u+8 else None)[0]
    np.testing.assert_array_equal(A[0], p['end'])
    states = (A,E,R,B,S,D,F)
    return dict(actual=actual, t=t, many=many, err=err, jump=jump, choices=choices(i, states),
                weights=np.stack([a[0] for a in states]))


def reference(i):
    """Replay the original and changed examples and the predicted switch using Torch."""
    from verify import restore, step
    bank = get('cut', i)
    p, outcome = get('radius', i), get('radial', i)
    A,E,B = (restore(bank['state'], 1) for _ in range(3))
    rng = np.random.default_rng(stream_seed(i))
    t = STOP+1
    for k in range(1, STOP+1):
        x = torch.from_numpy(rng.standard_normal((BATCH,N)))
        y = x.topk(2, dim=1).indices[:,-1]
        _, f = step(A, x, y, k)
        changed = x.clone()
        if k == 1:
            changed[0] *= float(p['c'])
        _, e = step(E, changed, y, k)
        if t > STOP and not torch.equal(f, e):
            t = k
        mask = None
        if k == p['t']:
            mask = f.clone()
            mask[tuple(p['site'][:3])].logical_not_()
        step(B, x, y, k, inherit=mask)
    assert t == outcome['t']
    weights = np.stack([v[0].detach().numpy() for v in (A,E,B)])
    return np.max(abs(weights-outcome['weights'][[0,1,3]]))


def collect(stage, starts, replay=False):
    h = sha256()
    start = time.process_time()
    for r,i in enumerate(starts,1):
        bank = get('cut', i)
        record = predict(i, bank) if stage=='radius' else measure(i, bank, get('radius', i))
        code = digest(record)
        h.update(code.encode())
        if replay:
            assert code==digest(get(stage,i))
        else:
            destination = location(stage, i)
            np.savez(destination, **record)
            destination.with_suffix('.sha').write_text(code+'\n')
        if r%16==0 or r==len(starts):
            print(stage, 'count', r, 'CPU s', round(time.process_time()-start,3), flush=True)
    print('exact replay' if replay else 'acquired', stage, h.hexdigest())


def observations(starts):
    for i in starts:
        p, y = get('radius', i), get('radial', i)
        scale = get('cut', i)['s']
        t, u = int(y['t']), int(p['t'])
        correct = t<=STOP and u==t and np.array_equal(p['site'], y['actual'])
        rec = dict(seed=stream_seed(i), c=float(p['c']), j0=np.linalg.norm(p['delta']*scale),
                   initial_error=float(y['err']), t=t, predicted=u, matched=int(correct),
                   actualSite=','.join(map(str,y['actual'])), predictedSite=','.join(map(str,p['site'])),
                   multiplicity=int(y['many']), j2=np.sum((y['jump']*scale)**2),
                   jump_error=np.sum(((y['jump']-p['pulse'])*scale)**2))
        for j,a in enumerate(NAMES):
            for k, name in enumerate(('change','hit','fixed','harm','error','vsE')):
                rec[a+name] = int(y['choices'][j,k].sum())
            rec[a+'panel0'] = y['choices'][j,0,0]
            rec[a+'hit0'] = y['choices'][j,1,0]
        yield rec


def report(starts):
    from tables import lineout
    from report import Scores, ratio
    import csv

    dev = starts[0]<0
    z = list(observations(starts))
    path = (CACHE if dev else ROOT)/'radius.tsv'
    lineout(path,z)
    b = Scores(len(starts), dev)
    def v(field):
        return np.asarray([r[field] for r in z])
    def s(field):
        return b.w @ v(field)
    n = len(starts)
    t,u = v('t'),v('predicted')
    seen = b.w @ (t<=STOP)
    print('\nP8 two ordinary native streams. Same',len(starts),'prefixes in original order. Change only first row radius.')
    print('PCG64 1972000+i, t=1..128 FP64. u=chi-square10 CDF(||x||²) reflected inside one of',BINS,
          'equal intervals. Rank and all initial masks exactly checked.')
    print('PCG64 1973000+i signs, 1974000/1 fresh 4096-row panels, 1966900 paired 20k. All choices at fixed +128.')
    print('R repairs predicted gate in E. B forces predicted gate in A. S coordinate signs, D same pulse delayed eight, F all A masks.')
    print('c quantiles', np.quantile(v('c'), [0,.05,.5,.95,1]), 'largest analytic initial gradient error', max(v('initial_error')))
    print('initial scaled shock quantiles', np.quantile(v('j0'), [0,.10,.5,.9,1]))
    print('observed hits, predicted hits, observed/predicted no hit, exact time, exact joint, multiple, false alarm, delay out of window',
          (t<=STOP).sum(), (u<=STOP).sum(), (t>STOP).sum(), (u>STOP).sum(), ((t==u)&(t<=STOP)).sum(),
          v('matched').sum(), (v('multiplicity')>1).sum(), ((u<=STOP)&(t>STOP)).sum(), ((u<=STOP)&(u+8>STOP)).sum())
    b.score('P8-event-recall', ratio(s('matched'),seen), .90)
    b.score('P8 precision', ratio(s('matched'), b.w @ (u<=STOP)))
    b.score('P8 relative jump SSE', ratio(s('jump_error'),s('j2')))
    print('arm, changes, exact E, fixes, harms, errors, vs E, F1 on each panel')
    f1 = {}
    for a in NAMES:
        sums = [v(a+k).sum() for k in ('change','hit','fixed','harm','error','vsE')]
        h, q = v(a+'hit0').sum(), v(a+'panel0').sum()+v('Epanel0').sum()
        print(a, *sums, ratio(2*h,q), ratio(2*(sums[1]-h),sums[0]+v('Echange').sum()-q))
        b.score('P8 '+a+' changed', s(a+'change')/(n*2*PANEL))
        b.score('P8 '+a+' accuracy shift', (s(a+'fixed')-s(a+'harm'))/(n*2*PANEL))
        f1[a] = ratio(2*s(a+'hit'), s(a+'change')+s('Echange'))
        b.score('P8 '+a+' F1', f1[a])
    b.score('P8-choice-F1', f1['B'], .35)
    for a in 'SD':
        b.score('P8-F1-vs-'+a, f1['B']-f1[a], .10)
    b.score('P8 R/E', ratio(s('Rchange'),s('Echange')))
    for label,value in b.results.items():
        print('CHECK', label, *value)
    print('P8 passed', sum(v[0]=='PASS' for v in b.results.values()), 'of', len(b.results))
    # Recompute all preregistered endpoints directly from raw rows, including
    # time, orientation and joint event equality.
    with path.open() as f:
        data = list(csv.DictReader(f, delimiter='\t'))
    x = np.array([[int(r['t'])<=128, int(r['t'])<=128 and r['t']==r['predicted'] and
                   r['actualSite']==r['predictedSite'], *[int(r[a+'change']) for a in 'EBSD'],
                   *[int(r[a+'hit']) for a in 'BSD']] for r in data],float)
    rng = np.random.default_rng(1978900 if dev else 1966900)
    q = np.vstack([x.sum(0), *[x[rng.integers(n,size=(200,n))].sum(1) for _ in range(100)]])
    h = 2*q[:,6:]/(q[:,2:3]+q[:,3:6])
    for trial, pred in zip((q[:,1]/q[:,0],h[:,0],h[:,0]-h[:,1],h[:,0]-h[:,2]), b.results.values(), strict=True):
        np.testing.assert_allclose(np.r_[trial[0], np.quantile(trial[1:], [.025,.975])], pred[1:4])
    print('P8 direct table recount matched all four estimates and intervals.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('calibrate','radius','radial','score','all','check'))
    parser.add_argument('lo', type=int, nargs='?', default=0)
    parser.add_argument('hi', type=int, nargs='?', default=COUNT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage=='calibrate':
        calibrate()
    starts = range(args.lo,args.hi)
    for stage in ('radius','radial'):
        if args.stage in ('all',stage):
            collect(stage,starts)
    if args.stage in ('check','all'):
        sample = sorted({starts[0],starts[len(starts)//2],starts[-1]})
        for stage in ('radius','radial'):
            collect(stage, sample, True)
        errors = [reference(i) for i in sample]
        print('Independent Torch full original, edited row, and gate replay. Start offsets, maximum errors', sample, errors)
        assert max(errors)<1.e-9
    if args.stage in ('all','score'):
        report(starts)
    print('CPU s, peak KiB', round(time.process_time(), 4), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main()
