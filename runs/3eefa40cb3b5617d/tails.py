"""Exploratory robustness to unbounded tails and translation into a single-pass learner."""
import sys
from resource import RUSAGE_SELF, getrusage
from time import process_time, monotonic

import numpy as np
from scipy.special import ndtr, ndtri

from cases import Data, GROUPS, HERE, Net, Prefix, ROOT, rng, strict, swap, weights
from bounds import fixed, guard, guarded_interval
from learn import Learner, MARKS, RATES, STEPS, bptt, linear, rms
from score import pair_contrast
from study import assemble, fit, save, unpack

COUNTS = (2048, 8192, 1024)
ALPHAS = (.005, .025, .10)
NAMES = ('W', 'P', 'U', 'locked', 'clip99', 'clip95', 'clip81', 'fit95', 'sym95', 'sham95',
         'LS', 'LS_tied', 'distill', 'single', 'tied', 'iidR')
TERMS = ('Y I J Ghit stayG sameG fixed Ygain Ylost capG inG pwr error HJ Dchange Dviol').split()


def band(p, net, alpha, safety=None):
    """Keep every mask constant on each interval, and require the mixed derivative to vanish."""
    m, s = p.ranks.T
    upper = -ndtri(alpha*ndtr(-m))
    lower = ndtri(alpha*ndtr(s))
    if safety is None:
        safety = 1.e-10*(1.+abs(p.r).max(1))
    low = -p.box+safety
    high = p.box-safety
    mixed = np.zeros_like(low, dtype=np.int8)
    for j in (0, 1):
        for k, (a, b) in enumerate(((m, upper), (lower, s))):
            x = p.r[:, j]+a[:, None]*net.a
            y = p.r[:, j]+b[:, None]*net.a
            w = 2*safety+2.e-12*(1.+abs(x)+abs(y))
            u, v = np.minimum(x,y)-w, np.maximum(x,y)+w
            # Opposite signs at endpoints force both bounds to zero.
            low = np.maximum(low, np.where(v<0., -np.inf, -u))
            high = np.minimum(high, np.where(u>0., np.inf, -v))
            mixed += (1 if j == k else -1)*(u>0.)
    valid = (low<0.) & (high>0.) & (mixed==0)
    return np.where(valid, low, 0.), np.where(valid, high, 0.)


class Band:
    """Let the same protected fitter use the central 95.06% target for its legal widths."""
    def __init__(self, p):
        self.p = p
        self.box = p.box

    def features(self, arm):
        return self.p.features(arm)

    def interval(self, net):
        return band(self.p, net, .025)


def targets(net, rule, prefixes):
    x = swap(prefixes)[0].reshape(2*len(prefixes), -1)
    p = Prefix(net, prefixes)
    h = p.h.reshape(len(x), -1)
    change = rule.shift(p).repeat(2, axis=0)
    return x, h, change


def distill(net, teacher, train, validation, seed):
    """No labels or endings. Regress target drive first linearly and then through all recurrent uses."""
    x, h, u = targets(net, teacher, train)
    y, h0, u0 = targets(net, teacher, validation)
    target = h@net.R.T+u
    goal = h0@net.R.T+u0
    scale, base = rms(h), rms(h@net.R.T)
    design = h/scale
    lhs = design.T@design+1.e-4*len(h)*np.eye(len(scale))
    least = np.linalg.solve(lhs, design.T@u)/scale[:, None]
    # Optimize the deployed nonlinear recurrence itself on the same unlabelled prefixes.
    factor = .06*base/(np.sqrt(len(base))*scale[:, None])
    w = np.zeros_like(net.R)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    best, chosen, error = net.R, 0, np.mean((u0/base)**2)
    order = rng(seed, 15).permutation(len(x)).reshape(STEPS, -1)
    for t, idx in enumerate(order, 1):
        r = net.R+(w*factor).T
        model = Net(net.a,r,net.O)
        history = model.feed(x[idx], True)
        grad = (history[-1]@r.T-target[idx])/(base*base*len(idx))
        dw = (history[-1].T@grad + bptt(grad@r, history, r))*factor
        lr = RATES['tied']*(.10+.90*(1.-(t-1)/STEPS))
        m = .9*m+.1*dw
        v = .999*v+.001*dw*dw
        w = (1.-lr*.005)*w-lr*(m/(1.-.9**t))/(np.sqrt(v/(1.-.999**t))+1.e-8)
        if t in MARKS:
            candidate = Net(net.a,net.R+(w*factor).T,net.O)
            mse = np.mean(((candidate.feed(y)@candidate.R.T-goal)/base)**2)
            if mse < error:
                best, chosen, error = candidate.R, t, mse
    return least, best, chosen


def predict(net, rules, data, policy, ls, tied):
    p = Prefix(net, data.p)
    lo, hi, e, safety = guarded_interval(net, data.p, p)
    t = {'P': rules['P'].shift(p)}
    t['U'] = np.clip(t['P'], lo, hi)
    t['locked'] = np.clip(rules['locked'].shift(p, net=net), lo, hi)
    for alpha, name in zip(ALPHAS, ('clip99', 'clip95','clip81')):
        a, b = band(p, net, alpha, safety)
        t[name] = np.clip(t['P'], a, b)
        if name == 'clip95':
            u = np.tanh(linear(p.features('P'), policy.beta))
            t['fit95'] = policy.dose*u*np.where(u > 0., b, -a)
            radius = np.minimum(-a,b)
            t['sym95'] = np.clip(t['fit95'], -radius, radius)
            t['sham95'] = np.copysign(t['sym95'], rules['shuffle'].shift(p, raw=True))
    np.testing.assert_array_equal(abs(t['sham95']), abs(t['sym95']))
    z = data.inputs(p, net)
    out = {'W': np.maximum(0.,z)@net.O.T}
    for name, shift in t.items():
        assert np.all(abs(shift)<=p.box)
        out[name] = np.maximum(z+shift[data.owner],0.)@net.O.T
    x = data.full()
    # No alternative prefix at deployment. The explicit native checks take only the observed row.
    for name, r in [('LS', net.R+ls.T), ('LS_tied', net.R+ls.T), ('distill', tied),
                    *[(k, rules[k].edited(net).R) for k in ('single','tied','iidR')]]:
        h = (net if name in ('LS','single') else Net(net.a,r,net.O)).feed(x[:, :-1])
        drive = h@r.T
        out[name] = np.maximum(drive + x[:, -1, None]*net.a, 0.)@net.O.T
        t[name] = drive-p.r[data.owner, data.order]
    return p, z, t, out, e


def coverage(data, p):
    q = data.counts[0]
    m, s = p.ranks[:q].T
    h, l = data.hl.T
    tails = np.minimum(ndtr(-h)/ndtr(-m), ndtr(l)/ndtr(s))
    return [tails > alpha for alpha in ALPHAS]


def evaluate(net, final, rules, data, policy, ls, tied):
    p, z, t, out, e = predict(net, rules, data, policy, ls, tied)
    q, i, j = data.counts
    gold = data.truth()
    labels = gold[:4*q].reshape(-1,4)
    shape = (q, 4, -1)
    base = strict(out['W'][:4*q], gold[:4*q])
    G = ~base & strict(final.feed(data.full()[:4*q])@final.O.T, gold[:4*q])
    D = pair_contrast(out['W'][:4*q].reshape(shape), labels).mean(1)
    err = guard(net, data, p, z[:4*q].reshape(shape), e[:q])[0]
    cover = coverage(data, p)
    rms0 = rules['P'].scale/.05
    v = t['P'][q:q+i]
    result = []
    first = data.sample_rank()==1
    for name in NAMES:
        logits = out[name]
        win = strict(logits[:4*q], gold[:4*q])
        diff = abs(D-pair_contrast(logits[:4*q].reshape(shape),labels).mean(1))
        same = diff <= 1.e-10*(1.+abs(D))
        original = name in ('W','U','locked')
        projected = name in ('clip99','clip95','clip81','fit95','sym95','sham95')
        guarantee = (np.ones(q, bool) if original else
                     cover[0 if name=='clip99' else 2 if name=='clip81' else 1] if projected else np.zeros(q,bool))
        if original or projected:
            assert np.all(same[guarantee]), (name,diff[guarantee].max())
        stable = np.zeros(q,bool)
        if name=='W':
            change = np.zeros_like(v)
            stable = np.ones(q,bool)
        elif name in ('LS','LS_tied','distill','single','tied','iidR'):
            change = t[name][4*q:4*q+i]
        else:
            change = t[name][q:q+i]
            stable = fixed(z[:4*q].reshape(shape), t[name][:q], err)
            assert np.all(~stable | same)
            if original or projected:
                assert np.all(stable[guarantee]), name
        ordinary = logits[4*q:4*q+i].argmax(1)==gold[4*q:4*q+i]
        second = logits[-j:].argmax(1)==gold[-j:]
        result.append([win.sum(), ordinary.sum(), second.sum(), (G & win).sum(), (G & win & stable).sum(),
                       (G & win & same).sum(), same.sum(), (win & ~base).sum(), (base & ~win).sum(),
                       (G & win & guarantee).sum(), (G & guarantee).sum(), np.mean((change/rms0)**2),
                       np.mean(((change-v)/rms0)**2), (ordinary & first).sum(),
                       diff.mean(), (guarantee & ~same).sum()])
    return dict(metrics=np.array(result), measure=np.r_[q,i,j,G.sum(),*(m.sum() for m in cover)],
                choice=np.r_[policy.dose,policy.step], beta=policy.beta, ls=ls, tied=tied)


def run(group, count=None):
    dev = group=='dev'
    ids, ww = weights(group)
    start,wall = process_time(),monotonic()
    n = count or len(ids)
    out = []
    if not dev:
        with np.load(HERE/f'fit_{group}.npz') as z:
            fits = dict(z)
            np.testing.assert_array_equal(fits['ids'],ids)
    for j in range(n):
        i = (8600 if dev else GROUPS[group][0])+j
        train, val, test = [(ROOT+i+k) for k in ((-550,-450,-350) if dev else (6000,7000,5000))]
        net = Net.read(ww[j,0])
        final = Net.read(ww[j,-1])
        rules = unpack(assemble([fit(net,i,True)]),0) if dev else unpack(fits,j)
        learner = Learner(net,train,val,train)
        learner.train.p = Band(learner.train.p)
        learner.valid.p = Band(learner.valid.p)
        policy = learner.fit('locked')

        def iid_inputs(data):
            a, b, _ = data.counts
            return data.p[a:a+b]

        ls, tied, step = distill(net,rules['P'],iid_inputs(learner.train.data),
                                iid_inputs(learner.valid.data),train)
        del learner
        data = Data(test,COUNTS,len(net.O))
        r = evaluate(net,final,rules,data,policy,ls,tied)
        r.update(step=step, ids=ids[j])
        out.append(r)
        if dev:
            print('dev',i,'counts',r['measure'],'step',step)
        if (j+1)%8==0 or j+1==n:
            print('tails',group,j+1,'CPU %.3f wall %.3f RSS KiB %d' %
                  (process_time()-start,monotonic()-wall,getrusage(RUSAGE_SELF).ru_maxrss),flush=True)
    if not dev:
        save(HERE/f'tails_{group}.npz',assemble(out),count)


if __name__=='__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else None)
