"""Compare recurrent features using the same decoder rule and a disjoint test panel."""
import resource
import sys
import time
import numpy as np

from archive import load
from az.field import unpack
from az.model import W
from experiments.reversal import cases, advance, wins
from experiments.teaching import contrasts
from report import Pairs
from spec import CACHE, HERE, TEST, TIMES

ARMS = tuple('NKTFMABCDsb')
FIELDS = 'acc R7 R9 pair last rest H middle L'.split()


def design():
    def data(seed):
        x = np.random.default_rng(seed).normal(size=(32768,10))
        y = x.argsort(1)[:,-2]
        return x,y
    fit,train = data(TEST+20)
    x,label = data(TEST+21)
    gate = (cases(7,3,TEST+22,8192),cases(9,1,TEST+23,8192))
    return fit,np.eye(10)[train]-.1,x,label,gate,contrasts(x)


def hidden(w,x):
    return advance(w,np.zeros((len(x),16)),x)


def decoder(h,y):
    # Column normalization removes arbitrary hidden-unit scales.
    d = np.linalg.norm(h,axis=0)
    d[d==0] = 1
    coeff,_,rank,_ = np.linalg.lstsq(h/d,y,rcond=1e-12)
    return coeff/d[:,None],rank


def measure(w,panel,check=False):
    fit,y,x,label,gates,signal = panel
    feature = hidden(w,fit)
    wo,rank = decoder(feature,y)
    test = hidden(w,x)
    if check:
        rng = np.random.default_rng(828124)
        p = rng.permutation(16)
        d = np.exp2(rng.integers(-3,4,16))
        other = W(w.Wi[p]*d,w.Wh[p][:,p]*d[:,None]/d,w.Wo[:,p]/d)
        alt = hidden(other,x)
        dec,rank2 = decoder(hidden(other,fit),y)
        assert rank == rank2
        np.testing.assert_allclose(alt@dec,test@wo,rtol=1e-9,atol=1e-10)
        np.testing.assert_allclose(alt@other.Wo.T,test@w.Wo.T,rtol=1e-9,atol=1e-10)
    choice = test@np.stack([w.Wo.T,wo])
    pred = choice.argmax(-1)
    terms = signal[np.arange(len(x)),pred]
    contribution = terms.sum(2).mean(1)
    hit = pred==label
    score = hit.mean(1)
    rate = []
    for q in gates:
        h = advance(w,np.zeros((*q.prefix.shape[:2],16)),q.prefix)
        f = advance(w,h[:,None],q.suffix[None])
        mass = q.mass.min(0)
        rate.append([np.average(wins(f@row,q.target)[1].all((0,1)),weights=mass) for row in (w.Wo.T,wo)])
    rank10 = (x>x[:,-1:]).sum(1).clip(max=2)
    strata = [(hit*(rank10==j)).mean(1) for j in range(3)]
    np.testing.assert_allclose(np.sum(strata,axis=0),score)
    out = np.array([score,*rate,contribution,terms[:,:,-1].mean(1),score-.1-contribution,*strata]).T
    return out,rank,(pred[0]==pred[1]).mean()


def generate(path,n):
    w,_,s = load(path)
    start = time.monotonic()
    panel = design()
    j = TIMES.searchsorted(4096)
    n = min(n,len(s['seeds']))
    raw = np.empty((n,len(ARMS),2,len(FIELDS)))
    ranks = np.empty((n,len(ARMS)),int)
    match = np.empty_like(ranks,dtype=float)
    for i in range(n):
        for idx,arm in enumerate(ARMS):
            model = unpack(w[arm][i,j].astype(float),16,10)
            raw[i,idx],ranks[i,idx],match[i,idx] = measure(model,panel,i==0)
        if (i+1)%8==0:
            print('OLS starts',i+1,'CPU',time.process_time())
    assert np.isfinite(raw).all()
    np.savez_compressed(path/'readout.npz',arms=ARMS,fields=FIELDS,seeds=s['seeds'][:n],results=raw,ranks=ranks,match=match)
    print('ReLU permutation and scaling checks passed on first start, all arms.')
    print(f'OLS wall {time.monotonic()-start:.3f}s CPU {time.process_time():.3f}s RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}MiB')


def report(path):
    s = np.load(path/'readout.npz')
    raw = s['results']
    show = Pairs(len(raw)).show
    print('Exploratory t4096 readout refit. R7,R9 strict. pair, last, rest are raw contributions above chance.')
    print('H, middle, L are masses of correct decisions by final input rank 1,2,other. match and rank by model.')
    print('arm, readout',*FIELDS,'match rank')
    for a,arm in enumerate(ARMS):
        for j,method in enumerate(['native','OLS']):
            print(arm,method,*(f'{v:.6f}' for v in raw[:,a,j].mean(0)),
                  f"{s['match'][:,a].mean():.5f}",s['ranks'][:,a].mean())
    for pair in ['KN','KT','TN','CD','BA','KM','KF']:
        a,b = (ARMS.index(v) for v in pair)
        diff = raw[:,a]-raw[:,b]
        for f in (FIELDS if pair=='KN' else FIELDS[:3]):
            i = FIELDS.index(f)
            show(pair[0]+'-'+pair[1]+' '+f+' native',diff[:,0,i])
            show(pair[0]+'-'+pair[1]+' '+f+' refitted',diff[:,1,i])
            show(pair[0]+'-'+pair[1]+' '+f+' OLS minus native gap',diff[:,1,i]-diff[:,0,i])


if __name__=='__main__':
    path = CACHE if 'cache' in sys.argv else HERE
    if 'build' in sys.argv:
        generate(path,80)
    else:
        report(path)
