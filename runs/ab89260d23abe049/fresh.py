"""Independent CPU starts. Freeze A at 32768, score later gate interactions at 65536."""
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

from base import CACHE, HERE, Cases, Net, mat, run
from causal import collect
from controls import panel, stages
from forecast import digest, predict, rms
from veto import probe, select

SEEDS = np.arange(937000,937038)
FILE = HERE / 'fresh.npz'
X = np.random.default_rng(936310).normal(size=(4096,10))
TEST = [Cases(s,2048) for s in (936300,936301)]
EXTRA = [panel(s,2048,8) for s in (936302,936303)]


def saved(phase):
    return np.stack([np.load(CACHE / f'{phase}{s}.npy') for s in SEEDS])


def unpack(arr):
    for row in arr.astype(float):
        yield Net(row[:16],row[16:272].reshape(16,16),row[272:].reshape(10,16))


def signals(w):
    _,_,gain = select(w)
    weights = w.a**2 * w.O[:8].var(0)
    polarity = np.sign(w.a) @ weights / weights.sum()
    accuracy = np.mean(mat(run(w,X),w.O).argmax(1)==X.argsort(1)[:,-2])
    scales = rms(w)
    stats = [probe(stages(w,q,scales)[0]) for q in EXTRA]
    def value(name):
        return np.mean([s[name] for s in stats])
    l = (value('P0')-value('M0'))/2
    j = (value('Pgate')-value('Mgate'))/2-l
    return np.array([gain,accuracy,polarity,value('D'),l,j])


def midway(x):
    rows = np.stack([signals(w) for w in unpack(x)])
    assert (rows[:,3]!=0).all() and np.isfinite(rows).all()
    print('32768 frozen',len(SEEDS),'weights',digest(x),'scores',digest(rows))
    print('start A32 predicted_high accuracy polarity D32 L32 J32')
    for s,(a,acc,p,d,l,j) in zip(SEEDS,rows,strict=True):
        print(s,f'{a:.8f}',int(a>3),*(f'{v:.7f}' for v in [acc,p,d,l/d,j/d]))
    np.save(CACHE/'early.npy',rows)


def late(x):
    y = np.stack([predict(w,TEST) for w in unpack(x)])
    assert np.isfinite(y).all()
    print('65536 weights',digest(x),'midpoint predictions',digest(y))
    print('mean predicted E',np.mean([np.einsum('bsnk,n->bk',v,q.p)[:,0]/3 for q,v in
                                      zip(TEST,y.transpose(1,0,2,3,4))]))
    (CACHE/'fresh_hash').write_text(digest(y))


def assess(early,final,idx):
    a,p,d,l,j = early[:,0],early[:,2],early[:,3],early[:,4],early[:,5]
    b,e,u,v = final[:,0],final[:,3],final[:,4],final[:,5]
    assert (d!=0).all() and (e!=0).all()
    high = a>3
    success = b>10
    print('A32>3 predicts A64>10: TP FP FN TN',*(int(((high==i)&(success==k)).sum())
          for i,k in [(1,1),(1,0),(0,1),(0,0)]))
    def outcome(label,arr,direction=1,cut=None):
        good = np.isfinite(arr)
        if good[0]:
            lo,hi = np.quantile(arr[good][1:],[.025,.975])
            print(label,f'{arr[0]:.6f} [{lo:.6f},{hi:.6f}] undefined={len(arr)-good.sum()}',
                  '' if cut is None else f'point {">" if direction==1 else "<"} {cut} '+
                  ('PASS' if direction*arr[0]>direction*cut else 'FAIL'))
        else:
            print(label,'undefined')
    def frac(t,m):
        x = t[idx].sum(1)
        y = m[idx].sum(1)
        return np.divide(x,y,out=np.full(y.shape,np.nan),where=y!=0)
    def corr(x,y):
        dx = rankdata(x[idx],axis=1)-(len(x)+1)/2
        dy = rankdata(y[idx],axis=1)-(len(y)+1)/2
        with np.errstate(invalid='ignore',divide='ignore'):
            z = (dx*dy).sum(1)/np.sqrt((dx**2).sum(1)*(dy**2).sum(1))
        assert np.isclose(z[0],spearmanr(x,y).statistic)
        return z
    ba = (frac(high & success,success) + frac(~high & ~success,~success))/2
    outcome('balanced accuracy',ba,1,.75)
    for key,y,sign,lim in [('L',u,-1,-.15),('J',v,1,.12)]:
        alpha = frac(y*high,e*high)
        beta = frac(y*~high,e*~high)
        outcome(key+' high',alpha)
        outcome(key+' other',beta)
        outcome(key+' difference',alpha-beta,sign,lim)
        outcome('rho A32,'+key,corr(a,y/e),sign,-.4 if sign==-1 else .2)
        for label,alt in [('accuracy',early[:,1]),('polarity',p),('L32',l/d),('J32',j/d),('A64',b)]:
            outcome('rho '+label+','+key,corr(alt,y/e))
    print('Per start: A32 A64 D64 L64 J64')
    for s,aa,bb,ee,uu,vv in zip(SEEDS,a,b,e,u,v):
        print(s,*(f'{t:.6f}' for t in [aa,bb,ee,uu/ee,vv/ee]))


def results(x):
    import report
    early = np.load(CACHE/'early.npy')
    y = np.stack([signals(w) for w in unpack(x)])
    keys,values,forecast = zip(*(collect(w,TEST) for w in unpack(x)))
    assert digest(np.stack(forecast))==(CACHE/'fresh_hash').read_text()
    assert np.isfinite(values).all()
    rng = np.random.default_rng(936309)
    n = len(SEEDS)
    idx = np.vstack([np.arange(n),rng.integers(n,size=(20000,n))])
    report.DRAW = np.eye(n)[idx[1:]].mean(1)
    print('Fresh 65536, paired start bootstrap PCG64 936309')
    assess(early,y,idx)
    raw = dict(zip(keys[0],np.moveaxis(np.stack(values),-1,0)))
    report.one(report.reduce(raw))
    np.savez_compressed(CACHE/'fresh_scores.npz',early=early,final=y,fields=keys[0],data=values)


def histories(x):
    from history import highs, middle, train_control
    from report import estimate
    dev = Cases(936006,2048)
    hi = [Cases(s,4096) for s in (936304,936305)]
    rows = []
    for w in unpack(x):
        controls = list(train_control(w,dev))
        tests = [middle(w,q,controls) for q in TEST]
        names,vals = zip(*tests)
        high,order,z = zip(*(highs(w,q) for q in hi))
        row = dict(zip(names[0],np.array(vals).mean((0,1))))
        for k in [2,3,4]:
            chosen = [len(s)==k for s in order[0]]
            numbers = np.stack(z)[:,chosen].sum((0,1))
            row.update({str(k)+name:v/numbers[-1] for name,v in zip(high[0],numbers)})
        rows.append(row)
    data = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    print('Fresh P4. MSE on middle rivals and later highs')
    for k in ['top','clip','forget','mean','maxgap','minone','fitMean']:
        estimate(k,data[k])
        if k!='top':
            limit = .1 if k in ('clip','forget') else 0 if k=='mean' else None
            estimate('gain over '+k,data[k]-data['top'],data[k],limit,True)
    for k in '234':
        estimate(k+' mean',data[k+'mean'])
        for v in ['additive','zero','first']:
            key = k+v
            limit = 0 if k!='2' and v!='first' else None
            estimate(k+' gain over '+v,data[key]-data[k+'mean'],data[key],limit,True)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='save':
        np.savez_compressed(FILE,seeds=SEEDS,mid=saved('mid'),end=saved('end'))
    else:
        phase = 'mid' if cmd=='mid' else 'end'
        if '--new' in sys.argv:
            weights = saved(phase)
        else:
            with np.load(FILE) as f:
                assert np.array_equal(f['seeds'],SEEDS)
                weights = f[phase]
        {'mid':midway,'forecast':late,'score':results}[cmd](weights)
        if cmd=='score':
            histories(weights)
