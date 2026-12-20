"""How much follows just from external access to the two leader positions?"""
import sys
from time import process_time
from resource import getrusage, RUSAGE_SELF

import numpy as np

from cases import Data, GROUPS, HERE, Net, ROOT, rng, strict, weights
from learn import linear
from pairs import ARMS, Signals, TEST, schedule, subset
from report import boot, estimates, load
from study import save, assemble

NAMES = ('W','filter','decoded','P','Pfilter','tied','tiedFilter')
METRICS = ('Y I J H last3 Ghit Yplus Ylost Iplus Iminus Iout Ipair Gout Gpair').split()


def decoder(net,p):
    # Predict membership, not the answer, from a single prefix state.
    h = net.feed(p)
    s = np.maximum(1.e-8,h.std(0))
    x = np.c_[h/s,np.ones(len(h))]
    y = np.zeros((len(p),9))
    y[np.arange(len(p))[:,None],p.argsort(1)[:,-2:]] = 1.
    penalty = .001*len(p)*np.diag(np.r_[np.ones(h.shape[1]),0.])
    return np.linalg.solve(x.T@x+penalty,x.T@y)/np.r_[s,1.][:,None]


def restrict(scores, pair):
    out = np.full_like(scores,-np.inf)
    r = np.arange(len(scores))
    out[r[:,None],pair] = scores[r[:,None],pair]
    out[:,-1] = scores[:,-1]
    return out


def predict(net, cal, data, coef, model):
    x = data.full()
    h = net.feed(x[:,:-1])
    z = h@net.R.T + x[:,-1,None]*net.a
    W = np.maximum(z,0.)@net.O.T
    # Both true and estimated filters use the observed prefix, with no access to its partner.
    pair = np.sort(x[:,:-1].argsort(1)[:,-2:])
    estimate = np.sort(linear(h,cal).argsort(1)[:,-2:])
    p = Signals(net,data.p)
    shift = coef[0]*p.box*np.tanh(linear(p.features('P'),coef[1]))
    P = np.maximum(z+shift[data.owner],0.)@net.O.T
    tied = model.feed(x)@net.O.T
    return dict(W=W,filter=restrict(W,pair),decoded=restrict(W,estimate),P=P,
                Pfilter=restrict(P,pair),tied=tied,tiedFilter=restrict(tied,pair)),pair,estimate


def score(net, future, cal, data, coeff, model):
    out, pair, estimated = predict(net,cal,data,coeff,model)
    q,i,j = data.counts
    y = data.truth()
    last = 9
    assert np.all((pair==y[:,None]).any(1) | (y==last))
    exact = (pair==estimated).all(1)
    rank = data.sample_rank()
    Y = {k:strict(z[:4*q],y[:4*q]) for k,z in out.items()}
    I = {k:z[4*q:4*q+i].argmax(1)==y[4*q:4*q+i] for k,z in out.items()}
    for a,b in [('W','filter'),('P','Pfilter'),('tied','tiedFilter')]:
        assert not (Y[a] & ~Y[b]).any()
        assert not (I[a] & ~I[b]).any()
    G = (~Y['W']) & strict(future.feed(data.full()[:4*q])@future.O.T,y[:4*q])
    proposed = out['W'][4*q:4*q+i].argmax(1)
    outside = (proposed!=last) & ~(pair[4*q:4*q+i]==proposed[:,None]).any(1)
    assert not (outside & I['W']).any()
    summary = []
    for a in NAMES:
        gain = I[a] & ~I['W']
        joint = Y[a] & ~Y['W']
        summary.append([Y[a].sum(),I[a].sum(),(out[a][-j:].argmax(1)==y[-j:]).sum(),
                        (I[a]&(rank==1)).sum(),(I[a]&(rank==3)).sum(),(Y[a]&G).sum(),
                        joint.sum(),(Y['W']&~Y[a]).sum(),gain.sum(),(I['W']&~I[a]).sum(),
                        (gain&outside).sum(),(gain&I['filter']).sum(),(Y[a]&G&Y['filter']).sum(),
                        (joint&Y['filter']).sum()])
    diagnostics = [q,i,j,(rank==1).sum(),(rank==3).sum(),G.sum(),outside.sum(),
                   exact[4*q:4*q+i].sum(),exact[:4*q].reshape(q,4).all(1).sum()]
    return dict(scores=np.array(summary),sizes=np.array(diagnostics))


def run(group,count=None):
    ids,ww = weights(group)
    fits = {k:load(k,group) for k in ('pairs','fit')}
    from learn import ARMS as FULL
    for f in fits.values():
        np.testing.assert_array_equal(f['ids'],ids)
    now = process_time()
    n = count or len(ids)
    results = []
    for j in range(n):
        i = GROUPS[group][0]+j
        seed = ROOT+5000+i
        net,final = Net.read(ww[j,0]),Net.read(ww[j,-1])
        cut = schedule(ROOT+4000+i)
        np.testing.assert_array_equal(cut,fits['pairs']['cut'][j])
        stats = []
        for hold in (False,True):
            if hold:
                train = subset(seed,80,(1,8192,1),cut,False).p[1:-1]
                data = subset(seed,85,TEST,cut,True)
                fid,arms = 'pairs',ARMS
            else:
                train = rng(seed,75).normal(size=(8192,9))
                data = Data(seed,TEST,10,90)
                fid,arms = 'fit',FULL
            f = fits[fid]
            dose = f['valid'][j,:,1]
            model = Net(net.a,net.R+f['tied'][j].T*dose[arms.index('tied')],net.O)
            coef = (dose[arms.index('P')],f['P'][j])
            stats.append(score(net,final,decoder(net,train),data,coef,model))
        results.append(dict(ids=ids[j],**assemble(stats)))
        if (j+1)%32==0 or j+1==n:
            print('filter',group,j+1,'CPU %.3f RSS %d'%(process_time()-now,getrusage(RUSAGE_SELF).ru_maxrss),flush=True)
    path = HERE/f'filter_{group}.npz'
    if count is None or path.exists():
        save(path,assemble(results),count)


def summary(group):
    a = load('filter',group)
    rows = {}
    for k in range(2):
        scores = a['scores'][:,k]
        sizes = a['sizes'][:,k]
        ratio = lambda x,y: x.sum()/y.sum() if y.sum() else np.nan
        q,i,j,h,t,g,off,acc,both = sizes.T
        print('Filter',group,('all pairs','withheld pairs')[k],'starts',len(q))
        print('q,i,j,record,third,G,impossible warm ordinary choice,correct decoded pair iid/both q',sizes.sum(0))
        print('ordinary impossible, ridge pair recovery and both orders',ratio(off,i),ratio(acc,i),ratio(both,q))
        print('arm           Y         I         J      record     third      Ghit      Y+        Y-        I+        I-   I+outside  I+filter   G+filter   Y+filter')
        for arm,v in zip(NAMES,scores.swapaxes(0,1)):
            den = [q,i,j,h,t,g,q,q,i,i,v[:,8],v[:,8],v[:,5],v[:,6]]
            print(f'{arm:11}',*(f'{ratio(x,y):9.6f}' for x,y in zip(v.T,den)))
        if group!='AB':
            continue
        for arm,ref in [('filter','W'),('decoded','W'),('P','filter'),('Pfilter','filter'),
                        ('tied','filter'),('tiedFilter','filter')]:
            for l,name in enumerate(METRICS[:6]):
                rows[f'{k} {arm}-{ref} {name}'] = scores[:,NAMES.index(arm),l]-scores[:,NAMES.index(ref),l],sizes[:,l]
        for arm in ('P','tied'):
            v = scores[:,NAMES.index(arm)]
            rows[f'{k} filter among {arm} G hits'] = v[:,12],v[:,5]
            rows[f'{k} filter among {arm} I gains'] = v[:,11],v[:,8]
    if group=='AB':
        est,dist = estimates(list(rows.values()),boot('AB',5509014))
        print('pointwise paired 95%, 0 all pairs, 1 held out')
        for key,m,(lo,hi) in zip(rows,est,np.quantile(dist,[.025,.975],axis=0).T):
            print(f'{key:34} {m: .7f} [{lo: .7f}, {hi: .7f}]')


if __name__=='__main__':
    if sys.argv[1]=='report':
        for group in ('A','B','C','AB'):
            summary(group)
    else:
        run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
