"""One final self use. Which answers are attainable for any value of the parameter?"""
import sys
from time import monotonic

from score import Panel,FID
from spec import *

SUBSET = tuple('N U V A B CEh A+read sign other'.split())
BASIC = 'observed forceZero freeActivation individualBeta bestConstant recoveredByClosing harmedByClosing noSource wrongNoSource unfixableLosesToLeader'.split()
METRICS = [s+k for s in ['H','S'] for k in BASIC]+['observedBoth','bothTwoBeta','bothOneBeta','bestConstantBoth','bestBalanced','trueMissS']


def peak(lo,hi):
    keep = lo<hi
    l = np.sort(lo[keep])
    h = np.sort(hi[keep])
    count = np.arange(1,len(l)+1)-np.searchsorted(h,l,side='right')
    return count.max(initial=0)/len(lo)


def bounds(w,j,x,y,check):
    a,r,o = unpack(w)
    h = cond(w,x[:,:9])
    q = (h@r.T+x[:,9,None]*a).clip(min=0)
    z = q@o.T
    rivals = np.arange(10)!=y
    hit = z[:,y]>z[:,rivals].max(1)
    positive_miss = ((q[:,j]==0)&(x[:,9]>0)).mean()
    q[:,j] = 0
    zero = q@o.T
    margins = zero[:,y,None]-zero[:,rivals]
    slopes = o[y,j]-o[rivals,j]
    lower = np.max(-margins[:,slopes>0]/slopes[slopes>0],axis=1,initial=-np.inf)
    upper = np.min(-margins[:,slopes<0]/slopes[slopes<0],axis=1,initial=np.inf)
    ok = (margins[:,slopes==0]>0).all(1)&(upper>np.maximum(lower,0))
    closed = (margins>0).all(1)
    source = h[:,j]
    beta = -r[j,j]
    available = source>0
    origin = h@r[j]+x[:,9]*a[j]+beta*source
    lo = np.full(len(x),-np.inf)
    hi = np.full(len(x),np.inf)
    np.divide(origin-upper,source,where=available,out=lo)
    np.divide(origin-lower,source,where=available&~closed,out=hi)
    possible = np.where(available,ok,hit)
    hi[~possible] = -np.inf
    assert (ok|~hit).all() and (ok|~closed).all()
    np.testing.assert_array_equal((lo<beta)&(beta<hi),hit)
    np.testing.assert_array_equal(lo<hi,possible)
    if check:
        for v in (-20.,-.5,0.,.5,1.,1.5,4.,20.):
            u = r.copy()
            u[j,j] = -v
            values = (h@u.T+x[:,9,None]*a).clip(min=0)@o.T
            expected = values[:,y]>values[:,rivals].max(1)
            np.testing.assert_array_equal((lo<v)&(v<hi),expected)
    leader = x[:,:8].argmax(1)
    lost = zero[np.arange(len(x)),leader]>=zero[:,y]
    stats = [hit.mean(),closed.mean(),ok.mean(),possible.mean(),peak(lo,hi),
             (closed&~hit).mean(),(~closed&hit).mean(),(~available).mean(),
             (~available&~hit).mean(),(~possible&lost).mean()]
    return stats,hit,lo,hi,positive_miss


def model(w,j,p,check=False):
    u,h,l,r,_ = bounds(w,j,p.h,9,check)
    v,s,a,b,miss = bounds(w,j,p.s,8,check)
    left,right = np.maximum(l,a),np.minimum(r,b)
    return u+v+[(h&s).mean(),((l<r)&(a<b)).mean(),(left<right).mean(),peak(left,right),
                peak(np.r_[l,a],np.r_[r,b]),miss]


def evaluate(stage,arms,subset,p,small):
    tic = monotonic()
    with np.load(HERE/f'{stage}.npz') as z:
        selected = [arms.index(k) for k in subset]
        w = z['w'][:,selected]
        obs = z['scores'][:,selected]
    sites = np.load(HERE/'cut.npz')['sites'][:len(w),0]
    n = 2 if small else len(w)
    scores = np.array([[model(v,j,p,small) for v in ws] for j,ws in zip(sites[:n],w[:n])])
    for key,ref in [('Hobserved','accH'),('Sobserved','accS'),('observedBoth','joint')]:
        np.testing.assert_array_equal(scores[:,:,METRICS.index(key)],obs[:n,:,FID.index(ref)])
    for name in ('H','S'):
        trial = lambda k:scores[:,:,METRICS.index(name+k)]
        assert (trial('observed')<=trial('bestConstant')).all()
        assert (trial('bestConstant')<=trial('individualBeta')).all()
        assert (trial('individualBeta')<=trial('freeActivation')).all()
        np.testing.assert_array_equal(trial('forceZero')-trial('observed'),
                                      trial('recoveredByClosing')-trial('harmedByClosing'))
    print('ceiling',stage,n,digest(scores),'seconds',monotonic()-tic)
    return scores


def execute(small):
    from output import OUT
    p = Panel()
    print('S panel all nonpositive maxima',np.sum(p.s[:,9]<=0),'of',len(p.s))
    main = evaluate('active',ARMS,SUBSET,p,small)
    other = evaluate('output',OUT,OUT,p,small)
    for key in set(SUBSET)&set(OUT):
        np.testing.assert_array_equal(main[:len(other),SUBSET.index(key)],other[:,OUT.index(key)])
    if not small:
        np.savez_compressed(HERE/'ceiling.npz',main=main,output=other)


def show():
    from output import OUT
    from report import Draws,line,show
    z = np.load(HERE/'ceiling.npz')
    for label,names in [('main',SUBSET),('output',OUT)]:
        v = z[label]
        print('\nPost-primary exact self intervention ceilings. Label-aware oracles on fixed cases.',label,len(v))
        print('arm',' '.join(METRICS))
        for arm,row in zip(names,v.mean(0)):
            print(arm,show(row))
        boot = Draws(len(v))
        val = lambda k,t:v[:,names.index(k),METRICS.index(t)]
        for key in names:
            for t in ['HindividualBeta','HbestConstant','bestConstantBoth']:
                ref = 'observedBoth' if t=='bestConstantBoth' else 'Hobserved'
                d = val('N',ref)-val(key,t)
                test = .30 if label=='main' and key in ('A','V') and t=='HindividualBeta' else None
                line('ordinary minus '+key+' '+t,d.mean(),boot.means(d),test)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='report':
        show()
    else:
        assert mode in ('smoke','full')
        execute(mode=='smoke')
