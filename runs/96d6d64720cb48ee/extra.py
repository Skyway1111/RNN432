"""Price, matched order information, and errors in the law of the last drive."""
from score import load,fmt,intervals,avg,law,within,risk
from panel import H,C,J
from detail import Q,M
from controls import BUDGETS,FIXED
from law import D,BASE
import numpy as np


def analyze(d,s):
    pi=law(d)
    y=np.moveaxis((d['count'][:,:,:,1].astype(float)*pi[:,:,None]).sum(-1)/H,2,0)
    x=y.mean(-1)
    p={key:(d['p1'+key]*pi).sum(-1) for key in BUDGETS}
    print('Costs nominal dense 2880; direct shifted net 4147; shifted net with exact last sweep 18000 per history')
    print('key base; nominal iid MSE, MSE proposed and ratio vs nominal iid, shifted direct, last sweep, ratio vs direct and sweep, draws')
    var=x.mean(0)-x[0]*x[1]
    for i,key in enumerate(BUDGETS):
        price=d['c1'+key]
        nominal=var/np.floor(price/2880)
        a=risk(p[key].mean(-1),x)
        b=risk(s['direct'][...,i],x)
        l=risk(s['live'][...,i],x)
        for j,name in enumerate((*BASE,'pooled')):
            r=slice(None) if name=='pooled' else j
            print(key,name,fmt(nominal[r].mean(),a[r].mean(),a[r].mean()/nominal[r].mean(),b[r].mean(),l[r].mean(),
                               a[r].mean()/b[r].mean(),a[r].mean()/l[r].mean(),
                               s['n_direct'][r,...,i].mean(),s['n_live'][r,...,i].mean()))
        print('descriptive 95% paired ratio vs direct',intervals(avg(a),avg(b)),'sweep',intervals(avg(a),avg(l)))
    for i,n in enumerate(FIXED):
        e=risk(s['direct'][...,len(BUDGETS)+i],x)
        print('shifted direct n,MSE,ratio to nominal at same draws',n,fmt(e.mean(),e.mean()*n/var.mean()))
    print('Order: average half-squared change for independent lower redraw and holding sorted values plus first k lower identities')
    v=s['order']
    print('V, k=0,1,2,3',fmt(*v.mean((0,1,2))))
    for j in range(4):
        print('fraction V missing at k',j,intervals(avg(v[...,j+1]),avg(v[...,0])))
    q=within(0,y)
    print('Q predicted conditional variation over total lower V true',intervals(avg(q),avg(v[...,0])))
    for key in ('six','two'):
        print('Q contribution after prediction error',key,intervals(avg(q-within(p[key],y)),avg(v[...,0])))
    for k in range(4):
        w=s['witness'][:,:,k]
        i,j=np.unravel_index(abs(w[...,2]-w[...,3]).argmax(),w.shape[:2])
        print('max witness k,b,j,ctx,row,f0,f1,prefixes',k,i,j,*[f'{a:.15g}' for a in w[i,j]])
    print('Two-slot estimates, only first',Q,'contexts/direction, 3x2 lower-order nodes vs 3')
    n=d['exposure'][:,:,:,:Q]
    print('Q2 per-half sample count range',n.min(),n.max())
    assert n.min()>0
    rate=d['second'][:,:,:,:Q].astype(float)/n[...,None,:,None]
    t=np.moveaxis((rate*pi[:,:,None,:Q,:,None,:]).sum(-1),2,0)
    print('shapes truth',t.shape,'Q2 variation',within(0,t).mean())
    for key in ['two','six']:
        f=(s[key]*pi[:,:,:Q,:,None,:]).sum(-1)
        a=p[key][:,:,:Q,:,None]
        e0=risk(a,t);e1=risk(f,t)
        print(key,'price M',s[key+'cost'].mean()*1e-6,'Q only, Q2 MSE',fmt(e0.mean(),e1.mean()),
              'ratio',intervals(avg(e1),avg(e0)))
        print('within Q2 residual',intervals(avg(within(f,t)),avg(within(0,t))))
        print('context MSE at Q vs Q2',fmt(risk(a.mean((-1,-2)),x[...,:Q]).mean(),risk(f.mean((-1,-2)),x[...,:Q]).mean()))
    print('Postforecast diagnostics on first',M,'contexts/direction. Same grid and true untruncated outer law')
    z=np.moveaxis(s['law'],(2,3),(0,1))
    np.testing.assert_allclose(z[0,0],p['six'][:,:,:M],atol=6e-8,rtol=0)
    truth=y[...,:M,:]
    grid=z[:,1]
    print('name MSE vs G, MSE vs truth Y (slot then averaged), mean hit error vs G')
    for i,name in enumerate(['six','G','oracle_both','oracle_mean','oracle_cov','cov_half','cov_zero']):
        a=z[:,i]
        print(name,fmt(*[((a-b)[0]*(a-b)[1]).mean() for b in (grid,truth)],
                         *[((a-b).mean(-1)[0]*(a-b).mean(-1)[1]).mean() for b in (grid,truth)],(a-grid).mean()))
    d1=z[:,0]-grid;d2=grid-truth
    print('Decomposition D², O², 2 DO, total per Q and pooled over Q')
    for i in [0,1]:
        a,b=(d1,d2) if i==0 else (d1.mean(-1),d2.mean(-1))
        print(fmt((a[0]*a[1]).mean(),(b[0]*b[1]).mean(),(a[0]*b[1]+a[1]*b[0]).mean(),
                  ((a[0]+b[0])*(a[1]+b[1])).mean()))
    for name,i in [('oracle_both',2),('oracle_mean',3),('oracle_cov',4),('cov_half',5),('cov_zero',6)]:
        a=z[:,i]-grid
        print('ratio slot MSE vs six, matched grid',name,intervals(avg(a[0]*a[1]),avg(d1[0]*d1[1])))


if __name__=='__main__':
    with np.load(D/'extra.npz') as s:analyze(load(),s)
