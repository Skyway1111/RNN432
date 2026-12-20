"""Post-score. Which paired copy and which label bands explain the reversal?"""
from extend import expand
from score import measures,fmt,HERE,TMP
from experiment import DRAWS,NETS
import numpy as np
import sys

def table(z,tag):
    m=measures(z)
    names=list(z['names'])
    k=np.arange(2,10)
    n=k*(k-1)
    ids=[names.index(h) for h in ('base','RT','compact','sparse','opposite')]
    p,y0,y1,price=np.moveaxis(z['continuous'][:6],-1,0)
    e=p-.5*(y0+y1)
    ideal=(e.sum(1)**2-(e*e).sum(1))/(e.shape[1]*(e.shape[1]-1))
    print(tag,'paired j=0 only. Omission, n, continuous projection D², total/base ratios for base RT compact sparse opposite, then D² in same order')
    for i,label in enumerate(['all',*NETS]):
        mask=np.arange(6)!=i-1
        t,d=[a[:6][mask][:,ids].mean(0) for a in (m['total'],m['d'])]
        print(label,mask.sum(),fmt([ideal[mask].mean(),*(t/t[0]),*d]))
    print('s1 j=0 contribution to D² (continuous, base, RT, compact)',fmt([ideal[2]/ideal.sum(),*(m['d'][2,ids[:3]]/m['d'][:6,ids[:3]].sum(0))]))
    # Every copy stays in the primary endpoint. Keep two half estimates here.
    kpred=z['by_k'][2]*n[None,:,None]/240
    kphys=z['counts'][2]/(240*7*DRAWS)
    print('s1 by rule, independent half: D total; split by negative and positive U; X band; position k=2..9. Last five: grouped F intervals.')
    for j in ids[:3]:
        for t in range(2):
            dif=(kpred-kphys[t])*z['mass'][:,None,:]*z['q'][j,:,None,None]
            np.testing.assert_allclose(dif.sum(),m['D'][2,j,t],atol=1e-14)
            fmass=[dif[z['x'][:,0]==v].sum() for v in np.unique(z['x'][z['q'][j]>0,0])]
            print(names[j],t,fmt([dif.sum(),sum(fmass[:2]),sum(fmass[2:]),*dif.sum((0,1)),*dif.sum((0,2)),*fmass]))
    print('Projection error cancellation by copy: base -> RT -> compact. Total MSE, projection MSE, outer MSE, 2cross in 1e-6 units.')
    for b,name in enumerate(NETS):
        print(name,fmt([[1e6*m[k][b,j] for k in ('total','d','o','mix')] for j in ids[:3]]))

def main(root):
    with np.load(root/'measurements.npz') as z: hi=dict(z)
    lo=expand(root)
    table(hi,'.004')
    table(lo,'.002')
    a=measures(lo)
    with np.load(root/'lower.npz') as z:
        orig=measures(dict(z))
        idx=[list(lo['names']).index(n) for n in z['names']]
    for k in ['p','g','total','d','o','work']:
        np.testing.assert_allclose(a[k][:,idx],orig[k],atol=5e-14,rtol=0)
    print('Recovered lower union exactly preserves the original lower-subset rules to absolute tolerance 5e-14.')

if __name__=='__main__': main(TMP if len(sys.argv)>1 else HERE)
