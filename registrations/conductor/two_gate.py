"""Independent two-input threshold law and gauge-free measures of margin sharing."""
import sys
from pathlib import Path
import numpy as np
from az import zoo
from scipy.special import expit
from time import process_time
d=Path(__file__).parent/'549a93b/runs/5fe5d90c9384376f'

def status(w):
    a=w[:,:2];r=w[:,2:6].reshape(-1,2,2)
    e=w[:,8:]-w[:,6:8]
    p=a.argmax(1);n=1-p
    dual=(a[:,0]*a[:,1]<0)&(e[:,0]*e[:,1]<0)
    proper=(e*a<0).all(1)
    return dual, proper
def solve(w):
    a=w[:,:2];r=w[:,2:6].reshape(-1,2,2)
    e=w[:,8:]-w[:,6:8]
    p=a.argmax(1);n=1-p
    k=np.arange(len(w))
    rows=np.stack([p,n],axis=1)
    t=a[k[:,None],rows]
    z=-(e*a)[k[:,None],rows]
    v=-r[k[:,None,None],rows[:,:,None],rows[:,None,:]]*abs(t[:,None,:])/t[:,:,None]
    A,B=z.T
    lo,hi=v.transpose(1,0,2)
    cut=(A[:,None]*lo+B[:,None]*hi)/(A+B)[:,None]
    overlap=(hi>=lo)
    left=np.where(overlap,cut,hi)
    right=np.where(overlap,cut,lo)
    true=np.array([1.,-1.])
    f=lambda x:np.arctan(x)/(2*np.pi)
    tie=(f(right)-f(left)).sum(1)
    harm=((f(left)-f(true)).clip(min=0)+(f(true)-f(right)).clip(min=0)).sum(1)
    lam=(hi-lo)*((A*B)/(A+B))[:,None]
    return dict(lo=lo,hi=hi,margin=z,cut=cut,lambda0=lam,overlap=overlap,tie=tie,harm=harm,correct=1-tie-harm,
                first=1-harm-(f(np.clip(true,left,right))-f(left)).sum(1))

def weights(s,t):return np.concatenate([v.ravel() for v in zoo.checkpoint(s,t,(2,2))])
def demo():
    for s in range(5):
        print('zoo',s)
        for power in range(20,31):
            a=weights(s,2**power)[None]
            if not all(x[0] for x in status(a)): continue
            q=solve(a)
            print(power,*[k+'='+str(v[0].round(4)) for k,v in q.items() if k not in ('overlap','correct','first')])
def overview():
    for kind in ['train','rep']:
        for g in 'UNLV':
            w=np.load(d/f'{kind}{g}.npz')['snaps']
            rg=np.load(d/f'pred{g}.npz')['snaps'][:len(w),-1,:4]
            y=(status(rg.reshape(-1,10))[0].reshape(-1,4)*[1,-1,-1,1]).sum(1)/2
            print(kind,g,len(w),w.shape,'Y fore similar signs nonzero',np.count_nonzero(y))
            for u in [8,9,10,11,12]:
                if u>=w.shape[1]:continue
                e=w[:,u,-1,:]
                dual,proper=status(e)
                p=dual&proper
                z=solve(e[p])
                overlap=z['overlap']
                print(u,('dual %.3f aligned %.3f both %.3f any %.3f median lambda %.3f mean tie %.5g harm %.5g')%(dual.mean(),proper.mean(),overlap.all(1).mean(),overlap.any(1).mean(),np.median(z['lambda0']),z['tie'].mean(),z['harm'].mean()))
if __name__=='__main__':
    demo();overview()
