"""Split the exact hidden-permutation symmetry into five independent block swaps."""
from pathlib import Path
import numpy as np
import sys
from time import process_time
from functools import cache
from scipy.special import ndtr
from az import field, impulse, response
from experiments import gate_memory
modes='AICDO'
base=Path(__file__).resolve().parents[1]
out=base/'permute'
def read(s,t):
    root=base/'native'/f'prefix_{s}_16_10.npz'
    return np.load(root)['states'][(512,1024,2048,4096,8192,16384).index(t)].astype(float)
def relabel(pair):
    p=np.arange(16);p[pair]=p[pair][::-1]
    return np.concatenate([p,(16+16*p[:,None]+p).ravel(),(272+16*np.arange(10)[:,None]+p).ravel()])
def parts(pair):
    h=np.isin(np.arange(16),pair).astype(np.int64)
    R=h[:,None]+2*h
    return np.r_[np.zeros(16,int),R.ravel(),np.full(160,4)]
def trans(s,pair,g):
    p=relabel(pair)
    mask=(g>>parts(pair))&1
    return np.where(mask,s[...,p],s)
def factor(p,q):
    a=p[:16]
    u=np.ones(16)
    u[q]=abs(a[q[::-1]]/a[q])
    return field.pack([u,u[:,None]/u,np.ones((10,16))/u])
def readouts(p,X):
    a,r,o=w=field.unpack(p,16,10)
    h=field.states(w,X)[0]
    T=-(h[:-1]@r.T)/np.where(a,a,1)
    v=ndtr(-T)
    mean=np.exp(-T*T/2)/np.sqrt(2*np.pi)-T*v
    avg=lambda x:x.mean((0,1))
    actual=(np.maximum.accumulate(np.pad(X.clip(0),((0,0),(1,0))),1)[:,:-1]).T
    inc=np.maximum(X.T-actual,0)[:,:,None]
    L=avg(v)/avg((v-T*mean).clip(0)).clip(1e-14)
    predicted=impulse.pulse(w)[0]
    score=np.stack([L,-avg((h[1:]/np.where(a,a,1)-inc)**2),-np.mean((predicted-1)**2,1),
                    (o[:-1].mean(0)-o[-1])*a,a,-r.diagonal(),-avg(abs(v-ndtr(-actual[...,None])))])
    return np.where(a>0,score,-np.inf)
def design(pair):
    p=relabel(pair)
    g=parts(pair)
    mask=np.arange(32)[:,None]>>g&1
    m=np.where(mask,p,np.arange(432))
    assert np.array_equal(m[::-1],m[:,p])
    assert np.array_equal(np.take_along_axis(m,m,axis=1),np.broadcast_to(np.arange(432),m.shape))
    return m
def orientation(scores,pair):
    j=scores.argmax(-1)
    return (j==pair[0]).astype(float)-(j==pair[1])
def coordinates(arms):
    return 1.-2.*((np.asarray(arms)[:,None]>>np.arange(5))&1)
def basis():
    bits=coordinates(np.arange(32))
    return np.stack([bits[:,(k>>np.arange(5)&1).astype(bool)].prod(1) for k in range(32)],1)
def cube(d):
    v=np.einsum('...ik,ij->...jk',d,basis())/32
    print('moves for A,I,C,D,O | each factor single swaps, coefficients, fraction singleton, triple, five')
    q=np.array([1,2,4,8,16])
    single=v[:,q]
    power=(v**2).sum((0,1))
    for k,tag in enumerate(['lev','increment','pulse','veto','input','self','prob']):
        print(tag,'N',round(d[:,0,k].mean(),3),'single',d[:,q,k].mean(0).round(3),'mean coef',single[:,:,k].mean(0).round(3),
              'power',np.round([((v[:,[j for j in range(32) if j.bit_count()==b],k])**2).sum()/power[k] for b in (1,3,5)],4))
def choose(s,x):
    score=readouts(s[0],x)
    q=np.argsort(-score[0],kind='stable')[:2]
    return q
def quick():
    x=gate_memory.gaussian(884800,512)
    tick=process_time()
    for t in (512,1024,2048,4096,8192,16384):
        allscores=[]
        for i in range(12):
            state=read(865000+i,t)
            q=choose(state,x)
            m=design(q)
            v=state[0,m]
            r=np.stack([readouts(p,x) for p in v[:16]])
            full=np.concatenate([r,r[::-1,:,relabel(q)[:16]]])
            np.testing.assert_allclose(full[-2],readouts(v[-2],x),atol=1e-9)
            allscores.append(orientation(full,q))
        print('age',t,process_time()-tick)
        cube(np.stack(allscores))
if __name__=='__main__':quick()
