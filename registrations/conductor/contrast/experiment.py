"""A locked test of whether a single sender edit alters decisions on fresh learners."""
from pathlib import Path
import sys, os
from hashlib import sha256
from functools import lru_cache
from time import process_time
import numpy as np
from az import panel
from az.field import pack
from az.model import load
import panels,flow,predict,refine

ROOT=Path(__file__).resolve().parent
BUDGETS=900000*2**np.arange(9)
HIGH=np.r_[0,1,5,9:15]
METHODS=('flow','refined','mid','lattice','fixed','nowatch','rotated','other_flow','other_rank')
F=np.array([.001,.01,.1])
N=192
PER=1<<20

def jobs(w,i):
    # 0 clean. 1:5 and 5:9 the same directions. 9:15 and 15:21 alternating + and −.
    a,R,O=panels.unpack(w)
    u=[np.maximum(0,a)]
    for _ in range(8):
        u.append(np.maximum(0,R@u[-1]))
    U=np.array(u)
    good=np.nonzero(a>0)[0]
    c,j,l=-1,-1,-1
    score=np.zeros(16)
    distance=np.inf
    if len(good):
        distance0=((-(U@R[good].T)/a[good]-1)**2).mean(0)
        c=good[np.argmin(distance0)]
        distance=np.sqrt(distance0.min())
        score=((U[1:]*R[c])**2).mean(0)
        cand=np.flatnonzero(np.arange(16)!=c)
        order=cand[np.argsort(-score[cand],kind='stable')]
        j=order[0]
        bottom=order[(len(order)+1)//2:]
        l=bottom[np.argmin(abs(abs(R[c,bottom])-abs(R[c,j])))]
    y=np.tile(w,(21,1)).astype(float)
    z=np.random.default_rng([3410000,i]).standard_normal((4,432))
    y[1:5]+=.002*z
    y[5:9]+=.004*z
    valid=c>=0 and score[j]>0 and R[c,j]!=0
    if valid:
        edit=np.repeat(F,2)*np.tile([1,-1],3)*R[c,j]
        for k,s in enumerate((j,l)):
            y[9+6*k:15+6*k,16+16*c+s]+=edit
    meta=np.r_[c,j,l,float(valid),distance,a[c],R[c,j],R[c,l],score[j],score[l],
        U[:,j].mean(),U[:,l].mean(),score.sum(),np.linalg.norm(R[c]),np.linalg.norm(O[:,c]),
        (R[c]*U[1:]).mean(0)[[j,l]],U[1:].std(0)[[j,l]],a[j],a[l]]
    return y,meta

def get():
    with np.load(ROOT/'ordinary.npz') as z:
        np.testing.assert_array_equal(z['init'],np.arange(2160000,2160000+N))
        return z['W'].astype(float)

def points(w,r):
    x,q,cost=r
    n=(len(x)+31)//32*32
    z=np.zeros((n,10));z[:len(x)]=x
    y,k=panel.choices(w,z)
    np.testing.assert_array_equal(k[:len(q)],q)
    return np.mean(y[...,:len(q)]==q,axis=-1),cost

@lru_cache(12)
def grid(k):
    f,r=predict.placements(k)
    return (f,r),predict.midpoint(f) if k<6 else None,predict.qmc(int(BUDGETS[k]))

def block(w,k):
    B=int(BUDGETS[k])
    g,mid,qmc=grid(k)
    r=np.full((len(w),len(METHODS),2),np.nan)
    def score(i,v,c):
        r[:,i,0]=v;r[:,i,1]=c
        assert np.all((v>=0)&(v<=1.0000001)) and np.all((c>0)&(c<=B))
    def fan(i,layout,mode):
        v,c,t=flow.eval_set(w,*layout,B,mode)
        predict.enforce(c,len(layout[0]),B)
        score(i,v,c[:,0])
    def exact(seed):
        return np.array([refine.solve(panels.unpack(u),B,seed)[:2] for u in w]).T
    fan(0,g,flow.PRIMARY)
    score(1,*exact(refine.LAYOUT))
    score(3,*points(w,qmc))
    if k<6:
        score(2,*points(w,mid))
        fan(4,g,flow.PRIMARY|flow.FIXED)
        fan(5,g,flow.STREAM|flow.SKIP_WATCH)
        fan(6,rotated(k,3410100),flow.PRIMARY)
        fan(7,rotated(k,3410101),flow.PRIMARY)
        score(8,*exact(3410102))
    return r

@lru_cache(12)
def rotated(k,seed):
    return flow.layout(2<<k,seed=seed)

def forecast(w,i):
    x,meta=jobs(w,i)
    y=np.full((21,9,len(METHODS),2),np.nan)
    for k in range(9):
        if k>=6:y[HIGH,k]=block(x[HIGH],k)
        else:y[:,k]=block(x,k)
    return {'weights':x,'meta':meta,'pred':y,'i':i}

def save(name,**data):
    tmp=ROOT/(name+'.part.npz')
    np.savez(tmp,**data)
    tmp.replace(ROOT/(name+'.npz'))

def hits(x,n,stream):
    rng=np.random.default_rng(stream)
    counts=np.zeros((len(x),5),np.int64)
    for st in range(0,n,16384):
        m=min(16384,n-st)
        v=rng.standard_normal((m,10))
        ans,q=panel.choices(x,v)
        correct=(ans==q)
        counts[:,0]+=correct.sum(1)
        counts[:,1]+=(correct&~correct[0]).sum(1)
        counts[:,2]+=(~correct&correct[0]).sum(1)
        counts[:,3]+=(ans!=ans[0]).sum(1)
        # For paired sender vs placebo sign-change variance retain disagreement of correct indicators.
        counts[9:15,4]+=(correct[9:15]!=correct[15:21]).sum(1)
    np.testing.assert_array_equal(counts[:,0]-counts[0,0],counts[:,1]-counts[:,2])
    return counts

def baseline(x,i):
    rng=np.random.default_rng([3410003,i])
    n=int(BUDGETS[-1]//2880)
    z=rng.standard_normal((n,10))
    y,q=panel.choices(x,z)
    c=(y==q)
    costs=np.nan_to_num(np.load(ROOT/f'f{i}.npz')['pred'][...,1],nan=2880).astype(int)//2880
    assert costs.min()>0
    return np.cumsum(c,axis=1)[:,BUDGETS//2880-1],np.cumsum(c,axis=1)[np.arange(len(c))[:,None,None],costs-1]

def seal(prefix='f'):
    h=sha256()
    for i in range(N):
        raw=(ROOT/f'{prefix}{i}.npz').read_bytes()
        h.update(raw)
    return h.hexdigest()

def run(mode,offset=0,stride=1):
    start=process_time()
    if mode=='smoke':
        w=np.asarray(pack(load('example')),float)
        q=forecast(w,999)
        x=q['weights']
        print(q['meta'],q['pred'][0,:,0:4,0].round(6),process_time()-start,flush=True)
        y=hits(x,1<<17,[3410001,999,0])
        print(y[:2],y[9:16],process_time()-start,flush=True)
        v=np.random.default_rng(3410450).standard_normal((512,10))
        out,second=panel.choices(x,v)
        np.testing.assert_array_equal(np.array([panels.direct(z,v.T).argmax(1) for z in x]),out)
        np.testing.assert_array_equal(np.argsort(-v,axis=1)[:,1],second)
        for k in range(6):
            b,c=predict.point_rule(x,grid(k)[1])
            np.testing.assert_array_equal(q['pred'][:,k,2,0],b)
        print('smoke passed',process_time()-start,flush=True)
        return
    if mode=='seal':
        print(seal());return
    assert mode in ('f','t')
    w=get()
    if mode=='t':assert (ROOT/'lock').read_text().strip()==seal()
    for i in range(offset,N,stride):
        if (ROOT/f'{mode}{i}.npz').exists():continue
        if mode=='f':
            v=forecast(w[i],i)
        else:
            x=jobs(w[i],i)[0]
            np.testing.assert_array_equal(x,np.load(ROOT/f'f{i}.npz')['weights'])
            ref=np.stack([hits(x,PER//2,[3410001,i,h]) for h in (0,1)])
            full,spent=baseline(x,i)
            v=dict(reference=ref,full=full,spent=spent,i=i)
        save(f'{mode}{i}',**v)
        print(mode,i,'CPU',round(process_time()-start,3),flush=True)
    print('done',mode,process_time()-start)

if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
