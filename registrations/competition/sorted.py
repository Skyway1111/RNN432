"""Independent conditional generator. An unordered tie pair has two possible orientations."""
import sys,hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtri,betaincinv
from az.panel import choices
from itertools import combinations,permutations
here=Path(__file__).parent
spec=[]
for h in range(2):
    cases=[]
    for c in range(10):
        for i,j in combinations([k for k in range(10) if k!=c],2):
            cases.append((tuple(sorted(((i-c)%10,(j-c)%10))),c,i,j))
    for _,c,i,j in sorted(cases):
        for a,b in [(i,j),(j,i)]:
            top=(a,b,c) if h else (c,a,b)
            spec.append((*top,*np.setdiff1d(np.arange(10),top)))
spec=np.array(spec)
for s in spec.reshape(2,720,10):assert sorted(map(tuple,s[:,:3]))==list(permutations(range(10),3))
assert (np.diff(spec[:,3:],axis=1)>0).all()
upper=np.arange(len(spec))>=720
n=np.arange(1440)

def make(g,size,point=None):
    if point is None:
        shape=(size,len(spec))
        t=g.beta(8,3,shape)
        tiny=g.exponential(1/3,shape)
        extra=g.exponential(size=shape)/(1+upper)
        u=g.uniform(size=(*shape,7))
    else:
        t=np.full((1,len(spec)),betaincinv(8,3,.5))
        tiny=point
        extra=np.log(2)/(1+upper)
        u=np.full((1,len(spec),7),.5)
    surv=(1-t)
    leader=-ndtri(surv*np.exp(-extra-2*tiny))
    second=-ndtri(surv*np.exp(-tiny-upper*extra))
    z=np.concatenate([np.stack([leader,second,ndtri(t)],2),ndtri(t[...,None]*u)],2)
    x=np.empty_like(z)
    x[:,n[:,None],spec]=z
    return x

def direct(w,x):
    a=w[:16];r=w[16:272].reshape(16,16)
    h=np.zeros((len(x),16))
    for col in x.T:
        h=np.maximum(h@r.T+col[:,None]*a,0)
    return h@w[272:].reshape(10,16).T

def anchor(w):
    W=np.array([0.,.07,.24,.67,1.5])
    margins=[]
    for z in [*W,np.log(2)/3]:
        score=direct(w,make(None,1,z)[0])
        s=score[n,spec[:,1]].copy()
        score[n,spec[:,1]]=-np.inf
        margins.append(s-score.max(1))
    vote=(margins.pop()>0)*1.
    success=np.exp(-3*W[-1])*(margins[-1]>0)
    for x,y,t,l in zip(margins,margins[1:],W,W[1:]):
        alpha=np.divide(x,x-y,out=np.zeros_like(y),where=x!=y).clip(0,1)
        mid=np.exp(-3*(t+alpha*(l-t)))
        success+=(np.exp(-3*t)-mid)*(x>0)+(mid-np.exp(-3*l))*(y>0)
    return np.stack([vote,success]).reshape(2,2,360,2).mean(-1)

def sample(g,ws,m):
    counts=np.zeros((2,len(ws),4,2,360),int)
    for half in range(2):
        for step in range(0,m,8):
            x=make(g,8)
            if step==0:np.testing.assert_array_equal(x.argsort(2)[:,:,-1:-4:-1],np.broadcast_to(spec[None,:,:3],(8,len(spec),3)))
            p,y=choices(ws,x.reshape(-1,10))
            np.testing.assert_array_equal(y,np.tile(spec[:,1],8))
            if step==0:
                for w,q in zip(ws,p):
                    np.testing.assert_array_equal(direct(w,x[0]).argmax(1),q[:1440])
            label=p.reshape(len(ws),8,len(spec))
            a,b,c=spec[:,:3].T
            test=np.stack([label==b,label==np.where(upper,a,c),label==np.where(upper,c,a),(label!=a)&(label!=b)&(label!=c)],axis=1)
            counts[half]+=test.reshape(len(ws),4,8,2,360,2).sum((2,5))
    assert (counts.sum(2)==2*m).all()
    return counts

if __name__=='__main__':
    file=here/'structure.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='20ead3d6e67e8fa093e70b800f22848c7694594267345305fe1ca074f8aa49a0'
    W=np.load(file)['w']
    if 'check' in sys.argv:
        print(anchor(W[0,0]).mean(2))
        print(sample(np.random.default_rng(5696999),W[0],8).shape)
    else:
        pred=np.stack([[anchor(w) for w in pair] for pair in W])
        for b,ws in enumerate(W):
            raw=sample(np.random.default_rng(5696000+b),ws,256)
            with (here/f'sorted-{b}.npz').open('xb') as f:np.savez_compressed(f,pred=pred[b],raw=raw)
            print(b,flush=True)
