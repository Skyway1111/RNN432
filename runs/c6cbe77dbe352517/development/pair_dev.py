"""Archive: redirect both roles, then transfer disagreements at fixed rank."""
import numpy as np
from scipy.special import ndtr, ndtri
from pilot import zoo
from phase import (K, ANGLE, F, Geometry, angle_matrix, delta, forward, idx, length,
                   matched, paired, permute_matrix, run_net, score_changes, shift, signed, target_shift, polar)


def dual(w,b,g):
    mx,s=np.argsort(-b[:,:K],axis=1).T[:2]
    q=g.read(forward(w,b[:,:K]))
    mats=[]
    for i in (mx,s):
        z=q.T@F[i]
        mats.append(z/np.linalg.norm(z))
    return polar(np.hstack(mats))


def cases(x,rng):
    m,s=np.argsort(-x[:,:K],axis=1).T[:2]
    i=np.arange(len(x))
    M,S=ndtr(x[i,m]),ndtr(x[i,s])
    xp=x.copy()
    mask=x[:,:K]<x[i,s,None]
    xp[:,:K]=np.where(mask,ndtri(S[:,None]*rng.random((len(x),K))),x[:,:K])
    low=ndtri(S[:,None]*rng.random((len(x),3)))
    high=M[:,None]*rng.random((len(x),3))
    high[i,rng.integers(0,3,len(x))]=rng.uniform(M,1)
    return xp,ndtri(high),low,m,s


def transfer(q,p,u):
    r=(q@u).reshape(len(q),-1,2)
    s=(p@u).reshape(len(p),-1,2)
    a=np.linalg.norm(r,axis=2,keepdims=True)
    b=np.linalg.norm(s,axis=2,keepdims=True)
    press=np.where(b>1e-14,s*(a/np.maximum(b,1e-14)),r)
    back=np.where(a>1e-14,r*(b/np.maximum(a,1e-14)),r)
    rev=(2*(press*r).sum(axis=2,keepdims=True)/(a*a).clip(min=1e-30))*r-press
    return [(z-r).reshape(len(q),-1)@u.T for z in (press,back,s,rev)]


def check(w,b,x,data,rng):
    xp,high,low,m,s=data
    y=np.argsort(-x,axis=1)[:,1]
    geo=Geometry(w,b)
    q,p=[geo.read(forward(w,t[:,:K])) for t in [x,xp]]
    v=dual(w,b,geo)
    act=lambda z,r=x[:,K:]:idx(forward(w,r,geo.write(z))@w[2].T)
    c=act(q)
    star=act(p)
    changed=c!=star
    error=star!=y
    out={}
    def stat(name,dx):
        pred=act(q+dx)
        hit=pred==star
        true=hit&changed
        out[name]=np.array([changed.mean(),hit[changed].mean(),hit[changed&error].mean(),
                            hit[changed&(c!=y)&error].mean(),hit[~changed].mean(),
                            2*true.sum()/(changed.sum()+(pred!=c).sum()),
                            np.linalg.norm(dx)/np.linalg.norm(p-q),
                            hit[changed&(star<K)].mean()])
    mat=angle_matrix(ANGLE)
    A=delta(q,v[:,:6],mat)
    B=delta(q,v[:,6:],mat.T)
    H,L=act(q,high),act(q,low)
    base=(H==m)&(L==s)
    good=((m-s)%K!=K-2)
    pm,ps=(m+1)%K,(s-1)%K
    for name,d in [('oppose',A+B),('same',A+delta(q,v[:,6:],mat)),('matchedA',matched(A,A+B)),
                   ('matchedB',matched(B,A+B)),('opposite',delta(q,v[:,:6],mat.T)+delta(q,v[:,6:],mat)),
                   ('base',0)]:
        a,b1=act(q+d,high),act(q+d,low)
        ok=(a==pm)&(b1==ps)
        out[name]=np.array([base.mean(), (a==pm).mean(),(b1==ps).mean(),ok.mean(),ok[good].mean(),ok[base].mean(),
                            (a==(m-1)%K).mean(),(b1==(s+1)%K).mean()])
    phases,amp,proj,rev=transfer(q,p,v)
    stat('phase',phases)
    stat('ampl',amp)
    stat('proj',proj)
    stat('rev',rev)
    stat('rest',p-q-proj)
    stat('short',matched(p-q,phases))
    stat('randomperm',transfer(q,p,v[:,rng.permutation(12)])[0])
    stat('randbas',transfer(q,p,v@np.linalg.qr(rng.normal(size=(12,12)))[0])[0])
    stat('random',transfer(q,p,np.linalg.qr(rng.normal(size=(16,12)))[0])[0])
    stat('first',transfer(q,p,geo.U)[0])
    stat('max',transfer(q,p,v[:,:6])[0])
    stat('second',transfer(q,p,v[:,6:])[0])
    return out


if __name__=="__main__":
    rng=np.random.default_rng(1879004)
    np.set_printoptions(linewidth=200,precision=3,suppress=True)
    x=rng.normal(size=(8192,10))
    b=rng.normal(size=(32768,10))
    data=cases(x,rng)
    for t in [1024,4096,16384,2**20]:
        stats=[check(zoo(s,t),b,x,data,rng) for s in range(5)]
        print(t,'native H L both joint_noCollision joint_native opposite_hi opposite_low')
        for name in stats[0]:
            if name=='phase':
                print('changed recall error wrong-wrong same F1 rmsRecall prefixRecall')
            print(f'{name:12s}',np.mean([s[name] for s in stats],axis=0))
