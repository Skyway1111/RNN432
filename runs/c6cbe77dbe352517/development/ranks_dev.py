"""Exploratory archive comparison of two copies of each lag."""
import numpy as np
from pilot import zoo
from phase import (K, Geometry, F, WAVE, angle_matrix, delta, forward, idx, length,
                   matched, paired, permute_matrix, run_net, score_changes, shift, signed, target_shift, polar)


def candidates(w,b,geo):
    h = forward(w,b[:,:K])
    q = geo.read(h)
    order = np.argsort(-b[:,:K],axis=1)
    M,S,T = [np.eye(K)[i] for i in order.T[:3]]
    X = b[:,:K]
    def B(Y):
        return q.T @ Y @ F / len(X)
    X2 = X**2
    mx = X.max(axis=1)[:,None]
    sn = np.sort(X,axis=1)[:,-2,None]
    sm = sn* S
    yield "orig", geo.U
    for name, l, r in [('mx-q',M,S), ('mx-X',M,X),('mxm-X',M*mx,X),('mx-Xnt',M,X*(1-M)), ('x-max',X,M),('x-rank2',X,S),('x2',X,X2),('pos',X,np.maximum(X,0)),('top2',X,M+S),('trunc',X,np.maximum(X-np.maximum(sn-.3,0),0)), ('mxm-sm',mx*M,sm),('gap',M*(mx-sn),X)]:
        L,R = B(l),B(r)
        P = polar(L)
        Q = polar(R-P@(P.T@R))
        joint = np.column_stack([L/np.linalg.norm(L),R/np.linalg.norm(R)])
        if name in ('mx-q','mx-X','mxm-X','mx-Xnt','mxm-sm','gap'):
            yield name+'P',polar(joint)
        yield name,np.column_stack([P,Q])


def rank_pilot(w,x,b):
    geo=Geometry(w,b)
    q=geo.read(forward(w,x[:,:K]))
    a = np.argsort(-x,axis=1)
    y=a[:,1]
    c=run_net(w,x)
    masks=np.stack([np.ones(len(x),bool),(a[:,0]>=K)&(y<K),(a[:,0]<K)&(y<K),(y>=K)])
    units=dict(candidates(w,b,geo))
    out={}
    for d in (1,-1):
        perm=target_shift(d)
        mat=permute_matrix(perm)
        xp=shift(x,perm)
        yp=np.argsort(-xp,axis=1)[:,1]
        star=run_net(w,xp)
        pp=np.r_[perm,np.arange(K,10)][c]
        changed=star!=c
        def stat(pred):
            hit=star==pred
            return np.array([hit[changed].mean(),hit[changed&(star!=yp)].mean(),hit[changed&(star!=pp)].mean(),(yp==pred).mean(),hit[masks[1]&changed].mean(), hit[masks[2]&changed].mean(),hit[masks[3]].mean(),hit.mean()])
        def add(k,val):
            out[k]=out.get(k,0)+.5*val
        add("copy",stat(pp))
        for name,U in units.items():
            def go(dx):
                h=geo.write(q+dx)
                return stat(idx(forward(w,x[:,K:],h)@w[2].T))
            dx=delta(q,U[:,:6],mat)
            if U.shape[1]==6:
                add(name,go(dx))
            else:
                dy=delta(q,U[:,6:],mat)
                aa=go(dx)
                bb=go(dy)
                ab=go(dx+dy)
                add(name,np.r_[ab,aa[[4,5]],bb[[4,5]],aa[4]-bb[4]-aa[5]+bb[5]])
    return out


if __name__=="__main__":
    rng=np.random.default_rng(1879003)
    np.set_printoptions(linewidth=200,precision=3,suppress=True)
    x=rng.normal(size=(4096,10))
    b=rng.normal(size=(32768,10))
    for t in [1024,4096,16384,2**20]:
        stats=[rank_pilot(zoo(s,t),x,b) for s in range(5)]
        print(t,'recall error difficult acc H L suffix all | A:H L B:H L interaction')
        for name in stats[0]:
            print(f'{name:12s}',np.mean([s[name] for s in stats],axis=0))
