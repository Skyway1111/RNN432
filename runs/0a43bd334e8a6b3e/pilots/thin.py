"""Explore selection of one conditional calculation per placement."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtri,ndtr,betaincinv
from center import solve,TMP
from explore import dev
from balance import roles,exposure
from grid import positions

def bank(t, seed, method=0,block=0):
    rng=np.random.default_rng(seed)
    idx=positions(block)
    h=len(idx)
    i,j,k=idx.T
    n=h*t
    r=np.arange(n)
    u=np.stack([(rng.permutation(n)+.5)/n for _ in range(9)])
    idx=np.tile(idx,(t,1))
    a,b,c=idx.T
    F=betaincinv(7,4,u[0])
    H=ndtr(4.5)
    power=1.35
    mass=np.where(c<6,2.,1.)/120
    if method in [0,4,5,6]:
        d=1-np.sqrt(1-u[1]**power)
        beta=1-(1-d)*u[2]
        alpha=beta-d
    elif method==1:
        beta=np.sqrt(u[2])
        alpha=beta*(1-u[1]**power)
    elif method==2:
        power=1.
        beta=np.sqrt(u[2])
        alpha=beta*(1-u[1])
    elif method==3:
        d=1-np.sqrt(1-u[1]**power)
        beta=1-(1-d)*u[2]
        alpha=beta-d
        flip=rng.integers(0,2,n)
        idx[:,0],idx[:,1]=np.where(flip,b,a),np.where(flip,a,b)
    if method>=4:
        low=np.minimum(a,b)
        high=np.maximum(a,b)
        flip=(low+high+c+block)%2==0
        if method==5:flip=rng.integers(0,2,n).astype(bool)
        if method==6:
            flip=(low+high+(c+1)//2+block)%2==0
        idx[:,0],idx[:,1]=np.where(flip,high,low),np.where(flip,low,high)
    mass*=power*u[1]**(power-1)
    pos=np.ones((n,10),bool)
    pos[r[:,None],idx]=False
    slot=rng.permuted(np.flatnonzero(pos).reshape(-1,7)%10,axis=1)
    x=np.empty((n,10))
    x[r[:,None],idx]=1-(1-F[:,None])*np.c_[alpha,beta,np.ones(n)]
    x[r,slot[:,0]]=F
    x[r[:,None],slot[:,1:]]=F[:,None]*np.cumprod(u[3:].T**(1/np.arange(6,0,-1)),axis=1)
    tab=np.column_stack([ndtri(H*x),idx,np.zeros((n,3)),H*(1-F),np.full(n,4.5),np.tile(mass[:,None],(1,4))])
    return tab.reshape(t,h,22)

def acquire(t,seed,method,directions,block=0):
    w=dev(directions,2420700)
    tab=bank(t,seed,method,block)
    h=stems(t,seed,method,directions,block)
    all_q,all_c=[],[]
    for x in np.array_split(tab.reshape(-1,22),max(1,t//4)):
        z,d,_=solve(w,x,name='dense',detail=True)
        assert (z[...,2]==len(x)).all()
        a=d[...,:3].sum(-1).transpose(3,0,1,2).copy().astype('f')
        all_q.append(a)
        all_c.append(d[...,3].reshape(-1,len(x)).mean(0))
    Y=np.concatenate(all_q)
    C=np.concatenate(all_c)
    np.savez(h,tab=tab,Y=Y.reshape(*tab.shape[:2],6,2,directions),C=C.reshape(t,-1))
    print('acquired',h.name,Y.shape,Y.mean(0).mean((0,2)),flush=True)

def stems(t,seed,method,directions,block):
    return TMP/f'thin-{t}-{seed}-{method}-{directions}-{block}.npz'

def subset(t=96,seed=2423000,method=0,directions=112,block=0):
    path=stems(t,seed,method,directions,block)
    if not path.exists():acquire(t,seed,method,directions,block)
    z=np.load(path)
    tab,Y,C=z['tab'],z['Y'],z['C']
    w=tab[:,:,-1]
    p=(Y*w[...,None,None,None]).sum((0,1))/w.sum()
    a=(Y-p)/np.sqrt(p*(1-p))
    return tab,w,C,p,a

def moments(tab):
    t,n,_=tab.shape
    flat=tab.reshape(-1,22)
    a,b,size,M,Q,T=roles(flat)
    upper,lower=exposure(a,b,4.)
    terms=[]
    def add(group,f,n,mu,ss):
        h=np.zeros((len(f),n))
        np.add.at(h,(np.arange(len(f))[:,None],group),f)
        h-=mu/n
        terms.append(h*ss)
    add(Q,size,10,1,.40)
    add(M,size,10,1,.25)
    add(M*10+Q,size,100,1,.15)
    add(Q*10+T,size,100,1,.07)
    add(M*10+Q,upper,100,.2,.4)
    add(Q*10+T,lower,100,.2,.50)
    energy=((flat[:,:10]>0).sum(-1))
    g=(flat[:,10].astype(int),flat[:,11].astype(int))
    r=np.arange(len(g[0]))
    A,B,U=flat[r,g[0]],flat[r,g[1]],flat[r,flat[:,12].astype(int)]
    for val in (A,B,U,A-B,a,b,a/b,energy):
        terms.append(.15*np.eye(6)[np.digitize(val,np.quantile(val,np.arange(1,6)/6))])
    features=np.column_stack(terms)
    features-=(features*flat[:,-1,None]).sum(0)/flat[:,-1].sum()
    return features.reshape(t,n,-1)

def pick(v,seed=2423800,passes=8,start=None):
    # rows by candidates by features
    n,t,k=v.shape
    rng=np.random.default_rng(seed)
    s=rng.integers(0,t,n) if start is None else start.copy()
    idx=np.arange(n)
    v=np.ascontiguousarray(v,np.float32)
    row2=np.einsum('ijk,ijk->ij',v,v)
    d=v[idx,s].sum(0)
    for _ in range(passes):
        for a in rng.permutation(n):
            d-=v[a,s[a]]
            s[a]=np.argmin(row2[a]+v[a]@(2*d))
            d+=v[a,s[a]]
    return s

def test(t,method,directions):
    tab,w,C,p,a=subset(t,2423000,method,directions)
    f=moments(tab)
    t,h=w.shape
    idx=np.arange(h)
    test=np.arange(directions)>=directions*2//3
    train=~test
    for name,amp,off in [('raw',0,0),('x',1,0),('x1',.5,1),('x2',1,1),('x3',2,1),
            ('x4',.5,.25),('x5',.5,4),('input',1,None)]:
        cost=[]
        scores=[]
        fit=[]
        for ignore in range(6):
            models=(np.arange(6)!=ignore)
            y=a[:,:,models,:,:][:,:,:,:,train]
            y=y-y.mean(-1,keepdims=True)+((off or 0)*y.mean(-1,keepdims=True))
            y=y.reshape(t,h,-1)
            y=y/np.sqrt(y.shape[-1])
            if off is None:y[:]=0
            mat=np.concatenate((y,f*amp),axis=-1)
            mat=mat*w[:,:,None]*h
            for b in range(6):
                v=mat.transpose(1,0,2)
                s=pick(v,2423900+b,passes=8)
                ww=w[s,idx]
                norm=ww.sum()
                y0=np.einsum('r,rabc->abc',ww/norm,a[s,idx])
                scores.append(np.mean(y0[ignore][:,test]**2,axis=1)*312)
                fit.append([np.mean(y0[models][:,:,test]**2)*312,np.mean(y0[models][:,:,train]**2)*312])
                cost.append(C[s,idx].sum()+h*720+2048)
        print(method,name,np.mean(scores,axis=0).round(4),'noise/fit',np.round(np.mean(fit,0),4),'cost',int(np.mean(cost)),flush=True)

if __name__=='__main__':
    test(*map(int,sys.argv[1:]))
