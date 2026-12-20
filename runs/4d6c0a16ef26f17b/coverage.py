"""Gaussian mass of simultaneous sign recovery in two steps, conditioning only on h8."""
import sys
from time import process_time
import numpy as np
from scipy.special import ndtr,owens_t
from scipy.integrate import quad
from design import D,TMP,F64,INT,FLAGS,kernel,unpack,drives,two,digest
from blind import locked

NAMES=('min/static','min/moving','pack6/moving','exact/moving')
R=512


def primitive(h,c,m):
    # P(X<h, Z-mX<c). Correlation after normalization is -m/hypot(1,m).
    k=c/np.hypot(1,m)
    y=np.zeros_like(h)
    top=h==np.inf
    y[top]=ndtr(k[top])
    zero=(h==0)|(c==0)
    q=zero & np.isfinite(h)
    z=h[q]+k[q]
    y[q]=.5*ndtr(z)-owens_t(z,m[q])
    q=np.isfinite(h)&~zero
    u,v,s,b=h[q],k[q],m[q],c[q]
    y[q]=(.5*(ndtr(u)+ndtr(v))-owens_t(u,b/u+s)-owens_t(v,u*(1+s*s)/b+s)
          -.5*((u<0)!=(v<0)))
    return y


def check(edges,mass):
    worst=0.
    for (row,sign,l,h,c,m),v in zip(edges,mass):
        l=max(l,-10.); h=min(h,10.)
        if l>=h: actual=0.
        else:
            pts=[(u-c)/m for u in (-8,-2,0,2,8) if m and l<(u-c)/m<h]
            actual=quad(lambda x:np.exp(-x*x*.5)*ndtr(c+m*x),l,h,points=pts,
                        epsabs=2.e-13,epsrel=2.e-13,limit=64)[0]/np.sqrt(2*np.pi)
        worst=max(worst,abs(actual-v))
    assert worst<1.e-10,worst
    return worst


def region(w,b,mode,quadrature=False):
    n=len(b)
    edges=np.empty((n*17*2*17,6))
    stat=np.zeros((n,4))
    fn=kernel(D/'coverage.cpp','project2',(INT,INT,F64,F64,F64,F64),*FLAGS,result=INT)
    count=fn(n,mode,w,b,edges,stat)
    np.testing.assert_allclose(stat[:,0]+stat[:,2],1.,atol=2.e-14,rtol=0)
    edges=edges[:count]
    row,sign,l,h,c,m=edges.T
    val=primitive(h,c,m)-primitive(l,c,m)
    if quadrature:
        err=check(edges,val)
        print('mode',mode,'quadrature',len(edges),'worst',err)
    good=stat[:,1]+np.bincount(row.astype(int),sign*val,minlength=n)
    total=1-good
    assert np.isfinite(total).all() and np.all(total<=1+1e-11) and np.all(total>=stat[:,0]-1e-11)
    return np.stack((stat[:,0],total,stat[:,3],np.bincount(row.astype(int),minlength=n)),axis=1)


def context(w,j,n=32):
    prefix=np.random.default_rng([5646600,j]).normal(size=(n,8))
    a,r,_=unpack(w)
    h=np.zeros((n,16))
    for t in prefix.T: h=(h@r.T+t[:,None]*a).clip(min=0)
    return h@r.T


def test(w,j,b):
    a,r,o=unpack(w)
    x,z=np.random.default_rng([5646700,j]).normal(size=(2,len(b)*R))
    original=np.repeat(b,R,axis=0)
    y,bits=two(w,original,x,z)
    h=(original+x[:,None]*a).clip(min=0)
    win=((h@r.T+z[:,None]*a).clip(min=0)@o.T).argmax(1)
    idx=[1,2,5,6]
    miss=y[:,idx]!=win[:,None]
    assert not np.any(miss&(bits[:,idx]==0))
    return np.stack([t.reshape(len(b),R,4).sum(1).T for t in (bits[:,idx],miss)],axis=2)


def report(pred,obs):
    print('Joint x9,x10 sign risk from h8 only. IID fixed prefixes',len(pred)*pred.shape[2],'with',R,'independent suffixes each')
    print('Rule | U9, U9or10, observed, z, changed winner, corr(predicted,observed sign risk), strips, finite edges, worst risk')
    for key,a,b in zip(NAMES,pred.transpose(1,0,2,3),obs.transpose(1,0,2,3)):
        u=a[:,:,1].ravel()
        v=b[:,:,0].ravel()/R
        z=(v-u).sum()/np.sqrt((u*(1-u)).sum()/R)
        print(key,' '.join(f'{x:.7g}' for x in (a[:,:,0].mean(),u.mean(),v.mean(),z,b[:,:,1].mean()/R,
                                                np.corrcoef(u,v)[0,1],a[:,:,2].mean(),a[:,:,3].mean(),u.max())))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='smoke':
        for scale in [.19,.7]:
            w=np.random.default_rng(5649107).normal(size=432)*scale
            b=context(w,995,16)
            data=np.array([region(w,b,k,True) for k in range(4)])
            report(data[None],test(w,995,b)[None])
    elif mode=='report':
        with np.load(D/'joint.npz') as z: report(z['pred'],z['obs'])
    elif mode=='before':
        data=[]
        for j in range(60):
            w=np.load(TMP/f'w{j}.npy')[1].astype(float)
            b=context(w,j)
            data.append(np.array([region(w,b,k,j==0) for k in range(4)]))
        np.save(TMP/'joint.npy',data)
        h=digest(data)
        print('Joint prediction lock',h)
        (D/'joint_lock.txt').write_text(h+'\n')
    else:
        jobs,w,_=locked()
        full=w[jobs[:,1]==65536]
        pred=np.array([[region(v,context(v,j),k) for k in range(4)] for j,v in enumerate(full)])
        assert digest(pred)==(D/'joint_lock.txt').read_text().strip()
        obs=np.array([test(v,j,context(v,j)) for j,v in enumerate(full)])
        report(pred,obs)
        if mode=='score': np.savez_compressed(D/'joint.npz',pred=pred,obs=obs)
        else:
            with np.load(D/'joint.npz') as z: np.testing.assert_array_equal(z['obs'],obs)
