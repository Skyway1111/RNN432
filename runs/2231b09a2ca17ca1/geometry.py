"""What actually cancels across a boundary? Independent batch-level and tie checks."""
from time import process_time
import sys

from spec import *


def recurrent(w,x,label=None,ret=False):
    h,p=field.states(w,x)
    if label is None:
        label=np.eye(10)[x.argsort(1)[:,-2]]
    d=field.backward(w,h,p-label)
    grad=(d[:,1:].swapaxes(1,2) @ h[1:-1].swapaxes(0,1)).reshape(len(x),256)
    return (grad,p,h) if ret else grad


def conditional(n,seed):
    # Choose the unordered gap by sorting. Keep both orientations random.
    rng = np.random.default_rng(seed)
    a,b=[],[]
    while min(len(a),len(b))<n:
        x = rng.normal(size=(16384,10))
        m,s,t = np.sort(x,axis=1)[:,::-1][:,:3].T
        a.extend(x[((m-s)<.01)&((s-t)>.20)])
        b.extend(x[((s-t)<.01)&((m-s)>.20)])
    return np.stack((a[:n],b[:n]))


def project(x,y):
    return np.einsum('ij,ij->i',x,y)


def cv(f,g):
    return 2*(f*g).sum()/((f*f).sum()+(g*g).sum()+1e-30)


def hit(f,r):
    return .5+.5*np.sign(f*r)


def precision(p,r):
    return np.r_[(p>0).sum(),(r>0).sum(),((p>0)&(r>0)).sum()]/len(p)


def tie(w,x,k):
    # q is the unit normal to the tied pair's logit margin, restricted to real R.
    z=mate(x,k)
    other=mate(x,'B' if k=='A' else 'A')
    mid=.5*(x+z)
    i=x.argsort(1)[:,-2]
    j=z.argsort(1)[:,-2]
    y,v = np.eye(10)[i],np.eye(10)[j]
    m,p,h = recurrent(w,mid,.5*(y+v),True)
    d=field.backward(w,h,y-v)
    q=(d[:,1:].swapaxes(1,2)@h[1:-1].swapaxes(0,1)).reshape(len(x),256)
    norm=np.linalg.norm(q,axis=1)
    unit=q/np.maximum(norm[:,None],1e-30)
    a=project(unit,m)
    pred=(a-.5*norm)*(a+.5*norm)
    first,p0,h0=recurrent(w,x,ret=True)
    second,p1,h1=recurrent(w,z,ret=True)
    f=project(unit,first)
    g=project(unit,second)
    pair=project(unit,recurrent(w,other))
    truth=f*g
    # Approximate the mate by changing only the label at the observed endpoint.
    flip=f*(f+norm)
    pmax=(p*(y+v)).sum(1)
    change=((h0>0)!=(h1>0)).any((0,2))
    r=np.r_[cv(f,g),cv(f,pair),truth.mean(),(f*pair).mean(),(truth>=0).mean(),
            (truth>0).mean(),(truth==0).mean(),hit(pred,truth).mean(),hit(flip,truth).mean(),
            hit(-np.ones(len(x)),truth).mean(),precision(pred,truth),precision(flip,truth),
            change.mean(),((pred*truth<0)&change).mean(),((pred*truth<0)&~change).mean(),
            np.mean(pmax),np.mean((truth>0)*pmax),np.mean((truth>0)*change),
            np.mean(np.abs(pred-truth)),np.mean(np.abs(truth)),np.mean(np.abs(flip-truth))]
    return r


def traces(w,x,coin):
    g = recurrent(w,x)
    c,j=sites(w)
    out=[]
    for mode in 'ABCHFLR':
        h=recurrent(w,mate(x,mode,coin))
        a=g-g.mean(0)
        b=h-h.mean(0)
        row=slice(c*16,c*16+16)
        out.append([cv(a,b),cv(a[:,row],b[:,row]),cv(a[:,17*c],b[:,17*c]),cv(a[:,16*c+j],b[:,16*c+j])])
    return np.array(out)


def dev(n):
    from az import zoo
    for t in (1024,4096,16384,65536,END):
        rows=[]
        for i in range(5):
            w=zoo.checkpoint(i,1024*t)
            x=conditional(n,[DEV+401,i])
            rows.append([tie(w,m,k) for m,k in zip(x,'AB')])
        print('dev t',t,'A/B rho same vs other, raw, nonneg,pos,zero,hitMid,flip,neg,prec operands,change',np.mean(rows,0).round(5),'CPU',round(process_time(),2))


if __name__=='__main__' and sys.argv[1]=='dev':
    dev(int(sys.argv[2]))


def study(repeat=False):
    from cohort import LOCAL
    q = load(ROOT/'prefix.npz')
    np.testing.assert_array_equal(q['ages'],LOCAL)
    n=32 if repeat else 128
    out=[]
    for i in range(n):
        seed=(2335000 if repeat else 2328100)+i
        near=conditional(2048,[seed,0])
        out.append([[tie(unpack(w),a,k) for a,k in zip(near,'AB')] for w in q['state'][i,:,0]])
        if (i+1)%16==0: print('ties',i+1,'CPU',round(process_time(),2))
    put(ROOT/('mid_repeat.npz' if repeat else 'mid.npz'),metrics=np.array(out))


if __name__=='__main__' and sys.argv[1]=='held':
    study()
    study(True)
