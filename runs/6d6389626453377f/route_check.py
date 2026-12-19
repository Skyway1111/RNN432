"""Independent q-path audit by explicit masks and differentiating the binary loss."""
import sys
import time
from scipy.special import expit

from check import gradients,lr,DEV
from route import *


def scalar(w, data):
    # Independent calculation, including label comparison, using the actual forward states.
    x,y=data
    a=w[:,:2]
    h=np.maximum(x[None,:,None]*a[:,None,:],0)
    z=np.maximum(h @ w[:,2:6].reshape(-1,2,2).transpose(0,2,1)+a[:,None,:]*y[None,:,None],0)
    logit=(z*(w[:,8:]-w[:,6:8])[:,None,:]).sum(-1)
    return ((expit(logit)-(y<x))*y*(h==0).all(-1)*(z>0).any(-1)).mean(1)


def compare(row,n):
    path,end,sh,stats=route(row,n,audit=True)
    j=1-int(row["k"])
    z=row["duo"][row["arm"]]
    mode=np.arange(len(ROUTES))%len(MODES)
    m,v=np.tile(z[1:,None],(1,len(mode),1))
    v[len(MODES):,[6+j,8+j]]=row["tail"][row["arm"],8+j]
    alt_v=v[::-1,8+j].copy()
    d0=z[0,8+j]-z[0,6+j]
    alt_d=np.full(len(v),d0)
    before=np.concatenate([np.tile(z[0],(1,len(mode),1)),path[:-1]])
    rng=suffix_rng(row)
    err=np.zeros(len(mode))
    for t,w in enumerate(before,CUT):
        xy=rng.standard_normal((2,BATCH))
        grad,masked=gradients(w[None],xy[None])
        g=grad[0]
        force=masked[0,:,j]
        shadow=w.copy()
        d=w[:,8+j]-w[:,6+j]
        shadow[:,8+j]+=(alt_d-d)/2
        shadow[:,6+j]-=(alt_d-d)/2
        h=scalar(w,xy)
        np.testing.assert_allclose(force,d*h,rtol=1e-10,atol=1e-14)
        f=np.where(mode==5,d,alt_d)*np.where(mode>=5,scalar(shadow,xy),h)-force
        f[mode==0]=0
        other=g.copy()
        other[np.arange(len(g)),np.where(mode==2,1-j,j)]+=f
        b=1-.999**(t+1)
        eta=lr(t)
        alt_v=.999*alt_v+.001*g[:,8+j]**2
        om=.9*m+.1*g
        ov=.999*v+.001*g*g
        alt_d=(1-.001*eta)*alt_d-2*eta*om[:,8+j]/(np.sqrt(alt_v/b)+1e-8)
        m=.9*m+.1*other
        v=.999*v+.001*other*other
        v[mode==4]=ov[mode==4]
        delta=-eta*(.001*w+m/(np.sqrt(v/b)+1e-8))
        base=-eta*(.001*w+om/(np.sqrt(ov/b)+1e-8))
        tag=mode==3
        m[tag]=om[tag]
        v[tag]=ov[tag]
        norm=lambda a:np.linalg.norm(a[tag],axis=1,keepdims=True)
        delta[tag]=base[tag]*norm(delta)/norm(base)
        err=np.maximum(err,abs(w+delta-path[t-CUT]).max(1))
    print("route steps seed abs W,shadow,m,v,norm",n,row["seed"],err.max(),
          abs(sh[:,0]-alt_d).max(),abs(m-end[:,1]).max(),abs(v-end[:,2]).max(),
          stats[:,3].max(),flush=True)
    assert err.max()<5e-11 and stats[:,3].max()<1e-11
    np.testing.assert_allclose(sh,np.c_[alt_d,alt_v],rtol=1e-11,atol=1e-13)


def pilot(n,steps):
    compile_route()
    starts=np.stack([tiny.initial(s) for s in DEV[:n]])
    weak,_=design(starts)
    meta=[prefix(s,w,f) for s,w,f in zip(DEV,starts,weak)]
    compare(meta[0],steps)
    compare(meta[1],min(steps,24))
    tic=time.process_time()
    z=stack(list(paired(route,meta)))
    print("route CPU",time.process_time()-tic,"per row",(time.process_time()-tic)/n,flush=True)
    if (ROOT/"recent96.npz").exists():
        ref=np.load(ROOT/"recent96.npz")
        idx=np.searchsorted(ref["seed"],z["seed"])
        np.testing.assert_array_equal(ref["seed"][idx],z["seed"])
        np.testing.assert_array_equal(ref["x"][idx,-1,:2,0],z["final"][:,::len(MODES)])
        print("route pilot matches both archived development paths per start")
    assert z["stats"][:,:,3].max()<1e-10


if __name__=="__main__":
    pilot(*map(int,sys.argv[1:]))
