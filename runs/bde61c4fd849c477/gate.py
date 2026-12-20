"""Development-only audit of the forecast, reset and one-step interventions."""
import numpy as np
import torch
from scipy.special import logsumexp
from experiments.quartet import prefixes
from study import rng, load, HERE, cost, BEGIN, advance
from probe import panels, mixed, release_checks

def reference(theta,x):
    a=torch.as_tensor(theta,dtype=torch.float64)
    h=torch.zeros((len(x),16),dtype=torch.float64)
    for t in torch.from_numpy(x).double().T:
        h=torch.relu(torch.nn.functional.linear(h,a[16:-160].view(16,16))+torch.outer(t,a[:16]))
    return h,torch.nn.functional.linear(h,a[-160:].view(10,16))

def check_probe(i,p):
    fit,test=panels(i)
    x=fit[0]
    hot=torch.nn.functional.one_hot(torch.tensor(fit[1]),10).double()-.1
    u=p["out"]
    h0,z0=reference(u[0,2,0],x)
    q=prefixes(rng(i,6),8192)
    a,b,y,z,v=q
    xx=np.concatenate([np.broadcast_to(a[:,:,None],(len(a),2,2,9)),
                       np.broadcast_to(b[:,None,:,None],(len(b),2,2,1))],-1).reshape(-1,10)
    diffs=[]
    independent=u[7].copy()
    for j in range(3):
        h,zn=reference(u[0,j,0],x)
        d=torch.linalg.norm(h0)/torch.linalg.norm(h)
        h=h*d
        # Independent augmented least squares, no normal equations.
        reg=torch.eye(16,dtype=h.dtype)*(torch.linalg.norm(h)*.01/4)
        coef=torch.linalg.lstsq(torch.cat([h,reg]),torch.cat([hot,torch.zeros(16,10,dtype=h.dtype)]),
                               driver="gels").solution
        full=h@coef
        f=(z0.var(1).mean()/full.var(1).mean()).sqrt()
        w=np.concatenate([u[0,j,0,:16].astype(float)*d.item(),
                          u[0,j,0,16:-160],(coef*f).T.numpy().ravel()])
        diff=np.max(np.abs(w-u[7,j,0]))
        diffs.append(diff)
        np.testing.assert_allclose(w,u[7,j,0],atol=1.e-6,rtol=1.e-6)
        independent[j,0]=w
        np.testing.assert_array_max_ulp(independent[j,0],u[7,j,0],maxulp=1)
        idx=np.where(independent[j,0]!=u[7,j,0])[0]
        if idx.size:
            print("Independent FP32 solve differs by 1 ULP at",i,j,idx,
                  independent[j,0,idx],u[7,j,0,idx],flush=True)
        np.testing.assert_array_equal(u[7,j,1],np.zeros(432))
        for k in [slice(16),slice(16,272),slice(272,None)]:
            np.testing.assert_allclose(u[7,j,2,k],u[0,2,2,k].astype(float).mean(),rtol=1e-6)
        for k,r in enumerate([0,7]):
            w=u[r,j,0]
            _,zs=reference(w,xx)
            zs=zs.numpy().reshape(-1,2,2,10)
            rows=np.arange(len(y))
            rel=(zs[rows,:,:,y]-zs[rows,:,:,z])*np.array([[1,-1],[-1,1]])
            mix=rel.mean((1,2))
            direct=v@(mix>1e-10)
            # Exact zeros can have FP cancellation under direct subtraction.
            tiny=v@(abs(mix)<1e-10)
            primal=p["quart"][k,j,0]
            assert direct-1e-10 <= primal <= direct+tiny+1e-10
            _,f=mixed(w.astype(float),q)
            o=w[-160:].reshape(10,16).astype(float)
            np.testing.assert_allclose(((o[y]-o[z])*f).sum(1),mix,rtol=1e-9,atol=1e-10)
            _,se=reference(w,test[0])
            sc=p["sc"][[0,4][k],j]
            pred=se.numpy().argmax(1)
            assert (pred==test[1]).mean()==sc[0]
            loss=(logsumexp(se.numpy(),axis=1)-se.numpy()[np.arange(len(pred)),test[1]]).mean()
            np.testing.assert_allclose(loss,sc[2],rtol=1e-10)
    print("intervention independent least-squares RMS, v, zero m and quartet contact/direct; max float errors",diffs)
    return independent

def step(s,x):
    w=torch.tensor(s[0],dtype=torch.float64,requires_grad=True)
    a=torch.tensor(x[0].T,dtype=torch.float64)
    h=torch.zeros(len(a),16,dtype=torch.float64)
    for u in a.T:
        h=(h@w[16:272].view(16,16).T+torch.outer(u,w[:16])).relu()
    logits=h@w[272:].view(10,16).T
    y=torch.argsort(a,dim=1,stable=True)[:,-2]
    torch.nn.functional.cross_entropy(logits,y).backward()
    grad=w.grad.numpy()
    t=BEGIN+1
    lr=.01*(t-1)/16384*.01**(2*(t-1)/1048576)
    m=.9*s[1]+.1*grad
    v=.999*s[2]+.001*grad*grad
    updated=(1-.001*lr)*s[0]-lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    z=np.array([updated,m,v])
    r=s.copy()
    advance(r,BEGIN,x)
    return abs(r-z).max(1)

if __name__=="__main__":
    for i in [1000,1001]:
        p=load(HERE/".tmp"/f"pre{i}.npz")
        release_checks(p)
        check_probe(i,p)
        x=rng(i,2).standard_normal((1,10,1024),dtype="f")
        errs=np.array([step(s,x) for arm in p["out"][:8] for s in arm])
        print("development",i,"max one-step discrepancies W,m,v",errs.max(0))
        print("native fit scores",p["sc"][0], "probe",p["sc"][-1],"quartet",p["quart"])
        assert np.isfinite(errs).all() and errs[:,0].max()<.02
    cost()
