"""Propagate hidden Gaussian moments and the first two task correlations, no sequence samples."""
from az import field,zoo
from pathlib import Path
import numpy as np
import torch as t
import math,sys
from time import process_time
from hashlib import sha256

t.set_num_threads(1)
root=Path(__file__).resolve().parent
data=root/'closed'
data.mkdir(exist_ok=True)
def net(theta,d,n):
    return theta[:,:d],theta[:,d:d+d*d].reshape(-1,d,d),theta[:,d+d*d:].reshape(-1,n,d)
def center(x):
    return x-x.mean(1,keepdim=True)
def col(x):
    return x.unsqueeze(2)
def row(x):
    return x.unsqueeze(1)
def state(theta,d,n,order=1,stop=False,diag=False,history=None):
    a,r,o=net(theta,d,n)
    eye=t.eye(n,dtype=theta.dtype)
    m=t.zeros_like(a)
    S=t.zeros_like(r)
    C=t.zeros_like(o)
    D=t.zeros_like(o)
    rr=r.transpose(1,2)
    aa=col(a)*row(a)
    for j in range(n):
        mu=(r@col(m)).squeeze(-1)
        V=r@S@rr+aa
        v=t.diagonal(V,dim1=1,dim2=2).clamp_min(1e-32)
        sd=v.sqrt()
        b=mu/sd
        p=.5*t.erfc(-(2**-.5)*b)
        q=t.exp(-.5*b*b)/math.sqrt(2*math.pi)
        m=mu*p+sd*q
        var=p*v+mu*m-m*m
        if history is not None:history.append((p.detach(),(var+m*m).detach()))
        f=q/sd
        if diag:S=t.diag_embed(var)
        else:
            S=V*col(p)*row(p)
            diag1=v*p*p
            if order>=2:
                S=S+.5*(V*V)*col(f)*row(f)
                diag1=diag1+.5*(v*q*q)
            S=S+t.diag_embed((var-diag1).clamp_min(0))
        if stop:p,f=p.detach(),f.detach()
        L=C@rr+eye[None,:,j,None]*row(a)
        C=L*row(p)
        D=(D@rr)*row(p)+center(center(L).square())*row(f)
    return m,S,C,D,center(o)
def energy(theta,d,n,signal='angular',penalty='quad',order=1,stop=False,diag=False,history=None,teacher=None):
    m,S,C,D,o=state(theta,d,n,order,stop,diag,history)
    _,_,alpha,beta=field.terms(n)
    b=beta*(n+2)/(n+1)
    credit=o if teacher is None else teacher@o
    source1=alpha*(credit*C).sum((1,2))
    source2=b*(credit*D).sum((1,2))
    source={'linear':source1,'quadratic':source2,'angular':source1+source2,'none':source1*0}[signal]
    z=(o@col(m)).squeeze(-1)
    v=((o@S)*o).sum(2)
    if penalty=='quad':
        cost=.5*(z.square()+v).mean(1)
    elif penalty=='jensen':
        cost=t.logsumexp(z+v*.5,dim=1)-math.log(n)
    elif penalty=='delta':
        ps=t.softmax(z,1)
        rec=(row(ps)@o).squeeze(1)
        cost=t.logsumexp(z,dim=1)-math.log(n)+.5*((v*ps).sum(1)-((row(rec)@S).squeeze(1)*rec).sum(1))
    elif penalty=='none':cost=0
    else:raise ValueError(penalty)
    return source-cost
def descent(x,size,**kw):
    u=t.from_numpy(np.require(x,dtype=float,requirements='C')).requires_grad_()
    v=energy(u,*size,**kw)
    g=t.autograd.grad(v.sum(),u)[0]
    return g.numpy()
@t.no_grad()
def covariance(theta,d,n,history,target=None):
    a,r,o=net(theta,d,n)
    o=center(o)
    if target is None:
        M=o.transpose(1,2)@o/n
        vo=(n-1)/n**2*row(history[-1][1]).expand_as(o)
    else:
        adj=target@o
        M=adj.transpose(1,2)@adj/n
        k=col((target-1/n).square().mean(1))
        vo=k*row(history[-1][1])
        hard=(target.amax((1,2))==1).view(-1,1,1)
        vo=t.where(hard,(n-1)/n**2*row(history[-1][1]),vo)
    vr=t.zeros_like(r)
    va=t.zeros_like(a)
    for j in reversed(range(n)):
        p=history[j][0]
        T=col(p)*row(p)*M+t.diag_embed(p*(1-p)*t.diagonal(M,dim1=1,dim2=2))
        u=t.diagonal(T,dim1=1,dim2=2)
        va+=u
        if j:
            vr+=col(u)*row(history[j-1][1])
            M=r.transpose(1,2)@T@r
    return t.cat([va,vr.flatten(1),vo.flatten(1)],dim=1).numpy()/1024
def simulate(theta,size,stops,block,noise=0,matched=False,**kw):
    d,n=size
    p=theta.copy()
    times=np.arange(stops[-1])
    alpha=.04/np.sqrt(d)*np.minimum(1.,times/16384)*np.maximum(.01,.01**(2*times/2**20))
    b,c=.9**block,.999**block
    m=v=0.
    out=[]
    for j,rate in enumerate(alpha.reshape(-1,block).sum(1)):
        cache=[] if noise else None
        g=descent(p,size,history=cache,**kw)
        extra=noise*covariance(t.from_numpy(p),d,n,cache,kw.get("teacher") if matched else None) if noise else 0.
        m=b*m+(1-b)*g
        v=c*v+(1-c)*(g*g+extra)
        age=(j+1)*block
        p=p*(1-.001*rate)+rate*(m/(1-.9**age))/(np.sqrt(v/(1-.999**age))+1e-8)
        if age in stops:out.append(p.copy())
    return np.stack(out,1)
def check():
    from closure import propagate,deterministic
    from scipy.optimize._numdiff import approx_derivative
    st=process_time()
    for size in zoo.FILES:
        d,n=size
        a=np.array([zoo.flat(zoo.initialize(s,size)) for s in range(4)])
        steps=simulate(a,size,(16,32),8)
        assert np.isfinite(steps).all()
        for k in (1,2):
            q=descent(a,size,order=k)
            def loss(p):return energy(t.from_numpy(p[None]),d,n,order=k).detach().numpy()
            for i in range(1):
                ref=approx_derivative(loss,a[i],method='3-point')
                err=np.max(abs(ref-q[i]))
                print(size,k,'gradient',err,process_time()-st)
                np.testing.assert_allclose(ref,q[i],atol=5e-8)
        M,S,C,D,O=state(t.from_numpy(a),d,n)
        for s,p in enumerate(a):
            w=field.unpack(p,d,n)
            h=propagate(w,'first',True)
            for actual,expected in zip((M[s],S[s],C[s]),(*h[-1][:2],deterministic(w,np.stack([y[2] for y in h])[:,None]))):
                np.testing.assert_allclose(actual.numpy(),expected,atol=1e-14)
        print(size,'ok',process_time()-st)
if __name__=='__main__':check()
