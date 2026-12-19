"""Direct PyTorch gradients, tail-only rows and equivariances for all interventions."""
import sys

import numpy as np
import torch as th

from train import cpp
from records import load


def oracle(state,cfg,x,t):
    w,m,v = state.transpose(1,0,2)
    W=th.tensor(w,requires_grad=True)
    U,Y=th.tensor(x)
    A=W[:,:2]
    R=W[:,2:6].reshape(-1,2,2)
    D=W[:,8:]-W[:,6:8]
    first=th.relu(A[:,:,None]*U)
    last=th.relu(R@first+A[:,:,None]*Y)
    logit=(D[:,:,None]*last).sum(1)
    loss=th.nn.functional.softplus(logit*th.sign(Y-U)).mean(1).sum()
    g=th.autograd.grad(loss,W)[0].detach().numpy()
    with th.no_grad():
        S=-(A*D).sum(1)
        F=-((A*D)*(A>0)).sum(1)/S
        reg=(D[:,:,None]*(R@first)).sum(1)/S[:,None]
        outside=(last>0).sum(1)==1
        dlogit=th.sigmoid(logit)-(Y<U).double()
        dz=-S*F*(1.-F)*(outside*dlogit*abs(Y-reg)).mean(1)
        dz=dz.numpy()
    a=w[:,:2]
    p=w[:,8:]-w[:,6:8]
    bz=np.zeros_like(g)
    bz[:,:2]=1/abs(a)
    bz[:,6:8]=1/abs(p)
    bz[:,8:]=-1/abs(p)
    corr=dz[:,None]*bz
    chk=np.zeros_like(g)
    cpp().check_split(len(w),np.ascontiguousarray(w),np.ascontiguousarray(g),chk)
    np.testing.assert_allclose(chk,-corr,atol=2.e-13,rtol=1.e-9)
    delta=np.choose(cfg[:,4],[0.,-1.,1.,-1.])[:,None]*corr
    delta[cfg[:,4]==3,6:]*=-1
    m=.9*m+.1*(g+delta)
    v=.999*v+.001*g*g
    Den=np.sqrt(v/(1-.999**(t+1)))+1e-8
    old=.001*w+m/((1-.9**(t+1))*Den)
    Dnew=np.copy(Den)
    for i,(k,h,r,match,tail) in enumerate(cfg):
        for sl,coef,mag in [(slice(0,2),k,a[i]),(slice(6,8),h,p[i]),(slice(8,10),h,p[i])]:
            if coef!=9:
                z=-coef*np.log(abs(mag))
                Dnew[i,sl]=np.exp(z-z.mean()+np.mean(np.log(Den[i,sl])))
        u=np.log(Den[i,2:6].reshape(2,2))
        if r==2 or r==3:
            u[:]=u.mean(axis=r-2,keepdims=True)
        elif r!=9:
            z=-r*np.log(abs(np.outer(p[i],a[i])))
            u[:]=z-z.mean()+u.mean()
        Dnew[i,2:6]=np.exp(u).ravel()
    step=.001*w+m/((1-.9**(t+1))*Dnew)
    for j,mode in enumerate(cfg[:,3]):
        if mode==1:
            step[j]=old[j]*np.linalg.norm(step[j])/np.linalg.norm(old[j])
        if mode==2:
            step[j]*=np.linalg.norm(old[j])/np.linalg.norm(step[j])
    lr=.04/np.sqrt(2)*min(t/16384,1.)*max(.01**(2*t/1048576),.01)
    return np.stack([w-lr*step,m,v],1),abs(chk+corr).max()


def reflection(state):
    x=state.copy()
    x[:,:2,:2]*=-1
    x[:,:,6:]=x[:,:,[8,9,6,7]]
    return x


def permutation(state):
    return state[:,:,[1,0,5,4,3,2,7,6,9,8]].copy(order="C")


def check(state,cfg,age,key):
    cfg=np.ascontiguousarray(cfg,np.int32)
    rng=np.random.default_rng([2398000,key])
    z=state.copy()
    err=np.zeros(6)
    for t in range(age,age+8):
        x=rng.standard_normal((2,1024))
        def raw(w,sign):
            from train import rates
            w=w.copy()
            info=np.zeros((len(w),7))
            cpp().run(1,len(w),rates()[t:],sign*x,w,cfg,info)
            return w
        goal,tail=oracle(z,cfg,x,t)
        native=raw(z,1)
        rev=reflection(raw(reflection(z),-1))
        swap=permutation(raw(permutation(z),1))
        err=np.maximum(err,np.r_[np.max(abs(goal-native),axis=(0,2)),tail,
                                np.max(abs(rev-native)),np.max(abs(swap-native))])
        z=native
    print("audit age",age,"arms",len(z),"n",8*len(z),"max errors W m v tail reflect permute",*err)
    assert err.max()<3.e-11


if __name__=="__main__":
    th.set_num_threads(1)
    for j,key in enumerate(sys.argv[1:]):
        if key=="--dev":
            continue
        d=load(key+"p")
        if key=="onset":
            check(d["init"][::7].copy(),d["cfg"][::7].copy(),3072,j)
        else:
            w=d["init"][:2]
            check(w.reshape(-1,3,10),np.tile(d["cfg"],(len(w),1)),int(key.lstrip("symreal")),j)
