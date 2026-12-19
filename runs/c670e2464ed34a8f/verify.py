"""Independent checks of the field and of the individual-level held contrasts."""
import argparse
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from trial import TMP,AGE,SIG,rate
from study import sample,load_observed
from drift import reduce,center,field,surface,covariance,lift
from law import moment
from check_law import weights
from scipy.special import roots_legendre,expit


def physical(x):
    a,b,p,n,r,s,t,u=x
    z=np.array([-1.,1.])[:,None]
    R=np.array([[r,s],[t,u]])
    thresh=np.array([a,b])[:,None]*R.T*z.T/np.array([a,b])
    return thresh,(thresh@np.array([a*p,b*n]))/(a*p+b*n)


def audit_field(x):
    r,w=weights()
    arg,wt=roots_legendre(90)
    bounds,c=physical(x)
    assert np.max(abs(c-SIG))<1e-12
    a,b,p,n=x[:4]
    R=x[4:].reshape(2,2)
    knots=np.sort(np.column_stack([np.arctan(bounds),np.arctan(SIG),np.tile([-np.pi/2,np.pi/2],(2,1))]),axis=1)
    ang=(knots[:,:-1,None]+np.diff(knots)[:,:,None]*(1-np.cos(np.pi*(arg+1)/2))/2).reshape(2,-1)
    coeff=(np.diff(knots)[:,:,None]*wt*np.sin(np.pi*(arg+1)/2)/8).ravel()
    first=(SIG[:,None]*np.cos(ang)).ravel()
    second=np.sin(ang).ravel()
    def logits(y):
        A,B,P,N=y[:4]
        h=np.maximum(0.,first[:,None]*np.array([A,-B]))
        v=h@y[4:].reshape(2,2).T+second[:,None]*np.array([A,-B])
        return np.maximum(v,0)@np.array([-P,N])
    sign=np.sign(first-second)
    margin=sign*logits(x)
    # Complex-step derivative on the fixed masks, independently of the field formulas.
    J=np.stack([logits(x+1e-18j*d).imag/1e-18 for d in np.eye(8)],1)
    f=(-sign[:,None]*r)*expit(-r*margin[:,None])
    g=(w@f.T)@(coeff[:,None]*J)
    q=(w@(f*f).T)@(coeff[:,None]*(J*J))
    ab,_,_,Jac,_,lam=surface(x[None])
    actual=field(np.tile(x,(7,1)),np.tile(ab,(7,1)),np.tile(lam,(7,1)),np.arange(7))
    dc=np.stack([physical(x+1e-18j*d)[1].imag/1e-18 for d in np.eye(8)],1)
    more=field(np.tile(x,(7,1)),np.tile(ab,(7,1)),np.tile(lam,(7,1)),np.arange(7),nodes=88)
    return np.array([np.max(abs(g-actual[0])),np.max(abs(q-actual[1])),
                     np.max(abs(Jac[0]-dc)),np.max(abs(g-more[0])),np.max(abs(q-more[1]))])


def noise(z,age):
    x,m,v=reduce(z)
    x=center(x)
    ab,s,ds,j,c,lam=surface(x)
    den=(np.sqrt(v/(1-.999**age))+1e-8)/np.array([1,1,2,2,1,1,1,1])
    L,G=lift(j,1/den)
    laws=np.arange(len(x))%7
    H=s*moment(1)[laws,None]/(4*np.sqrt(2)*np.pi)
    lr=rate(age)
    V,extra,valid=covariance(H,s,G,lr,laws)
    delta=[]
    for K,h,P,corr in zip(G,H[:,0],V,extra):
        A=np.block([[1.9*np.eye(2)-.1*lr*h*K,-.9*np.eye(2)],[np.eye(2),np.zeros((2,2))]])
        Q=np.zeros((4,4))
        Q[:2,:2]=(.1*lr)**2*K@np.diag(h*(2*np.log(2)-1)+corr)@K.T/1024
        C=solve_discrete_lyapunov(A,Q)
        delta.append(np.linalg.norm(C[:2,:2]-P)/np.linalg.norm(P))
    print(age,"stationary relative max",max(delta),"max projection residual",
          abs(j@L-np.eye(2)).max(),"stable",valid.sum(),"/",len(valid))
    print(age,"field max gradient,Q,J errors (28 nodes) then gradient,Q (88-node audit)",
          np.max([audit_field(y) for y in x[:12]],0))


def contrasts(folder,age):
    before=np.load(folder/f"pre{age}.npz")
    f=np.load(folder/f"forecast{age}.npz")
    records,_=load_observed(folder,age)
    # Compute width directly as the sum of scaled recurrent rows.
    def width(w):
        u=np.abs(w[...,:2])
        return ((w[...,2:6].reshape(*u.shape,2)/u[...,None]).sum(-2)*u).clip(-32,32)
    fw=width(f["model"])
    ow=width(records[...,:10])
    p=fw[:,-1,6:10]-fw[:,-1,5:6]
    q=ow[:,-1,6:10]-ow[:,-1,5:6]
    e=np.sum((p-q)**2,(1,2))
    d=np.sum(q*q,(1,2))
    r=np.random.default_rng(2302001)
    mask=before["eligible"]
    seq=np.where(mask,mask.cumsum()-1,-1)
    inputs={"contrast MSE":(e,d),"N-S":((ow[:,4,5]-ow[:,4,8]).mean(-1),np.ones(len(q)))}
    if age==8192:
        # Explicit indices for L and S, independent of lookup and scoring.
        recvL=ow[:,4,15]
        recvS=ow[:,4,27]
        L,S=ow[:,4,6],ow[:,4,8]
        inputs["m transfer"]=((recvS-S+L-recvL).sum(1),2*(L-S).sum(1))
    for name,(a,b) in inputs.items():
        a,b=np.r_[a,0.],np.r_[b,0.]
        chunks=[]
        for _ in range(40):
            rows=seq[r.integers(len(seq),size=(500,len(seq)))]
            chunks.append(a[rows].sum(1)/b[rows].sum(1))
        print("independent bootstrap",age,name,a.sum()/b.sum(),np.quantile(np.concatenate(chunks),[.025,.975]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="held")
    opt=p.parse_args()
    folder=TMP/opt.folder
    for age in AGE:
        s,z=sample(folder,age)
        noise(z,age)
        contrasts(folder,age)
