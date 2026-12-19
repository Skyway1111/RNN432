"""Slow motion on the two decision surfaces, corrected for minibatch fluctuations."""
from functools import cache
import numpy as np
from scipy.special import roots_hermitenorm

from trial import SIG,TAPS,LAWS,TWINS,reset,geom,rate
from law import gl,moment,radial,pressure,sectors,frozen,margin_priors

BETA=.9
DECAY=.001
MULT=np.array([1.,1.,2.,2.,1.,1.,1.,1.])


def reduce(z):
    w,m,v=z.transpose(1,0,2)
    def pack(q,scale):
        return np.c_[q[:,:2]*SIG,(q[:,6:8]-q[:,8:])*SIG*scale,q[:,2:6]]
    return pack(w,1),pack(m,.5),np.c_[v[:,:2],.5*(v[:,6:8]+v[:,8:]),v[:,2:6]]


def recover(x,common):
    return np.c_[x[:,:2]*SIG,x[:,4:],common+x[:,2:4]*SIG/2,common-x[:,2:4]*SIG/2]


def surface(x):
    a=x[:,:2]
    p=x[:,2:4]
    R=x[:,4:].reshape(-1,2,2)
    ab=a*p
    S=ab.sum(1,keepdims=True)
    dS=np.c_[p,a,np.zeros_like(x[:,4:])]
    t=p[:,1:]*R[:,1]-p[:,:1]*R[:,0]
    center=a*t/S
    width=a*(R[:,1]/a[:,1:]+R[:,0]/a[:,:1])
    lam=width*ab.prod(1,keepdims=True)/S
    J=np.zeros((len(x),2,8))
    for j in range(2):
        J[:,j,j]=t[:,j]
        J[:,j,2:4]=-a[:,j:j+1]*R[:,:,j]*SIG
        J[:,j,4+j::2]=-a[:,j:j+1]*p*SIG
    J=(J-center[:,:,None]*dS[:,None])/S[:,:,None]
    return ab,S,dS,J,center,lam


def center(x):
    a=x[:,:2]
    R=x[:,4:].reshape(-1,2,2)
    ab,_,_,_,c,lam=surface(x)
    lam=np.maximum(lam,0)
    R[:,0]=(lam/ab[:,:1]-SIG)*a[:,:1]/a
    R[:,1]=(lam/ab[:,1:]+SIG)*a[:,1:]/a
    return x


def field(x,ab,lam,laws,nodes=28):
    """First moment and uncentered diagonal second moment for one input."""
    a=x[:,:2]
    p=x[:,2:4]
    R=x[:,4:].reshape(-1,2,2)
    terms=sectors(ab,np.broadcast_to(SIG,ab.shape),np.maximum(lam,0),laws,nodes)
    g=np.zeros_like(x)
    u=np.zeros_like(x)
    for j in range(2):
        # Each gate contributes v_i = p_i (sign_i a_i sin + R_ij a_j cos).
        C=np.zeros((len(x),2,8))
        Y=np.zeros_like(C)
        C[:,:,j]=p*R[:,:,j]
        for i in range(2):
            C[:,i,2+i]=a[:,j]*R[:,i,j]
            C[:,i,4+2*i+j]=a[:,j]*p[:,i]
            Y[:,i,i]=p[:,i]*SIG[i]
            Y[:,i,i+2]=a[:,i]*SIG[i]
        # In the overlap the two gates subtract, with opposite signs on each side.
        for outer in range(2):
            if outer:
                U,V=C,Y
            else:
                U=(C[:,:1]-C[:,1:])*SIG[None,:,None]
                V=(Y[:,:1]-Y[:,1:])*SIG[None,:,None]
            gc,gs,cc,cs,ss,_=terms[:,j,:,outer].transpose(2,0,1)[...,None]
            g-=(gc*U+gs*V).sum(1)
            u+=(cc*U*U+2*cs*U*V+ss*V*V).sum(1)
    return g,u,terms[...,1,0].sum(2),terms[...,5].sum((1,2,3))


def T(a):
    return 1/(a[:,2:4,None]*a[:,None,:2])


def graft(x,ab,lam,g,F,donor,rotate):
    idx=donor>=0
    if not idx.any():
        return
    f=pressure(ab[idx],np.broadcast_to(SIG,ab[idx].shape),np.maximum(lam[idx],0),donor[idx],
               nodes=28,actual=False)
    t=T(x[idx])
    delta=(F[idx]-f)/(t*t).sum(1)
    if rotate.any():
        t[rotate[idx]]=t[rotate[idx],::-1]*np.array([-1.,1.])[None,:,None]
    g[idx,4:]+=(t*delta[:,None]).reshape(-1,4)


def lift(J,D):
    DJ=J.transpose(0,2,1)*D[:,:,None]
    G=J@DJ
    det=G[:,0,0]*G[:,1,1]-G[:,0,1]*G[:,1,0]
    inv=G[:,::-1,::-1]*np.array([[1,-1],[-1,1]])/det[:,None,None]
    return DJ@inv,G


def prod(A,b):
    return (A@b[:,:,None])[:,:,0]


@cache
def noise_curve():
    # Error variance changes CE-gradient noise via the shifted logistic boundary.
    r,w=roots_hermitenorm(36)
    sigma=np.arange(0,16.002,.002)
    out=[]
    for i in range(len(LAWS+TWINS)):
        x,wt=radial(i,np.zeros((1,1)))
        x,wt=np.atleast_1d(x).ravel(),np.atleast_1d(wt).ravel()
        a=(x[:,None]*r/(2*np.sqrt(2))).ravel()
        mass=(wt[:,None]*x[:,None]*w/np.sqrt(2*np.pi)).ravel()/moment(1)[i]
        # Log-cosh Gauss integration at a small grid then interpolate.
        t=np.r_[np.linspace(0,4,201),np.linspace(4.1,16,120)]
        z=t[:,None]*a
        vals=2*((np.logaddexp(z,-z)-np.log(2))@mass)
        out.append(np.interp(sigma,t,vals))
    return np.array(out)


def covariance(H,S,G,eta,law,feedback=True):
    """Solve the stationary lag-one covariance in the eigenbasis of J D J'."""
    eig,U=np.linalg.eigh(G)
    e=eig*H
    stable=(e[:,1]*eta<38)&(eig[:,0]>0)
    e=np.minimum(e,37/eta)
    u,v=e[:,:,None],e[:,None,:]
    den=u+v-eta*(1-BETA)/(1+BETA)*u*v+eta*BETA/(1-BETA**2)*(u-v)**2
    # V is linear in the two variances q_i of independent center force noise.
    A=U*eig[:,None,:]
    V0=np.empty((len(G),2,2,2))
    for j in range(2):
        V0[:,j]=U@(eta*A[:,j,:,None]*A[:,j,None,:]/(1024*den))@U.transpose(0,2,1)
    q0=H*(2*np.log(2)-1)
    extra=np.zeros_like(e)
    for _ in range(5 if feedback else 0):
        var=np.einsum("nijj,ni->nj",V0,q0+extra)
        xf=np.clip(S*np.sqrt(np.maximum(var,0))*500,0,7999)
        i=xf.astype(int)
        table=noise_curve()
        extra=H*((1-(xf-i))*table[law[:,None],i]+(xf-i)*table[law[:,None],i+1])
    V=(V0*(q0+extra)[:,:,None,None]).sum(1)
    return V,extra,stable


def curvature(x,dS,L,V):
    # Only the component tangent to both c surfaces is needed. Terms parallel
    # to their gradients vanish after projection.
    a=x[:,:2]
    p=x[:,2:4]
    R=x[:,4:].reshape(-1,2,2)
    lv=L@V
    out=-.5*dS*np.trace(V,axis1=1,axis2=2)[:,None]
    for j in range(2):
        v=lv[:,:,j]
        da,dp,dR=v[:,:2],v[:,2:4],v[:,4+j::2]
        out[:,j]-=((dp*R[:,:,j]+p*dR)*SIG).sum(1)
        out[:,2:4]-=SIG*(da[:,j:j+1]*R[:,:,j]+a[:,j:j+1]*dR)
        out[:,4+j::2]-=SIG*(da[:,j:j+1]*p+a[:,j:j+1]*dp)
        out[:,:2]-=SIG[j]*dp
        out[:,2:4]-=SIG[j]*da
    return out


def increments(t,length):
    return min(length-t,1 if t<16 else 2 if t<32 else 4 if t<64 else 8 if t<128 else
               16 if t<256 else 32 if t<1024 else 64)


def integrate(z,age,law,donor=None,rotate=None,correction=True,feedback=True):
    n=len(z)
    if donor is None:
        donor=np.full(n,-1)
    if rotate is None:
        rotate=np.zeros(n,bool)
    x,m,v=reduce(z)
    common=(z[:,0,6:8]+z[:,0,8:])/2
    init=x.copy()
    rates=rate(age+np.arange(TAPS[-1]))
    mu=moment(1)[law,None]
    failed=np.zeros(n,bool)
    trajectories=[z[:,0].copy()]
    summaries=[np.zeros((n,13))]
    variance=np.zeros((n,2))
    meanCE=np.zeros(n)
    D=MULT/(np.sqrt(v/(1-.999**age))+1e-8)
    ab,S,dS,J,c,lam=surface(x)
    L,G=lift(J,D)
    x=center(x-prod(L,c-SIG))
    track=[]
    t=0
    for target in TAPS[1:]:
        while t<target:
            size=increments(t,target)
            lr=rates[t:t+size].mean()
            ab,S,dS,J,c,lam=surface(x)
            g,u,force,ce=field(x,ab,lam,law)
            D=MULT/(np.sqrt(v/(1-.999**(age+t)))+1e-8)
            L,G=lift(J,D)
            H=mu*S/(4*np.sqrt(2)*np.pi)
            V,extra,ok=covariance(H,S,G,lr,law,feedback)
            failed|=~ok
            g2=(u-g*g)/1024+g*g
            noise=(V*H[:,:,None]**2)
            noise[:,0,0]+=extra[:,0]/1024
            noise[:,1,1]+=extra[:,1]/1024
            g2+=np.einsum("nij,nij->nj",noise@J,J)
            graft(x,ab,lam,g,force,donor,rotate)
            if correction:
                g+=(H/S)*curvature(x,dS,L,V)
            # Solve the momentum transient exactly for a locally constant gradient.
            b=BETA**size
            avg=g+(m-g)*(BETA*(1-b)/((1-BETA)*size))
            speed=D*avg+DECAY*x
            speed-=prod(L,prod(J,speed))
            m=b*m+(1-b)*g
            m-=prod(L,prod(J,D*m+DECAY*x))/D
            v=.999**size*v+(1-.999**size)*np.maximum(g2,0)
            x-=size*lr*speed
            common*=1-size*lr*DECAY
            failed|=(~np.isfinite(x)).any(1)|(x[:,:4]<=0).any(1)
            x[failed]=init[failed]
            x=center(x)
            variance+=size*np.diagonal(V,axis1=1,axis2=2)
            meanCE+=size*ce
            t+=size
            if t%64==0 and t>=256:
                track.append(geom(recover(x,common))[6])
        W=recover(x,common)
        W[failed]=z[failed,0]
        trajectories.append(W)
        summaries.append(np.c_[variance/t,meanCE/t,v/(1-.999**(age+t)),failed.astype(float),S])
    return np.stack(trajectories,1),np.stack(summaries,1),np.stack(track,1) if track else np.empty((n,0,2))


def predict(z,age):
    data={**margin_priors(z),**frozen(z,age)}
    n=len(z)
    arms=np.stack([z]*5+[reset(z)]*5,axis=1)
    laws=np.tile(np.arange(5),2)
    donor=np.full(10,-1)
    rotate=np.zeros(10,bool)
    keys=[kind+l for kind in "IZ" for l in LAWS]
    if age==8192:
        edits=[(1,3),(3,1),(4,0),(0,4),(1,3),(3,1)]
        arms=np.concatenate([arms,np.stack([reset(z)]*len(edits),axis=1)],axis=1)
        laws=np.r_[laws,[i for i,j in edits]]
        donor=np.r_[donor,[j for i,j in edits]]
        rotate=np.r_[rotate,np.arange(len(edits))>=4]
        keys+=["mL","mS","mQ","mN","shamL","shamS"]
    arms=np.concatenate([arms,np.stack([z,z]+[reset(z)]*4,axis=1)],axis=1)
    laws=np.r_[laws,5,6,5,6,5,6]
    donor=np.r_[donor,-1,-1,-1,-1,6,5]
    rotate=np.r_[rotate,np.zeros(6,bool)]
    keys+=["IA","IB","ZA","ZB","mA","mB"]
    def run(*,corr=True,feedback=True,k=len(laws)):
        a=arms[:,:k].reshape(-1,3,10)
        result=integrate(a,age,np.tile(laws[:k],n),np.tile(donor[:k],n),np.tile(rotate[:k],n),corr,feedback)
        return tuple(y.reshape(n,k,y.shape[1],-1).transpose(0,2,1,3) for y in result)
    data["model"],data["summary"],path=run()
    data["cross"]=path[:,:,[5,9]]
    data["uncorrected"],_,_=run(corr=False,feedback=False,k=10)
    data["arms"]=np.array(keys)
    return data


if __name__=="__main__":
    from study import sample,load_observed,TMP
    from trial import AGE,read_state,specs
    from time import process_time
    for age in AGE:
        s,z=sample(TMP/"dev",age)
        start=process_time()
        data=predict(z,age)
        print("age",age,"cpu",process_time()-start)
        obs,_=load_observed(TMP/"dev",age)
        ids=[list(specs(age)).index(k) for k in data["arms"]]
        W=read_state(obs)[:,:,ids,0]
        pw=geom(data["model"])[6]
        true=geom(W)[6]
        print("failed",data["summary"][:,-1,:,-2].sum(0))
        print("keys",data["arms"])
        for j in [1,3,4,6]:
            print(TAPS[j],"predicted",pw[:,j].mean((0,2)).round(5))
            print(TAPS[j],"observed ",true[:,j].mean((0,2)).round(5))
            print("rmse",np.sqrt(np.mean((true[:,j]-pw[:,j])**2,(0,2))).round(5))
            print("rms W",np.sqrt(np.mean((W[:,j]-data["model"][:,j])**2,(0,2))).round(5))
