"""Independent quadrature in physical angles and radii, plus scale-limit checks."""
import argparse
import numpy as np
from scipy.special import expit, roots_legendre, gamma
from scipy.integrate import quad

from trial import TMP,SIG,AGE,geom,reset,NODES,PROB,twin_laws
from law import K,pressure
from study import sample


def weights(nx=156):
    a,b=roots_legendre(nx)
    u=(a+1)/2
    r=15*u**4
    w=30*b*u**3
    p=np.stack([(2*(k/4)**(k/2)/gamma(k/2))*r**(k-1)*np.exp(-k*r*r/4)*w for k in (2,1,4)])
    r=np.r_[r,np.sqrt(2.),NODES,*[q*np.sqrt(2) for q,wt in twin_laws(2)]]
    probs=np.zeros((7,len(r)))
    probs[:3,:nx]=p
    probs[3,nx]=1.
    probs[4,nx+1:nx+4]=PROB
    for i,(q,wt) in enumerate(twin_laws(2)):
        probs[5+i,nx+4+2*i:nx+6+2*i]=wt
    return r,probs


def radii(q,r,p):
    a=np.ravel(q)
    loss=[]; errors=[]
    for start in range(0,len(a),2048):
        m=a[start:start+2048,None]*r
        loss.append(np.logaddexp(0.,-m)@p.T)
        errors.append((expit(-m)*r)@p.T)
    return tuple(np.concatenate(y).reshape(*q.shape,len(p)) for y in (loss,errors))


def reference(w,nn=88):
    """Split the real gates and label. Use original logits and differentiated weights."""
    rad,pr=weights()
    arg,wt=roots_legendre(nn)
    out=np.zeros((len(w),7,2))
    loss=np.zeros_like(out)
    for j in range(2):
        mag=np.abs(w[:,j:j+1])
        intercept=w[:,2+j:6:2]*mag
        gates=np.arctan(-intercept/w[:,:2])
        edges=np.sort(np.c_[gates,np.tile([-np.pi/2,np.pi/2,SIG[j]*np.pi/4],(len(w),1))],axis=1)
        # Quadratic clustering around either gate.
        v=np.pi*(arg+1)/2
        t=edges[:,:-1,None]+np.diff(edges)[:,:,None]*(1-np.cos(v))/2
        measure=np.diff(edges)[:,:,None]*wt*np.sin(v)/8
        t=t.reshape(len(w),-1)
        measure=measure.reshape(t.shape)
        x=SIG[j]*np.cos(t)
        y=np.sin(t)
        first=np.maximum(0,x[:,:,None]*w[:,None,:2])
        last=np.maximum(0,y[:,:,None]*w[:,None,:2]+first@w[:,2:6].reshape(-1,2,2).transpose(0,2,1))
        logits=last@w[:,6:].reshape(-1,2,2).transpose(0,2,1)
        lab=np.where(y<x,1.,-1.)
        ce,er=radii(lab*(logits[:,:,1]-logits[:,:,0]),rad,pr)
        d=(w[:,8:]-w[:,6:8])
        tangent=1/(mag*abs(d))
        dld=((last>0)*d[:,None,:]*tangent[:,None,:]).sum(-1)*first[:,:,j]
        # The two terms cancel exactly on the overlap. Roundoff there can
        # exceed the exponentially small saturated shell signal.
        dld[(last>0).sum(2)==2]=0.
        out[:,:,j]=np.einsum("ij,ijm->im",measure*lab*dld,er)
        loss[:,:,j]=np.einsum("ij,ijm->im",measure,ce)
    return out,loss


def one_check(z):
    w=z[:,0]
    measured,loss=reference(w)
    a,p,ab,l,h,c,wid,lam=geom(w)
    n=len(w)
    raw=pressure(ab.repeat(7,0),c.repeat(7,0),lam.repeat(7,0),np.tile(np.arange(7),n),
                 nodes=48).reshape(n,7,2)
    diff=np.abs(measured-raw)
    return np.stack([diff.max((0,2)),(diff/np.maximum(abs(measured),1e-24)).max((0,2))])


def difference(z,eps=2e-4):
    w=z[:,0].copy()
    a,p,ab,l,h,c,wid,lam=geom(w)
    T=(1/(p[:,:,None]*a[:,None,:])).reshape(-1,4)
    grad,_=reference(w)
    w[:,2:6]+=eps*T
    _,up=reference(w)
    w[:,2:6]-=2*eps*T
    _,down=reference(w)
    return abs((down-up)/(2*eps)-grad).max((0,2))


def exact_angular(ab,c,lam,law):
    """Change variable v=λ/|tan θ−c|, no numerical angular narrowing."""
    r,p=weights(240)
    def one(d,e,sign):
        def integrand(v):
            q=np.hypot(1+sign*c*v/lam,v/lam)
            return v/q**3*((r*expit(-r*((d+v)/q)))@p[law])
        return quad(integrand,0,e,epsabs=1e-150,epsrel=1e-9,limit=200)[0]
    return (one(ab[0],ab[1],1)+one(ab[1],ab[0],-1))/(2*np.pi*lam**2)


def limits():
    print("K=power coefficient for 1<<λ<<min(A,B). Rows show Fλ^nu/K, shell F/Fclose.")
    for ab in ([60.,40.],[6e4,4e4]):
        for lam in (1.,4.,16.,64.,256.):
            # Use the angle rule here. For the narrowest asymptotes compare a scaled coordinate.
            g=pressure(np.tile(ab,(4,1)),np.ones((4,2)),np.full((4,2),lam),np.arange(4),nodes=640,actual=False)[:,0]
            mk=[K(np.atleast_2d(ab),np.ones((1,2)),n)[0,0] for n in (2,1,4)]
            shell=sum(np.log1p(np.exp(-lam*sum(ab)/e))/d for d,e in zip(ab,ab[::-1]))/(4*np.pi)
            print(ab,lam,"N L H",g[:3]*lam**np.array([2,1,4])/mk,"S",g[3]/shell)
    print("Width exceeds fixed slopes. λ² F normalized by large-width coefficient. A=18 B=12.")
    for lam in (3,12,120,1e4,1e6):
        vals=[]
        for law in range(7):
            limit=exact_angular([18,12],1.,1e12,law)*1e24
            vals.append(exact_angular([18,12],1.,lam,law)*lam**2/limit)
        print(lam,np.array(vals))
    print("Normal constants at c=1 A=60 B=40",*[K(np.array([[60,40]]),np.ones((1,2)),n)[0,0] for n in (2,1,4)])


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--folder",default="held")
    arg.add_argument("--limit",type=int,default=512)
    opt=arg.parse_args()
    print("Quadrature independent of training and predictor tables. Columns N L H S Q A B.")
    for age in AGE:
        seeds,z=sample(TMP/opt.folder,age)
        z=z[:opt.limit]
        for key,zz in (("intact",z),("zero",reset(z))):
            values=np.array([one_check(zz[i:i+16]) for i in range(0,len(z),16)])
            print("age",age,key,len(z),"maximum force errors (abs, rel with floor 1e-24)",
                  values.max(0),"finite difference absolute up to 6 starts, eps 2e-4 & 4e-6",difference(zz[:6]),difference(zz[:6],4e-6),flush=True)
    limits()


if __name__=="__main__":
    main()
