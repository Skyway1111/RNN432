"""Minimal oscillations to keep the discrete Adam mode below its stability threshold."""
from track import AGE,modes,ROOT
from predict_edge import field
import numpy as np
from az import centers as c,response

def spectrum(theta,v,eta,scale):
    a,b,*_=c.coord(theta)
    H=(a+b)*c.H0
    J=c.jac(theta)[:,4:]
    D=c.FREQUENCY/(np.sqrt(v)+1.e-8)
    q,U=np.linalg.eigh((J*D[:,None,:])@J.transpose(0,2,1))
    q*=scale
    h=q.argmax(1)
    u=np.take_along_axis(U,h[:,None,None],axis=2)[...,0]
    return q.max(1)*eta*H,u,h,D,J

def surface(theta,v,eta,persist,limit,allowed,scale):
    # Input is the provisional state without high-frequency action.
    a,b,*_=c.coord(theta)
    H=(a+b)*c.H0
    J=c.jac(theta)[:,4:]
    size=H*eta
    addition=np.zeros_like(v)
    z=np.zeros((len(v),2,2))
    for _ in range(7):
        var=v+addition
        val,u,h,d,_=spectrum(theta,var,eta,scale)
        debt=np.maximum(val-limit,0.)*allowed
        if not np.any(debt>1.e-10):break
        p=((u[:,None,:]@J)[:,0])**2
        # Change v in the direction of per-parameter squared gradients in this mode.
        bstar=(1-persist)*H**2
        dd=.5*size*bstar*scale[np.arange(len(h)),h]*(p*p*d/var).sum(1)
        energy=debt/dd
        addition+=(energy*bstar)[:,None]*p
        z+=energy[:,None,None]*(u[:,:,None]*u[:,None,:])
    return v+addition,z

def evolve(start,opt,T=6144,age=AGE,block=32,beta=.9,rule='full',grid=None):
    n=len(opt)
    theta,m,v=c.pack(start,age)
    fixed=v.copy()
    lr=response.rates(2,age,T+1)
    e0=lr[0]*opt[:,6]
    scale=np.ones((n,2))
    scale[opt[:,8]==1,1]=.60
    scale[opt[:,8]==2,0]=.60
    d0,U0,_,D0,J0=spectrum(theta,v,e0,scale)
    threshold=2*(1+beta)/(1-beta)
    threshold=np.broadcast_to(np.asarray(threshold),len(m))
    times=np.where(d0>=threshold,0.,float(T+1))
    vec=U0.copy()
    weightvec=D0*(U0[:,None,:]@J0)[:,0]
    zlast=np.zeros((n,2,2))
    dprev=d0
    t=0
    curve=[]
    stamps=[]
    while t<T:
        k=min(block,T-t)
        eta=opt[:,6]*lr[t:t+k].mean()
        den=np.where(opt[:,5:6]>0,fixed,v)
        if rule=='static':
            step=V=np.zeros_like(theta)
            offset=np.zeros((n,2))
        else:
            step,V,offset,J,L=field(theta,den)
        if rule=='full':
            a,b,*_=c.coord(theta)
            force,drag=c.curvature(theta,L,zlast,(a+b)*c.H0)
            corr=c.FREQUENCY/(np.sqrt(den)+1e-8)*(force+drag)
            corr-=(L@(J@corr[:,:,None]))[...,0]
            step+=corr
        vfac=.999**k*(1-.999**(age+t))/(1-.999**(age+t+k))
        theta+=k*eta[:,None]*step
        v=vfac*v+(1-vfac)*V
        t+=k
        end=opt[:,6]*lr[t]
        d,u,_,D,J=spectrum(theta,np.where(opt[:,5:6]>0,fixed,v),end,scale)
        crossed=(d>=threshold)&(times>T)
        times[crossed]=t-k+k*(threshold[crossed]-dprev[crossed])/(d[crossed]-dprev[crossed])
        vec[crossed]=u[crossed]
        weightvec[crossed]=(D*(u[:,None,:]@J)[:,0])[crossed]
        if rule not in ('free','static') and ((d>=threshold)&(opt[:,5]==0)).any():
            v,zlast=surface(theta,v,end,vfac,threshold,opt[:,5]==0,scale)
        else:zlast=np.zeros_like(zlast)
        dprev=d
        if t>T-1024:
            curve.append([zlast.copy(),offset])
        if grid and t in grid:stamps.append((theta.copy(),v.copy()))
    C=np.mean([y for y,z in curve],axis=0)
    R=C+np.mean([z[:,:,None]*z[:,None,:] for y,z in curve],axis=0)
    return times,vec,theta,v,C,R,weightvec,stamps

