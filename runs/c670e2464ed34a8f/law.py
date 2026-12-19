"""Pressure, integrated loss and batch-gradient noise under angularly uniform laws."""
from functools import cache
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import expit,gamma,roots_legendre,zeta

from az.native import kernel, F64, I32, INT
from trial import NODES,PROB,SIG,LAWS,TWINS,TAPS,geom,rate,twin_laws

NU=(2,1,4)
PER=256
LIMIT=16


def const(n):
    return 2*(n/4)**(n/2)/gamma(n/2)


def moment(k):
    return np.array([(4/n)**(k/2)*gamma((n+k)/2)/gamma(n/2) for n in NU]+
                    [2.**(k/2),PROB@NODES**k]+[p@(r*np.sqrt(2))**k for r,p in twin_laws(2)])


@cache
def gl(nodes):
    t,w=roots_legendre(nodes)
    return (t+1)/2,w/2


def radial(law,q):
    if law<3:
        n=NU[law]
        x,w=gl(160)
        # Concentrate nodes at r=O(1/q) for large margins.
        scale=48/(1+q)
        r=x*scale
        mass=w*scale*const(n)*r**(n-1)*np.exp(-n*r*r/4)
    elif law==3:
        r,mass=np.sqrt(2.),1.
    elif law==4:
        r,mass=NODES,PROB
    else:
        r,mass=twin_laws(2)[law-5]
        r=r*np.sqrt(2.)
    return r,mass


def ray_stats(law,q):
    z=np.asarray(q,dtype=float)[...,None]
    r,p=radial(law,z)
    g=r*expit(-z*r)
    return np.stack([(p*y).sum(-1) for y in (g,g*g,np.log1p(np.exp(-z*r)))],-1)


@cache
def factors():
    t=np.arange(PER*LIMIT+1,dtype=float)/PER
    data=[]
    for law in range(len(LAWS+TWINS)):
        vals=ray_stats(law,np.expm1(t))
        fit=CubicSpline(np.arange(len(t)),np.log(np.maximum(vals,1e-305)),axis=0)
        data.append(fit.c.transpose(1,2,0))
    fn=kernel(__file__,"sectors",(INT,INT,INT,INT,INT,I32,F64,F64,F64,F64,F64,F64),
              "-march=native","-ffast-math")
    return fn,np.ascontiguousarray(data)


@cache
def grid(nodes):
    x,w=gl(nodes)
    return np.stack([x*x,w*x/np.pi])


def sectors(ab,c,lam,law,nodes=28,only=False):
    """For each (start, sender, side, outer), six moments in (cos,sin) order."""
    fn,table=factors()
    ab,c,lam=(np.ascontiguousarray(v,dtype=float) for v in (ab,c,lam))
    law=np.ascontiguousarray(law,dtype=np.int32)
    n=len(ab)
    assert ab.shape==c.shape==lam.shape==(n,2) and law.shape==(n,)
    out=np.zeros((n,2,2,2,6))
    fn(n,nodes,PER*LIMIT,PER,int(only),law,table,grid(nodes),ab,c,lam,out)
    return out


def pressure(ab,c,lam,law,nodes=48,actual=True):
    val=sectors(ab,c,lam,law,nodes,True)[...,1,0].sum(-1)
    if actual:
        # On erroneous outer rays the CE derivative changes by exactly -E[r].
        edge=c+np.sign(SIG-c)*lam/np.where(SIG>c,ab[:,1:],ab[:,:1])
        sin_edge=edge/np.hypot(1,edge)
        wrong=np.maximum(0,np.sign(SIG-c)*(SIG/np.sqrt(2)-sin_edge))
        val-=wrong*moment(1)[law,None]/(2*np.pi)
    return val


def K(ab,c,nu):
    eta=(1-2.**(-nu))*zeta(nu+1)
    coeff=const(nu)*gamma(nu)*eta/(2*np.pi)
    s=ab.sum(1,keepdims=True)
    return coeff*(1+c*c)**((nu-2)/2)*((ab[:,::-1]/s)**nu/ab).sum(1,keepdims=True)


def metrics(z,age):
    a,p,ab,lo,hi,c,w,lam=geom(z[:,0])
    t=1/(p[:,:,None]*a[:,None,:])
    inv=np.sqrt(z[:,2,2:6].reshape(-1,2,2)/(1-.999**age))+1e-8
    metric=1/(t*t*inv).sum(1)
    proj=(t*t/inv).sum(1)/(t*t).sum(1)**2
    return ab,metric,proj


def frozen(z,age):
    """Finite force on a fixed center, and simpler scalar controls."""
    ab,metric,proj=metrics(z,age)
    n=len(z)
    rate_t=rate(np.arange(age,age+TAPS[-1]))
    tau=np.r_[0.,rate_t.cumsum()][list(TAPS)]
    c=np.broadcast_to(SIG,(n,2))
    slope=(1/ab).sum(1,keepdims=True)
    def powerlaw(nu,mobility):
        return slope*((nu+1)*K(ab,c,nu)*mobility*tau[:,None,None])**(1/(nu+1))
    power=np.stack([powerlaw(nu,metric) for nu in NU],2)
    cube=powerlaw(2,proj)
    # Damped cubic from #1636, F0 has the same steep-slope limit for all laws.
    k=K(ab,c,2)
    F0=slope*np.log(2)/(4*np.pi)
    offset=k/F0
    sat=2*slope*np.sqrt(offset)*np.sinh(np.arcsinh(1.5*tau[:,None,None]*proj*k/offset**1.5)/3.)
    # Interpolate in log(1+λ) on a 1/32 grid. Keep the true discrete .9 transient.
    N=5
    laws=np.tile(np.arange(N),n)
    ab5=ab.repeat(N,axis=0)
    c5=c.repeat(N,axis=0)
    norm=32
    table=[]
    for j in range(0,321,16):
        rows=np.arange(j,min(321,j+16))
        vals=np.repeat(np.expm1(rows[:,None]/norm),len(laws),axis=0)
        f=pressure(np.tile(ab5,(len(rows),1)),np.tile(c5,(len(rows),1)),np.repeat(vals,2,1),
                   np.tile(laws,len(rows)),nodes=36,actual=False)
        table.append(f.reshape(len(rows),-1))
    table=np.concatenate(table)
    g0=table[0].reshape(n,N,2)
    linear=tau[:,None,None,None]*slope[:,None]*metric[:,None]*g0
    col=np.arange(table.shape[1])
    table=np.log(np.maximum(table,1e-300))
    pos=np.zeros_like(table[0])
    vel=np.zeros_like(pos)
    gain=metric.repeat(N,axis=0).ravel()
    path=[np.zeros((n,N,2))]
    for step,lr in enumerate(rate_t,1):
        row=np.log1p(pos)*norm
        lower=row.astype(np.int32)
        w=row-lower
        force=np.exp((1-w)*table[lower,col]+w*table[lower+1,col])
        vel=.9*vel+.1*force
        pos+=lr*gain*vel
        if step in TAPS:
            path.append(pos.reshape(n,N,2)*slope[:,None])
    return dict(rail=np.stack(path).swapaxes(0,1),cube=cube.swapaxes(0,1),pure=power.swapaxes(0,1),
                linear=linear.swapaxes(0,1),sat=sat.swapaxes(0,1),g0=g0,metric=metric,proj=proj)


def margin_priors(z):
    a,p,ab,l,h,c,w,lam=geom(z[:,0])
    n=len(z)
    laws=np.tile(np.arange(5),n)
    aa,cc,ll=[v.repeat(5,axis=0) for v in (ab,c,lam)]
    natural=pressure(aa,cc,ll,laws)
    zero=pressure(aa,cc,np.zeros_like(ll),laws)
    asympt=np.stack([K(ab,c,nu)/lam**nu for nu in NU],1)
    return dict(pI=natural.reshape(n,5,2),pZ=zero.reshape(n,5,2),asympt=asympt)


if __name__=="__main__":
    from study import sample,load_observed,TMP
    from trial import AGE,read_state
    print("means",moment(1),"seconds",moment(2))
    for age in AGE:
        seeds,z=sample(TMP/"dev",age)
        print(age,seeds)
        m=margin_priors(z)
        s=frozen(z,age)
        raw,_=load_observed(TMP/"dev",age)
        obs=geom(read_state(raw)[...,0,:])[6]
        C=obs[:,:,10:15]
        print("pressure",np.median(m["pI"]/m["pI"][:,:1],axis=(0,2)))
        print("zero",np.median(m["pZ"]/m["pZ"][:,:1],axis=(0,2)))
        print("prior",np.median(m["asympt"]/m["pI"][:,:3],axis=(0,2)))
        print("forecast",s["rail"].mean((0,3)))
        print("ground",C.mean((0,3)))
        print("rail error",np.mean((s["rail"]-C)**2,(0,3))[1:]/np.mean(C*C,(0,3))[1:])
