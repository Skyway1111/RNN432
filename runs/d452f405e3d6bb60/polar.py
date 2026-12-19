"""Conditional decision forecast using five moving coordinates and three fixed strong weights."""
from growth import *
from scipy.special import expit


@cache
def radius():
    x,w=np.polynomial.legendre.leggauss(128)
    r=6*(x+1)
    mass=6*w*r*np.exp(-.5*r*r)
    y=np.arange(-4095,4096)/4096
    b=y/(1-abs(y))
    first=r*expit(b[:,None]*r)
    return np.vstack([[0.,0.],np.column_stack([first@mass,(first*first)@mass]),[np.sqrt(np.pi/2),2.]])


@cache
def kernel_polar():
    radius()
    return kernel(__file__,'polar',(INT,INT,INT,INT,INT,F64,F64,F64),'-march=native','-ffast-math')


def canonical(state,j,p):
    k=1-j
    z=state[:,[j,2+2*k+j,2+3*j,2+2*j+k,8+j,k,2+3*k,8+k]].copy()
    z[0,[4,7]]-=state[0,[6+j,6+k]]
    z[:2,[0,4,5,7]]*=p
    return z


def physical(z,j,p):
    k=1-j
    w=np.zeros(z.shape[:-1]+(10,))
    w[...,[j,2+2*k+j,2+3*j,2+2*j+k,8+j,k,2+3*k,8+k]]=z
    w[...,[j,k,8+j,8+k]]*=p
    return w


def polar(item,evt,stop,site=0,model=5,n=512):
    j,p=int(item['j']),int(item['p'])
    z=canonical(evt['state'],j,p)
    out=np.empty((n,8))
    kernel_polar()(n,int(evt['t']),int(stop),site,model,radius(),z,out)
    assert np.isfinite(out).all()
    return out
