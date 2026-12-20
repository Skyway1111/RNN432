"""Probability that a + b*D + s*Z > 0, D Exp(3), Z iid normal."""
import numpy as np
from scipy.special import ndtr,erfcx

def win(a,b,s):
    a,b,s=np.broadcast_arrays(*[np.asarray(z,float) for z in (a,b,s)])
    assert np.all(s>=0)
    neg=b<0
    a=np.where(neg,-a,a)
    b=abs(b)
    t=np.divide(a,s,out=np.zeros_like(a),where=s>0)
    u=np.where(s>0,ndtr(t),np.where(a>0,1.,0.))
    moving=b>0
    plain=moving & (s==0)
    u[plain]=np.exp(3*np.minimum(a[plain],0)/b[plain])
    mask=moving & (s>0)
    x=t[mask]
    q=3*s[mask]/b[mask]
    y=x+q
    add=np.empty_like(y)
    left=y<0
    add[left]=np.exp(q[left]*(x[left]+q[left]/2))*ndtr(-y[left])
    add[~left]=.5*np.exp(-.5*x[~left]**2)*erfcx(y[~left]/np.sqrt(2))
    u[mask]+=add
    return np.where(neg,1-u,u)

def piece(a,b,s,d,e):
    # intercept at d, slope per unit width.
    u=np.exp(-3*d)*win(a,b,s)
    if e!=np.inf:u-=np.exp(-3*e)*win(a+b*(e-d),b,s)
    return u

def check():
    from scipy.integrate import quad
    rng=np.random.default_rng(5698999)
    a,b=rng.normal(size=(2,128));s=np.exp(rng.normal(size=128)*2)
    b[:6]=[0.,1.e-14,-1.e-14,0.,3.5,-9.]
    a[:6]=[0.,-8.,9.,-.01,1.,1.]
    ref=[]
    for x,y,v in zip(a,b,s):
        m=max(0.,min(16.,-x/y)) if y!=0 else 0.
        points=[m+q*v/abs(y) for q in (-8,-1,0,1,8)] if y!=0 else []
        ref.append(quad(lambda d:3*np.exp(-3*d)*ndtr((x+y*d)/v),0,16,points=points,epsabs=1.e-13,epsrel=1.e-13)[0])
    p=win(a,b,s)
    np.testing.assert_allclose(p,ref,atol=1.e-11,rtol=0)
    np.testing.assert_allclose(win(a,-b,s)+win(-a,b,s),1.,atol=1e-13,rtol=0)
    q=piece(a,b,s,0,.08)+piece(a+.08*b,b,s,.08,.32)+piece(a+.32*b,b,s,.32,np.inf)
    np.testing.assert_allclose(p,q,atol=1e-13,rtol=0)
    np.testing.assert_allclose(win([-1.,1.,1.,-1.,0.,0.],[3.,3.,-3.,-3.,1.,-1.],0.),[np.exp(-1),1.,-np.expm1(-1),0.,1.,0.])
    print('win vs quad',np.max(abs(p-ref)))
if __name__=='__main__':check()
