"""Exact d=4 shift register embedded in d=16. No quadrature in the main reference."""
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad_vec
from law import rng
from predict import forecast,bands
from rival import shadow


def shift(sign):
    a=np.zeros(16);a[:2]=[1,-1]
    r=np.zeros((16,16));r[2,0]=r[3,1]=1
    o=np.zeros((10,16));o[9,:2]=a[:2];o[4,2:4]=sign*a[:2]
    return np.concatenate([a,r.ravel(),o.ravel()])


def exact(ctx,sign):
    a,b,t=ndtr(ctx[:3])
    def value(u):
        v=u if sign==1 else 1-u
        return np.array([min(b,v)*(v>.5),max(0.,a-max(b,.5,v)),max(0.,.5-a)*(v<.5)])
    cuts=np.unique(np.clip([0,.5,a,b,1-a,1-b,t],0,t))
    # Given slot Q=8, U=Phi(x_9) has density 6u^5/t^6. Unconditionally it is uniform.
    out=np.zeros((2,3))
    for l,r in zip(cuts,cuts[1:]):
        left=(2*l+r)/3;right=(l+2*r)/3
        slope=(value(right)-value(left))/(right-left)
        base=value(left)-slope*left
        for j,k in enumerate([1,6]):
            out[j]+=base*((r/t)**k-(l/t)**k)+slope*(r*(r/t)**k-l*(l/t)**k)*k/(k+1)
    def physical(z):
        x=sign*z
        lower=ndtr(min(ctx[1],x)) if x>0 else 0.
        mid=max(0.,ndtr(ctx[0])-ndtr(max(ctx[1],0.,x)))
        high=max(0.,.5-ndtr(ctx[0])) if x<0 else 0.
        f=np.exp(-.5*z*z)/(np.sqrt(2*np.pi)*t)
        return np.outer([f,6*f*(ndtr(z)/t)**5],[lower,mid,high])
    q=quad_vec(physical,-np.inf,ctx[2],epsabs=1.e-12,epsrel=1.e-12,
               points=[0,sign*ctx[0],sign*ctx[1]])[0]
    np.testing.assert_allclose(q,out,atol=2e-12,rtol=1e-13)
    return np.array([*(5*[(6*out[0]-out[1])/5]),out[1]])


def test():
    vals=np.sort(rng(5669001).normal(size=(32,3)),axis=-1)[:,::-1]
    ctx=np.c_[vals,np.tile([0.,4.,7.],(len(vals),1))]
    p=bands(ctx)
    for sign in [1,-1]:
        truth=np.array([exact(z,sign) for z in ctx])
        y=truth.sum(2)
        print('Tiny signed delay',sign,'true probability range',y.min(),y.max(),'quadrature agreement <2.1e-12')
        print('method, RMSE context, RMSE slot, max context error')
        for name in ['anchor','cheap','shadow','instant','no_q','two','four','six','full','trace','local_mask']:
            a,_=shadow(shift(sign),ctx) if name=='shadow' else forecast(shift(sign),ctx,name)
            if name=="six": saved=a
            err=np.einsum('nqi,ni->nq',a,p)-y
            print(name,*[f'{v:.8g}' for v in (np.mean(err.mean(1)**2)**.5,np.mean(err**2)**.5,abs(err.mean(1)).max())])
        i=np.argmax(abs(y[:,5]-y[:,0]))
        print('largest slot effect truth and six',vals[i],y[i,[0,5]],np.einsum('qi,i->q',saved[i,[0,5]],p[i]))


if __name__=='__main__':test()
