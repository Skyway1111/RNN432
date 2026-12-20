"""Equalize measured final CE within each opposed pair without observing a test prefix."""
import numpy as np
from scipy.optimize import brentq
from study import grad,norm,unit

def equalize(w,x,d,step,gradient,moves,loss):
    rr=slice(d,d+d*d)
    basis=np.linalg.qr(np.stack([step[rr],gradient[rr]],axis=1))[0]
    out=moves.reshape(len(moves)//2,2,-1).copy()
    center=out.mean(1)[0]
    right=grad(w+center,d,x)[rr]
    right-=basis@(basis.T@right)
    angles=[]; errors=[]
    for pair in out:
        base=pair[0,rr]-center[rr]
        t=unit(base)
        alt=unit(right-t*(t@right))*np.linalg.norm(base)
        def get(theta):
            plus=center.copy()
            plus[rr]+=np.cos(theta)*base+np.sin(theta)*alt
            return plus,2*center-plus
        def gap(theta):
            a,b=get(theta)
            return loss(w+a,x,d)-loss(w+b,x,d)
        # At +/- pi/2 the two arms exchange. Bracket on the half touching zero.
        l,h=(0.,np.pi/2) if gap(0)*gap(np.pi/2)<=0 else (-np.pi/2,0.)
        theta=brentq(gap,l,h,xtol=1.e-12)
        angles.append(theta)
        pair[:]=get(theta)
        errors.append(abs(gap(theta)))
    resid=np.array([np.max(abs(norm(out[:,:,rr])-norm(step[rr]))),np.ptp(norm(out[:,:,rr]-step[rr])),
                   np.max(abs((out[:,:,rr]-step[rr])@gradient[rr])),max(errors)])
    assert np.max(resid)<1.e-9,resid
    return out.reshape(moves.shape),resid,np.array(angles)
