"""Signed label pressure on one recurrent row, integrating out x_10."""
import numpy as np
from scipy.special import ndtr, expit, logsumexp

from model import RNG, hidden, matrices


def contrast(q, h, u, sgn, ca, cb):
    # Survival probabilities at S, M and T (q >= h). Other side by centering.
    c=q-h
    up = np.where(u>h, h*np.maximum(q-u,0), c*u)/q
    down = np.where(u<q, (1-q)*np.maximum(u-h,0), c*(1-u))/(1-h)
    return sgn*ca*up,-sgn*cb*down


def row_inputs(w,x,j):
    a,r,o=matrices(w)
    states,logits=hidden(w,x)
    z=states[9]
    prefix=x[:,:9]
    hi=prefix.argsort(1,kind="stable")[:,[-2,-1]]
    q,h=ndtr(-np.take_along_axis(prefix,hi,axis=1)).T
    cb,ca=(o[hi,j]-o[9,j]).T
    threshold=-(z@r[j])/a[j]
    up,down=contrast(q,h,ndtr(-threshold),np.sign(a[j]),ca,cb)
    return z, threshold,q,h,np.stack([up,down]),logits


def pressure(s,j,x,age=8192):
    """Two alternatives to the evolving network: constant force or binary feedback."""
    a,r,o=matrices(s[0])
    z,t,q,h,coef,logits=row_inputs(s[0],x,j)
    da=a[j]
    v=o[:9,j].mean()-o[9,j]
    force=coef@z/len(z)
    # The binary model replaces all old-slot readouts by their mean.
    # Keeping the other gates fixed, changing the one activation shifts its log odds.
    y=x[:,9]
    at=da*(y-t)
    odds=logits[:,9]-logsumexp(logits[:,:9],axis=1)
    baseline=expit(odds)*(at>0)
    initmass=np.clip(q-ndtr(-t),0,q-h)
    plain=force
    states=np.zeros((4,16))
    m=np.zeros_like(states)
    var=np.broadcast_to(matrices(s[2])[1][j],states.shape).copy()
    for step in range(age,age+64):
        u=states[2:]@z.T
        e=ndtr(-t+u/da)
        U,D=contrast(q,h,e,np.sign(da),v,v)
        correction=np.stack([U[0],D[1]])
        change=expit(odds-v*(np.maximum(at+u,0)-np.maximum(at,0)))*(at+u>0)-baseline
        middle=np.sign(da)*(initmass-np.clip(q-e,0,q-h))
        live=(correction+v*(middle-change))@z/len(z)
        g=np.concatenate([plain,live])
        m=.9*m+.1*g
        var=.999*var+.001*g*g
        lr=.01*min(step/16384,1)*max(.01,.01**(2*step/1048576))
        states-=lr*m/(np.sqrt(var/(1-.999**(step+1)))+1e-8)
    return force,states
