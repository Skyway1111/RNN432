"""A steep boundary with paired rows. Reuse the ordinary center integrator and drift."""
import sys
from functools import cache,partial
from unittest.mock import patch

from scipy.special import roots_genlaguerre,zeta

from twice import *

FLOOR = 3*zeta(3)-np.pi**2/3


@cache
def table():
    u,wu = roots_genlaguerre(16,.5)
    y,wy = roots_genlaguerre(32,-.5)
    b = np.sqrt(2*np.outer(u,y)).ravel()
    w = np.outer(wu,wy).ravel()*(2/np.pi)
    s = np.geomspace(1e-6,100.,3072)
    x = s[:,None]*b
    return np.r_[0,s],np.r_[0,(x/np.tanh(x)-1)@w]


def innovation(k,S,H,diag,full):
    # k=0 swap, 1 iid, 2 duplicate. Only swap has the b coth(b)-1 law.
    y = S*np.sqrt(diag)
    ordinary = H*centers.multiplier(y)-H**2*diag
    paired = H*(FLOOR/S**2)
    if full:
        paired = paired+H*np.interp(y,*table())-H**2*diag
    return np.maximum(0.,np.where(k>0,k*ordinary,paired))/1024


def covariance(theta,J,F,Q,D,eta,opts,feedback=True,*,full=True):
    a,b,_,_ = centers.coord(theta)
    S = (a+b)[:,None]
    H = S*centers.H0
    N = J[:,4:]
    M = (N*D[:,None]) @ N.transpose(0,2,1)
    L = np.linalg.solve(M,N*D[:,None]).transpose(0,2,1)
    cov = (Q-F[:,:,None]*F[:,None])/1024

    def base(k):
        u = J.copy()
        u[:,4:] *= np.sqrt(k)[:,:,None]
        u[:,:4] *= np.sqrt(np.where((k==2).all(1),2.,1.))[:,None,None]
        return u

    m,v = opts[:,:2],opts[:,2:4]
    G = base(m) @ L
    C = G.transpose(0,2,1) @ cov @ G
    Jv = base(v)
    V = (Jv*(cov@Jv)).sum(1)

    K = M*eta[:,None,None]
    T = np.zeros((len(a),4,4))
    T[:,2:,:2] = -.1*H[:,:,None]*np.eye(2)
    T[:,2:,2:] = .9*np.eye(2)
    T[:,:2] = K @ T[:,2:]
    T[:,:2,:2] += np.eye(2)
    U = np.concatenate([K,np.broadcast_to(np.eye(2),K.shape)],1)*.1
    rhs = np.concatenate([(U@C@U.transpose(0,2,1))[...,None],U[:,:,None,:]*U[:,None,:,:]],3)
    sq = T[:,:,None,:,None]*T[:,None,:,None,:]
    out = np.linalg.solve(np.eye(16)-sq.reshape(-1,16,16),rhs.reshape(-1,16,3))
    P = out.reshape(-1,4,4,3)[:,:2,:2]
    E = P[...,0]
    # Continuation from the noisy side also finds the large positive root near instability.
    diag = np.broadcast_to(.5/S**2,m.shape) if full else E.diagonal(axis1=1,axis2=2).clip(0.)
    for _ in range(32):
        add = innovation(m,S,H,diag,full)
        E = P[...,0]+(P[...,1:]*add[:,None,None]).sum(-1)
        diag = E.diagonal(axis1=1,axis2=2).clip(0.)
    V += (N**2*innovation(v,S,H,diag,full)[:,:,None]).sum(1)
    return L,E,V


def predict(states,arms=RULES,full=True,block=48):
    opts = settings(arms)
    params = np.tile(opts,(len(states),1))
    src = np.repeat(states,len(arms),axis=0)
    # Replace only the noise term. Flux, optimizer, eligibility and fallback from #1704.
    with patch.object(centers,'covariance',partial(covariance,full=full)):
        result = centers.forecast(src,AGE,params,TAPS,block=block)
    w = result.weights(src[:,0],AGE,TAPS,params[:,-1])
    err0 = sign_error(src[:,0])
    var = result.covariance.diagonal(axis1=-2,axis2=-1).clip(0.)
    sd = np.sqrt(np.maximum(var,1e-30))
    a = result.offset
    rec = (sd*np.sqrt(2/np.pi)*np.exp(-.5*(a/sd)**2)+a*centers.erf(a/(np.sqrt(2)*sd)))/(4*np.pi)
    rec = np.where(result.valid[:,None,None],rec,err0[:,None])
    def shape(x):
        return x.reshape(len(states),len(arms),*x.shape[1:])
    return dict(w=shape(w),error=shape(rec),center2=shape(var+a*a),v=shape(result.v),
                valid=shape(result.valid),stiff=shape(result.stiffness))


if __name__=='__main__':
    n = int(sys.argv[1])
    starts = np.stack([next(overlap.checkpoints(DEV+800+i,[AGE])) for i in range(n)])
    keep = [i for i,s in enumerate(starts) if overlap.eligible(s[0])]
    z = starts[keep]
    print('dev n eligible',len(z),'cpu',process_time())
    f = predict(z)
    print('closure full cpu',process_time())
    p = predict(z,full=False)
    print('closure simple cpu',process_time())
    q = [fork(starts[i],[DEV+800+i,1]) for i in keep]
    real = np.stack([measures(a)['error'][:,-1] for a,snap in q])
    w = np.stack([snap[:,-1,0] for a,snap in q])
    print('arm, real/predicted/static risk per sign in 1e-6, slope, width delta, number fallback')
    d0 = overlap.widths(z[:,0],32)[:,None]
    for i,name in enumerate(RULES):
        error = [real[:,i],f['error'][:,i,-1],p['error'][:,i,-1]]
        v = [w[:,i],f['w'][:,i,-1],p['w'][:,i,-1]]
        print(name,np.round(1e6*np.mean(error,1)).astype(int).ravel(),
              np.round([overlap.solve(t)['margin'].sum(1).mean() for t in v],2),
              np.round([(overlap.widths(t,32)-d0[:,0]).mean() for t in v],4),np.sum(~f['valid'][:,i]))
    print('CPU',process_time())
