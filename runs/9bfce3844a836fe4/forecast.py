"""An absolute displacement forecast from a fixed-state gradient covariance."""
from study import CUT,B,TMP,HERE,cohort,digest,stack,select,rng,np,cache,argparse

HALF = np.pi/64
t = np.arange(CUT,CUT+64)
lr = .04/np.sqrt(2)*(t/16384)*.01**(2*t/2**20)
B2 = sum((.1*lr[s:]@(.9**np.arange(64-s)))**2 for s in range(64))


def wedge_grad(w,k,p,x,y):
    h0,h1 = np.maximum(0,x*w[0]),np.maximum(0,x*w[1])
    z0 = np.maximum(0,y*w[0]+w[2]*h0+w[3]*h1)
    z1 = np.maximum(0,y*w[1]+w[4]*h0+w[5]*h1)
    d0,d1 = w[8:]-w[6:8]
    direction = np.where(y<x,-1.,1.)
    err = direction/(1+np.exp(np.clip(-direction*(z0*d0+z1*d1),-650,650)))
    u0,u1 = err*d0*(z0>0),err*d1*(z1>0)
    if k==0:
        a=u1*y+(h1>0)*x*(u0*w[3]+u1*w[5])
        return np.stack([u0*h0,p*a,u0*h1],axis=-1)
    a=u0*y+(h0>0)*x*(u0*w[2]+u1*w[4])
    return np.stack([u1*h1,p*a,u1*h0],axis=-1)


@cache
def rule(n):
    return np.polynomial.legendre.leggauss(n)


def polar(w,k,p,order):
    """Integrate the first column of the gradient covariance on the wedge."""
    a=w[:2]*p
    h=w[2:6].reshape(2,2)@np.maximum(0,a)
    mid=np.pi/4
    roots=[np.arctan(-b/v) for b,v in zip(h,a) if v]
    r,weights=rule(2*order)
    r=6*(1+r)
    weights=6*r*weights*np.exp(-.5*r*r)
    xi,omega=rule(order)
    bounds=sorted({mid-HALF,mid,mid+HALF,*[q for q in roots if abs(q-mid)<HALF]})
    theta=np.concatenate([.5*((lo+hi)+(hi-lo)*xi) for lo,hi in zip(bounds,bounds[1:])])
    mass=np.outer(np.outer(np.diff(bounds),omega).ravel()/(4*HALF),weights).ravel()
    assert abs(mass.sum()-1)<1e-10
    g=wedge_grad(w,k,p,p*np.outer(np.cos(theta),r).ravel(),p*np.outer(np.sin(theta),r).ravel())
    return (g[:,0]*mass)@g - (g[:,0]@mass)*(mass@g)


def contrast(w,k,p,seed,n):
    """A separate simulation over random counts and four independent pools."""
    random=rng(seed,5)
    counts=random.binomial(B,1/64,size=n)
    cuts=np.r_[0,np.cumsum(counts)]
    radius = p*random.rayleigh(size=(cuts[-1],4))
    theta = random.uniform(np.pi/4-HALF,np.pi/4+HALF,size=radius.shape)
    g=wedge_grad(w,k,p,radius*np.cos(theta),radius*np.sin(theta))
    sums=np.concatenate([np.zeros((1,4,3)),np.cumsum(g,axis=0)])
    batches=np.diff(sums[cuts],axis=0)/B
    a,b=batches[:,1]-batches[:,0],batches[:,3]-batches[:,2]
    h=np.sign(abs(a[:,0])-abs(b[:,0]))[:,None]
    raw=(a[:,0:1]*a+b[:,0:1]*b)/2
    weighted=h*(a[:,0:1]*a-b[:,0:1]*b)/2
    return np.stack([v.reshape(16,-1,3).mean(1) for v in (raw,weighted)])


def predict(meta,n):
    seed,k,p=meta['seed'],meta['k'],meta['p']
    w,_,v=meta['duo'][0]
    j,c,K=1-k,3+k,2+3*k
    den=np.sqrt(v/(1-.999**CUT))+1e-8
    basis=meta['lam']*B2/(den[[j,c]]*den[K])
    low=polar(w,k,p,24)
    high=polar(w,k,p,48)
    cov=2*high/(64*B)
    mc=contrast(w,k,p,seed,n)
    proxy=np.array([w[c],p*w[j]])/abs(w[k])
    return dict(seed=seed,cov=cov,quadrature=2*(high-low)/(64*B),mc=mc,basis=basis,
                F=basis*cov[1:],same=basis*proxy*cov[0],H=basis*mc[1,:,1:].mean(0))


def summary(f):
    print('squared momentum weights',B2,'n',len(f['seed']))
    print('quadrature mean absolute difference / mean absolute value',
          abs(f['quadrature']).mean(0)/abs(f['cov']).mean(0))
    mc=f['mc'][:,0].mean(0)
    print('MC vs quadrature means, MC standard errors',
          mc.mean(0),f['cov'].mean(0),mc.std(0,ddof=1)/4)
    print('forecast mean F,H,same; MC standard error H',f['F'].mean(0),f['H'].mean(0),
          f['same'].mean(0),(f['mc'][:,1,:,1:]*f['basis'][:,None]).mean(0).std(0,ddof=1)/4)
    print('forecast F quartiles',np.quantile(f['F'],[.25,.5,.75],axis=0))
    print('SHA256',digest(*f.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('n',type=int)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    if args.pilot:
        z=dict(np.load(TMP/'dev.npz'))
        z['duo']=z['state'][:,None]
        z['p']=z['side']
        from study import forecast
        z['lam']=np.stack([forecast(w)['lam'] for w in z['state']])
    else:
        z=cohort(dict(np.load(TMP/'panel.npz')),'main')
    f=stack([predict(select(z,i),2048) for i in range(args.n)])
    summary(f)
    if not args.pilot:
        np.savez(HERE/'predictions.npz',**f)
