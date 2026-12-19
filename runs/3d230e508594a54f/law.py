"""Covariances at actual incoming states, integrating all group orientations analytically."""
from functools import cache

import numpy as np
from scipy.special import expit

from az.native import kernel, INT, F64
from common import HERE, CUT, B, stack, save, rng, take, old, cohort, rates, paired, time
from redraw import library, conditional, WIDTH
from audit import numpy_gradient

SHIFT = np.array([[0,1,2,3],[3,2,1,0],[1,0,3,2],[2,3,0,1]])


@cache
def frozen():
    return kernel(HERE/'moments.cpp','frozen',(INT,F64,F64,F64),
                  '-march=native','-ffast-math','-fopenmp-simd')


@cache
def gl(n):
    return np.polynomial.legendre.leggauss(n)


def angular(w,k,p,n):
    """Per-row angular/Rayleigh integration. Split both gates and the label."""
    a = w[:2]*p
    r = w[2:6].reshape(2,2)
    c = r@np.maximum(0,a)
    mid = np.pi/4
    knots = sorted({mid-WIDTH,mid,mid+WIDTH,
                    *(np.arctan(-ci/ai) for ai,ci in zip(a,c)
                      if ai!=0 and abs(np.arctan(-ci/ai)-mid)<WIDTH)})
    node,wt = gl(n)
    theta = np.concatenate([.5*(t+u+(u-t)*node) for t,u in zip(knots,knots[1:])])
    angle_mass = np.outer(np.diff(knots),wt).ravel()/(4*WIDTH)
    node,wt = gl(2*n)
    rad = 6*(1+node)
    mass = np.outer(angle_mass,6*wt*rad*np.exp(-.5*rad**2)).ravel()
    assert abs(mass.sum()-1)<1.e-11
    x = np.outer(np.cos(theta),rad).ravel()
    y = np.outer(np.sin(theta),rad).ravel()
    h = x[:,None]*np.maximum(0,a)
    f = np.maximum(0,h@r.T+y[:,None]*a)
    d = p*(w[8:]-w[6:8])
    t = np.where(y<x,-1.,1.)
    dl = t*expit(t*(f@d))
    j = 1-k
    u = dl*(f[:,k]>0)*d[k]
    ga = dl*(f[:,j]>0)*d[j]*(y+(a[j]>0)*r[j,j]*x)+(a[j]>0)*r[k,j]*u*x
    g = np.column_stack([u*h[:,k],ga,u*h[:,j]])
    centered = g-mass@g
    return (mass*centered[:,0])@centered/(64*B), np.sum(mass*(f[:,j]>0))


def parameters(row):
    p,k = row['p'],row['k']
    w,m,v = row['state']
    sites = [2+3*k,1-k,3+k]
    signs = np.array([1,p,1])
    m,v = m[sites]*signs,v[sites]
    if np.any(v<=0):
        raise ValueError((row['seed'],'zero denominator',v))
    d = np.sqrt(v/(1-.999**CUT))+1.e-8
    lam = [w[3+k],p*w[1-k]]/abs(w[k])*np.sqrt(v[0]/v[1:])
    return sites,signs,m,v,d,lam


def predict(row):
    w = row['state'][0]
    k,p = row['k'],row['p']
    _,_,m,v,d,lam = parameters(row)
    sigma,active = angular(w,k,p,48)
    half = angular(w,k,p,24)[0]
    delta = .5*(1-1/B)*sigma[1:]**2
    inv = .001**2*delta/(4*.999**2*v[0]*v[1:])
    fourth = 6*delta*lam**2/(d[0]*d[1:])**2
    proxy = np.array([w[3+k],p*w[1-k]])/abs(w[k])
    return dict(seed=row['seed'],sigma=sigma,delta=delta,inv=inv,fourth=fourth,
                active=active,error=half-sigma,proxy=proxy,v=v,lam=lam)


def coefficients(n):
    t = np.arange(n)
    b = .1*np.where(t[:,None]>=t,.9**(t[:,None]-t),0)
    w = rates(CUT+t)@b
    return np.array([sum(w*w),sum(w**4)])


def panel(row,n):
    """Four possible native orientations, all retaining the correct common exterior."""
    seed,k,p = row['seed'],row['k'],row['p']
    w = row['state'][0]
    sites,signs,*_ = parameters(row)
    x = rng(seed,71).standard_normal((n,2,B))
    cuts = np.empty(n+1,np.int32)
    idx = np.empty(n*B,np.int32)
    size = library()[0](n,p,x,cuts,idx)
    idx = idx[:size]
    fresh = conditional(p,rng(seed,72),size)
    orig = np.stack([x.ravel()[idx],x.ravel()[idx+B]])
    base = np.zeros((n,10))
    frozen()(n,w,x,base)
    if n<=1024:
        check = numpy_gradient(w,x[0]).mean(0)
        np.testing.assert_allclose(check,base[0],atol=1e-13,rtol=1e-12)
    base = base[:,sites]*signs
    delta = (numpy_gradient(w,fresh)[:,sites]-numpy_gradient(w,orig)[:,sites])*signs/B
    group = rng(seed,73).integers(2,size=size)
    code = 2*(idx//(2*B))+group
    u,v = np.stack([np.bincount(code,d,minlength=2*n) for d in delta.T],1).reshape(n,2,3).transpose(1,0,2)
    return np.stack([base,base+u,base+v,base+u+v],1)


def interaction(values):
    return (values[:,0]+values[:,3]-values[:,1]-values[:,2])/4


def shift(values):
    x = interaction(values)
    return 2*x[:,:1]*x[:,1:]


def simulate(row,n):
    _,_,m,v,d,lam = parameters(row)
    g = panel(row,n)
    direct = shift(g*g)
    raw = shift(g)
    eff = np.sqrt(.999*v/(1-.999**(CUT+1)))+1.e-8
    inv = eff/(np.sqrt((.999*v+.001*g**2)/(1-.999**(CUT+1)))+1.e-8)
    disp = -rates(CUT)*(.9*m+.1*g)*inv/eff
    changed = shift(disp)
    s = disp.std((0,1))
    norm = s[:1]*s[1:]
    # Independent sum over all four native orientations and both choices of each toggle.
    r2, r4, square = [], [], []
    for ids in SHIFT:
        a = g[:,ids,:1]
        b = g[:,:,1:]
        tangent = b/d[1:]-lam*a/d[0]
        r2.append((tangent**2).mean(1))
        r4.append((tangent**4).mean(1))
        square.append(((a*b)**2).mean(1))
    def contrast(x):
        return .5*(x[0]+x[1]-x[2]-x[3])
    exact = 6*direct*lam**2/(d[0]*d[1:])**2
    def err(x):
        return abs(x).max(0)
    check = np.stack([err(contrast(square)-direct),err(contrast(r4)-exact),err(contrast(r2)),err(raw)])
    stats = np.stack([direct,shift(inv),changed,changed/norm,contrast(r4),
                      (r2[2]+r2[3])*.5,(r4[2]+r4[3])*.5],1)
    return dict(seed=row['seed'], mc=stats.reshape(16,n//16,*stats.shape[1:]).mean(1),
                maxerr=check, norm=norm)


def gather(n, count, dev=False):
    z = old(n) if dev else cohort(n)
    rows = [take(z,i) for i in range(n)]
    frozen()
    library()
    tick = time.process_time()
    pred = stack(list(paired(predict,rows)))
    print('pred CPU',time.process_time()-tick,flush=True)
    if not dev:
        save('polar',pred)
    result = stack(list(paired(lambda row:simulate(row,count),rows)))
    if not dev:
        save('noise',result)
    print('prediction and simulation total CPU',time.process_time()-tick,flush=True)
    if dev:
        print('max error',result['maxerr'].max(0))
        print('MC/polar aggregate',result['mc'].mean((0,1))[[0,1,4]]/
              np.stack([pred[x].mean(0) for x in ('delta','inv','fourth')]))


def dynamic_check(row):
    """Independent frozen convolution. Conditional moments are multiplied one step at a time."""
    import math
    _,_,_,_,d,lam = parameters(row)
    g = panel(row,64)
    rate = rates(CUT+np.arange(64))
    displacement = []
    for length in (1,8,64):
        coeff = .1*np.array([sum(.9**(t-s)*rate[t] for t in range(s,length))
                            for s in range(length)])
        moments = []
        for masks in (SHIFT[:2],SHIFT[2:]):
            result = np.zeros((5,2))
            result[0] = 1
            for weight,sample in zip(coeff,g):
                residual = weight*(sample[None,:,1:]/d[1:]-sample[masks,:1]*lam/d[0])
                local = [(residual**j).mean((0,1)) for j in range(5)]
                result = np.stack([sum(math.comb(h,i)*result[h-i]*local[i] for i in range(h+1))
                                   for h in range(5)])
            moments.append(result)
        delta = moments[0]-moments[1]
        power = 6*lam**2/(d[0]*d[1:])**2
        expected = power*((coeff**4)@shift(g[:length]**2))
        assert np.allclose(delta[:4],0,atol=1e-13)
        np.testing.assert_allclose(delta[4],expected,atol=1e-16,rtol=1e-10)
        displacement.append(np.abs(delta[4]-expected))
    return np.array(displacement)


if __name__=='__main__':
    import sys
    gather(int(sys.argv[1]),int(sys.argv[2]),'--dev' in sys.argv)
