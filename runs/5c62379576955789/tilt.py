"""Input-specific supervision alignment deduced from the global hard-choice correction."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from choice import CLIP, I, J, MU, path, raw
from triples import DEN, FIT, Results, center, digest, stamp

TRI = np.array(list(combinations(range(10),3)))
# Six monomials per triple. 0 is centered positive part, 1 centered clipped part.
TYPE = np.r_[1-np.eye(3,dtype=int),np.eye(3,dtype=int)]


def density(x):
    return MU*np.exp(-.5*x*x)


def value(x,k):
    return min(.8,max(0,x))-CLIP if k else max(0,x)-MU


def above(x,k):
    if not k:
        return density(max(x,0))-MU*ndtr(-x)
    return density(min(.8,max(x,0)))-density(.8)+.8*ndtr(-max(.8,x))-CLIP*ndtr(-x)


def integral(f):
    return quad(lambda x:f(x)*density(x),-12,12,points=[0,.8],epsabs=1e-14)[0]


def moments():
    g = np.array([[integral(lambda x:value(x,i)*value(x,j)) for j in (0,1)] for i in (0,1)])
    m = np.prod(g[TYPE[:,None],TYPE[None]],axis=-1)
    a = np.empty((6,3))
    for i,v in enumerate(TYPE):
        for j in range(3):
            p,q,r = np.roll(v,-j)
            a[i,j] = integral(lambda x:value(x,p)*above(x,q)*above(x,r)*ndtr(x)**6*(7-9*ndtr(x)))
    return m,a


def coefficients(beta):
    b = np.zeros((2,10,10,10))
    b[:,I,J] = center(beta.reshape(2,90,10))
    terms=[]
    for bank in b:
        for i in range(3):
            j,k,l = np.roll(TRI,-i,axis=1).T
            terms.append(bank[j,k]+bank[j,l])
    return np.stack(terms,axis=1)


def vector(beta,m,a):
    c = coefficients(beta)
    v = np.take_along_axis(c,TRI[:,None,:],axis=2)
    alignment = ((v+v.sum(2,keepdims=True)/7)*a).sum((1,2))
    power = (c*(m@c)).sum((1,2))
    # v is only the three named outputs. The other seven split minus their sum.
    g = np.stack([(TRI[:,1]<8)&(TRI[:,2]==i) for i in (8,9)] + [np.ones(len(TRI),bool)])
    z = g@alignment/DEN
    rms = np.sqrt(power.sum())
    return np.r_[rms,z,z/rms,(z[0]-z[1])/rms]


def check(m,a):
    rng = np.random.default_rng(1937893)
    beta = rng.standard_normal((180,10))
    x0 = rng.standard_normal((192,10))
    t = np.maximum(x0,0)
    vals = np.stack([t-MU,np.minimum(t,.8)-CLIP])
    c = coefficients(beta)
    z = np.zeros((len(x0),10))
    for ids,coefs in zip(TRI,c):
        for powers,v in zip(TYPE,coefs):
            z += vals[powers,:,ids].prod(0)[:,None]*v
    print('coefficient expansion max error',np.max(abs(z-center(raw(x0,'T')@beta))))
    np.testing.assert_allclose(z,center(raw(x0,'T')@beta),atol=1e-11)
    # Conditional posterior on the observed three, integrated in another order.
    u = qmc.Sobol(3,scramble=True,seed=1937894).random_base2(18)
    x = np.maximum(ndtri(u),0)
    f = np.stack([x-MU,np.minimum(x,.8)-CLIP])
    d = np.stack([np.prod(f[t,np.arange(len(u))[:,None],np.arange(3)],1) for t in TYPE],1)
    rank = u.argsort(1).argsort(1)
    p = np.where(rank==2,7*(1-u)*u**6,np.where(rank==1,u**7,0))
    target = d.T@p/len(x)
    gram = d.T@d/len(x)
    print('QMC basis max errors',np.max(abs(a-target)),np.max(abs(m-gram)))
    assert np.max(abs(a-target))<.0003 and np.max(abs(m-gram))<.002


def read_log(p):
    rows={}
    for line in p.read_text().splitlines():
        x = line.split()
        if x[:2]==['lesson','columns']:
            cols=x[2:]
        if len(x)>5 and x[0]=='lesson' and x[1].isdigit():
            rows[int(x[1]),x[2],int(x[3])]=dict(zip(cols,map(float,x[6:])))
    return rows


def association(b,key,x,y,cut=None):
    def corr(a,d):
        a=a-a.mean(-1,keepdims=True)
        d=d-d.mean(-1,keepdims=True)
        return np.sum(a*d,axis=-1)/np.sqrt(np.sum(a*a,axis=-1)*np.sum(d*d,axis=-1))
    est = corr(x,y)
    lo,hi = np.quantile(corr(x[b.draws],y[b.draws]),[.025,.975])
    check='' if cut is None else ('PASS' if lo>cut else 'MISS')+' >'+str(cut)
    print('correlation',key,est,lo,hi,check)


def run(log):
    m,a = moments()
    check(m,a)
    print('analytic Gram and alignment',m,a)
    if log is None:
        return
    rows = read_log(Path(log))
    def get(tag,k):
        return np.array([rows[i,tag,4096][k] for i in range(FIT)])
    b=Results(FIT)
    print('tilt columns rms I9 I10 I3 Z9 Z10 Z3 tilt')
    pred={}
    for age in (1024,4096):
        values=[]
        for i in range(FIT):
            with np.load(path(i,age,'')) as fc:
                v=vector(fc['T'],m,a)
                stamp(f'tilt {i} {age} {digest(fc["T"])}',v)
                values.append(v)
        pred[age]=np.array(values).T
        b.report(f'tilt.{age}',pred[age][-1],0. if age==4096 else None)
    tilt=pred[4096][-1]
    b.report('tilt.increase',tilt-pred[1024][-1],0.)
    z=get('N','Z9')-get('N','Z10')
    effect=sum(get('D10',k)-get('D9',k) for k in ('Z9','Z10'))
    for key,f in [('tilt',tilt),('earlier',pred[1024][-1]),('accuracy',get('N','acc')),
                  ('overall',pred[4096][-2]),('choice',get('N','choice9')-get('N','choice10'))]:
        association(b,key+'.Z',f,z,.25 if key=='tilt' else None)
        association(b,key+'.effect',f,effect,0. if key=='tilt' else None)


if __name__=='__main__':
    run(None if len(sys.argv)==1 else sys.argv[1])
