"""Recount the immediate interaction by integrating all possible final inputs."""
import sys
import time

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from experiments.reversal import advance
from forecast import ARMS
from pack import gather,load
from report import Results
from score import unpack
from spec import HERE,INDEX,PILOT,TEST

CELLS = [('T',0)]+[(a+'C',t) for t in (1,64) for a in ('AMVBm' if t==1 else 'AMVB')]


def phi(x):
    return np.exp(-.5*x*x)/np.sqrt(2*np.pi)


def hinge(m,s,k):
    """[L int_M^inf - H int_-inf^S] (x-k)+ dPhi(x), divided by H+L."""
    h,l = ndtr(-m),ndtr(s)
    top = l*(phi(k)-k*ndtr(-k))
    middle = l*(phi(m)-k*h)
    bottom = l*phi(m)+h*(phi(s)-phi(k)-k*ndtr(k))
    return np.where(k>=m,top,np.where(k<=s,bottom,middle))/(h+l)


def prefixes():
    x = np.random.default_rng(TEST+40).normal(size=(32768,9))
    for a in np.split(x,8):
        r = np.arange(len(a))
        j,i = a.argsort(1)[:,-2:].T
        b = a.copy()
        b[r,j],b[r,i] = a[r,i],a[r,j]
        yield np.stack([a,b]),i,j,a[r,i,None],a[r,j,None]


def integrate(flat,design):
    w = unpack(flat)
    total = []
    for x,i,j,m,s in design:
        h = advance(w,np.zeros((*x.shape[:2],16)),x)
        r = h@w.Wh.T
        k = np.divide(-r,w.Wi,out=np.zeros_like(r),where=w.Wi!=0)
        # (k-x)+ and (x-k)+ differ by k-x. Its order-by-branch contrast is zero.
        a,b = hinge(m,s,k)
        read = w.Wo[i]-w.Wo[j]
        total.append(np.einsum('ni,ni,i->',a-b,read,abs(w.Wi))/(2*len(i)))
    return np.mean(total)


def check():
    err = 0.
    for m,s,r1,r2,w in np.random.default_rng(PILOT).normal(size=(256,5)):
        m,s = max(m,s),min(m,s)
        h,l = ndtr(-m),ndtr(s)
        u,v = -r1/w,-r2/w
        def interval(left,right):
            grid = [left]+sorted(x for x in (u,v) if left<x<right)+[right]
            def integrand(x):
                return (max(r1+x*w,0)-max(r2+x*w,0))*phi(x)
            return sum(quad(integrand,a,b,epsabs=1e-13,epsrel=1e-13)[0] for a,b in zip(grid,grid[1:]))
        direct = (l*interval(m,np.inf)-h*interval(-np.inf,s))/(h+l)
        formula = abs(w)*(hinge(m,s,u)-hinge(m,s,v))
        err = max(err,abs(direct-formula))
    print('256 signed hinge tests vs explicit quadrature, peak abs',err)
    assert err<1e-11


def run(data):
    design = list(prefixes())
    values = []
    for i,seed in enumerate(data['seeds']):
        start = time.process_time()
        rows = [data['src'][i,0]]+[data['w'][i,INDEX[key]] for key in CELLS[1:]]
        values.append([integrate(w,design) for w in rows])
        if i%8==7 or i+1==len(data['seeds']):
            print('through seed',seed,'last start CPU',time.process_time()-start)
    return np.array(values)


def report(z,y):
    r = Results(z)
    def val(a,t=1):
        return y[:,CELLS.index((a+'C',t))]
    print('Alternate Dloss, 32768 prefixes PCG64 962140, no final input sampling')
    for a,b in [('M','A'),('m','A'),('M','B')]:
        effect = val(a)-val(b)
        r.show('integrated +1 '+a+'-'+b,effect,'>')
        r.show('integrated minus sampled +1 '+a+'-'+b,effect-r.delta(a+'C',b+'C',1,'Dloss'))
    r.show('integrated 64 minus v',.5*(val('A',64)+val('M',64)-val('V',64)-val('B',64)),'>')
    pred = z['pred'][:,ARMS.index('M'),0]-z['pred'][:,0,0]
    truth = val('M')-val('A')
    scalar = (val('A')-y[:,0])*(r.log('MC',1,'path')/r.log('AC',1,'path')-1)
    r.show('integrated gain vs zero',truth**2-(truth-pred)**2,'>')
    r.show('integrated gain vs length',(truth-scalar)**2-(truth-pred)**2,'>')


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='report':
        report(load(),np.load(HERE/'integrated.npy'))
    else:
        check()
        result = run(gather(1) if mode=='check' else load())
        if mode=='prepare':
            np.save(HERE/'integrated.npy',result)
        elif mode=='audit':
            np.testing.assert_allclose(result,np.load(HERE/'integrated.npy'),rtol=1e-12,atol=1e-12)
            print('All final-input integrals reproduced')
