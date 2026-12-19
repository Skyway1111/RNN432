"""Independent finite-batch variance check for the frozen complement contrast."""
import sys
import numpy as np
from scipy.special import expit
from common import B,CUT,take,load,save,cohort,paired,digest,rates,time
from law import parameters,coefficients
from redraw import conditional


def sample(row,n):
    gen = np.random.Generator(np.random.Philox([int(row['seed']),105]))
    count = gen.binomial(B,1/64,64*n)
    idx = np.repeat(np.arange(64*n),count)
    size = len(idx)
    w = row['state'][0]
    k,p = row['k'],row['p']
    x,y = conditional(1,gen,2*size)
    a = w[:2]*p
    d = p*(w[8:]-w[6:8])
    assert a.min()>0
    c = w[2:6].reshape(2,2)@a
    j = 1-k
    assert np.all(c[j]*x+a[j]*y<=0)
    h = c[k]*x+a[k]*y
    t = np.where(y<x,-1.,1.)
    g = (h>0)*t*expit(t*d[k]*h)*d[k]*a[k]*x
    delta = (g[size:]-g[:size])/(2*B)
    s = np.arange(64)
    coeff = .1*(rates(CUT+s)@np.where(s[:,None]>=s,.9**(s[:,None]-s),0))
    r = np.repeat(gen.integers(2,size=64*n),count)*2-1
    u = gen.integers(2,size=size)*2-1
    def half(sign):
        per = np.bincount(idx,delta*sign,minlength=64*n)
        return per.reshape(n,64)@coeff
    _,_,_,_,D,lam = parameters(row)
    q = (half(r)**2-half(u)**2)[:,None]*(lam/D[0])**2
    # Absolute interaction powers for X with wedge gradient rho times the self gradient.
    a = 2*delta**2
    s1,s2,s3 = [np.bincount(idx,a**i,minlength=n*64) for i in (1,2,3)]
    e2 = (s1**2-s2)/2
    e3 = (s1**3-3*s1*s2+2*s3)/6
    moments = np.column_stack([e2,2.25*e3]).reshape(n,64,2).mean(1)
    return np.column_stack([q,moments])


def three_rows():
    # Enumerate original/fresh orientations and marks with a nonzero common exterior.
    from itertools import product
    bits = np.array(list(product(range(2),repeat=3)))
    x = np.array([.2,.4,-.6])
    y = np.array([-.1,.7,.3])
    native = np.where(bits,x,y)
    redraw = np.where(bits,y,x)
    def value(rates,k):
        prob = np.mean([np.prod(np.where(bits,l,1-l),axis=1) for l in rates],0)
        g = .04+np.where(bits[:,None,:],redraw,native).sum(2)
        h = -.09+native.sum(1)
        return prob@((g*h)**k).mean(1)
    a,b,c = (x-y)**2/2
    square = value([0,1],2)-value([.5],2)
    third = value([0,.75,.75],3)-value([.25,.25,1],3)
    first = value([0,.75,.75],2)-value([.25,.25,1],2)
    err = np.array([square-a*b-a*c-b*c,third-2.25*a*b*c,first])
    print('three-row exhaustive masked interaction discrepancies',err)
    assert abs(err).max()<1e-14


def report(z):
    raw = load('short')['diff'][:,1]
    old = (raw[:,:,:2]**2).mean(2)-(raw[:,:,2:]**2).mean(2)
    m = cohort(len(z['seed']))
    pol = load('polar')
    np.testing.assert_array_equal(m['seed'],z['seed'])
    np.testing.assert_array_equal(m['seed'],pol['seed'])
    b2,b4 = coefficients(64)
    d = np.sqrt(pol['v'][:,:1]/(1-.999**CUT))+1.e-8
    var = (pol['lam']**2*pol['sigma'][:,:1]/d**2)**2*(b2**2-b4/B)
    print('frozen second exact zero null and sampling variance',digest(z))
    for name,y in [('paired full batches',old),('conditional Philox',z['q'][:,:,:2])]:
        std = np.sqrt(var.mean(0)/(y.shape[0]*y.shape[1]))
        print(name,'n, mean, exact SE, z, empirical RMS / exact, standardized RMS',
              y.shape[:2],y.mean((0,1)),std,y.mean((0,1))/std,
              np.sqrt((y**2).mean((0,1))/var.mean(0)),np.sqrt((y**2/var[:,None]).mean((0,1))))

    three_rows()
    for i,k in enumerate([2,3]):
        pred = [.5*(1-1/B),.375*(1-1/B)*(1-2/B)][i]*pol['sigma'][:,1:]**k
        mc = z['q'][:,:,2+i,None]*pol['proxy'][:,None,:]**k
        ratio = (np.sign(pred[:,None,:])*mc).mean(0)/np.abs(pred).mean(0)
        print('Philox order',k,'signed prediction and MC, sign-aligned ratio and MC SE by site',
              pred.mean(0),mc.mean((0,1)),ratio.mean(0),ratio.std(0,ddof=1)/np.sqrt(len(ratio)))


if __name__=='__main__':
    if len(sys.argv)==2:
        n = int(sys.argv[1])
        m = cohort(n)
        tick = time.process_time()
        a = np.stack(list(paired(lambda i:sample(take(m,i),128),range(n))))
        print('null CPU',time.process_time()-tick)
        if n==384:
            save('null',dict(seed=m['seed'],q=a))
    else:
        z = load('null')
        m = cohort(384)
        for i in [0,191,383]:
            np.testing.assert_array_equal(sample(take(m,i),128),z['q'][i])
        report(z)
