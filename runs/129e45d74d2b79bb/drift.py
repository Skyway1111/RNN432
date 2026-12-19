"""Retrospective decomposition of the fixed-gradient M-A forecast error."""
import sys

import numpy as np

from forecast import HORIZONS,design,gradient
from pack import load
from report import Results
from spec import INDEX,RATES,TEST


def diagnose(z,short):
    r = Results(z)
    panels = [design(TEST+j,8192) for j in range(2)]
    n = 2 if short else r.n

    def direction(w):
        return np.mean([gradient(w,a,b) for x,y in panels
                        for a,b in zip(x.reshape(-1,4096,10),y.reshape(-1,4096,10),strict=True)],0)*4

    def project(d,dx):
        return (d*dx).sum(1)

    def rms(x):
        return np.sqrt(np.mean(x*x,0))

    start = z['src'][:n,0].astype(float)
    ds = np.array([direction(w) for w in start])
    if not short:
        y,f,_ = r.forecast('M',1)
        d = z['forces'][:,0]
        tm,tv,gm = z['src'][:,1:4].astype(float).transpose(1,0,2)
        scale = .9*float(RATES['C'][0])*d/(np.sqrt(tv)+1e-8)
        print('Post hoc first-step simplification using only d and switch histories. No natural minibatches.')
        for label,p in [('frozen v',project(scale,tm-gm)),('frozen v, no donor',project(scale,d))]:
            print(label,'mean, RMSE, correct sign count',p.mean(),rms(p-y),sum(p*y>0))
            r.mse_ratio(label+' vs zero',y,p,0.)
            r.mse_ratio(label+' vs forecast',y,p,f)
    print('Post hoc M-A error accounting on',n,'starts. Only the first column is a forecast.')
    print('Steps, RMSE for original, observed displacement, paired-panel derivative at T, then at A(t).')
    print('Increment RMS and signed MSE shares in that replacement order, ending at measured Dloss.')
    print('Shares project each increment onto the total error. They sum to 1 and can be negative.')
    for t in HORIZONS:
        y,f,_ = r.forecast('M',t)
        a = z['w'][:n,INDEX['AC',t]].astype(float)
        dx = z['w'][:n,INDEX['MC',t]]-a
        da = np.array([direction(w) for w in a])
        levels = np.stack([f[:n],project(z['forces'][:n,0],dx),project(ds,dx),project(da,dx),y[:n]],1)
        errors = levels[:,:-1]-levels[:,4:]
        change = -np.diff(levels,axis=1)
        total = errors[:,0]
        share = total@change/(total@total)
        np.testing.assert_allclose(share.sum(),1.,atol=1e-12,rtol=0)
        print(t,'RMSE',rms(errors),'increment',rms(change),'share',share)
        if not short:
            for name,q in zip(('displacement','panel','derivative drift','linearization'),change.T,strict=True):
                boot = (r.counts@(q*total))/(r.counts@(total**2))
                r.emit(f'+{t} {name} error share',total@q/(total@total),boot)


if __name__=='__main__':
    diagnose(load(),sys.argv[1:] == ['check'])
