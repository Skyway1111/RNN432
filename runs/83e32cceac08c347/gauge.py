"""Sanity checks on ordinary and transplanted models before held acquisition."""
from primary import *


def transform(v,p,d,b):
    a,r,o = weights(v.astype(float))
    return np.r_[a[p]*d,(r[np.ix_(p,p)]*d[:,None]/d).ravel(),((o[:,p]+b)/d).ravel()]


def check():
    assert 8*(N//8)==N
    assert keyset('NEWP')==KEYS[:13] and KEYB==KEYS[:21]
    seed = [[stream(False,k,h) for h in range(5)] for k in range(0,N,8)]
    all_seeds = np.r_[HELD+np.arange(N),1883000+np.arange(N),np.ravel(seed),[1894000,1894001,
                       1894002,1894003,1894004,1894005,CALIBRATION,BOOT],1894200+np.arange(N)]
    assert all_seeds.min()>=1880000 and all_seeds.max()<1899000
    assert len(np.unique(all_seeds))==len(all_seeds)
    print('held',N,len(all_seeds),'distinct seed roles up to bootstrap')
    stim = stimulus(1899971)
    e = evaluation(True)
    ati = noise(True)
    rng = np.random.default_rng(1899974)
    peak_error = 0
    cut = arrays(True,0,'cut')['s']
    tail = arrays(True,0,'A2')['w']
    for v in [cut[0,1,0],cut[0,3,0],*tail[0,:,-1].astype(float)]:
        p = rng.permutation(16)
        d = np.exp(rng.uniform(-4,4,16))
        b = rng.normal(size=16)
        u = transform(v,p,d,b)
        def same(x,y,tol=1e-8):
            nonlocal peak_error
            peak_error = max(peak_error,float(np.max(abs(x-y))))
            np.testing.assert_allclose(x,y,atol=tol,rtol=tol)
        for x,y in zip(metric(v,e),metric(u,e)):
            same(x,y)
        x,y = landmark(v,stim),landmark(u,stim)
        same(x[0],y[0])
        same(x[1],y[1])
        same(x[2][:,p],y[2])
        a = response(v,stim[0],e,ati,x[2],np.eye(16))
        c = response(u,stim[0],e,ati[:,p],y[2],np.eye(16))
        for k in a:
            same(a[k][:,p] if k in ('q','pred') else a[k],c[k])
    print('27 gauges with unit permutation, positive rescaling exp(±4), output shift. Largest discrepancy',peak_error)
    print('Archive slopes S O Q M for M8 and smooth Q')
    with np.load(HERE/'ref.npz') as z:
        mu,sd,base,coef = fit(z,'winner')
        print('mean',mu,'std',sd,'intercept',base,'coefficients',coef/sd)


if __name__=='__main__':
    check()
