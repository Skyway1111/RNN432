"""Sensitivity of the near-boundary halving result to the shared H evaluation panel."""
import sys
from time import monotonic
from scipy.special import ndtr

from analytic import challenge
from spec import *


def open_mass(w,j,x,m,s):
    a,r,_ = unpack(w)
    c = cond(w,x[:,:9])@r[j]
    observed = (x[:,9]*a[j]+c>0).mean()
    if a[j]==0:
        return observed,observed
    # Survival coordinates. Conditional x10 lies between the prefix max and x9.
    u = np.clip((ndtr(c/a[j])-s)/(m-s),0,1)
    return (u.mean() if a[j]>0 else 1-u.mean()),observed


def run(n):
    tic = monotonic()
    sites = np.load(HERE/'cut.npz')['sites'][:n,0]
    weights = []
    for name,arms in [('active',ARMS),('late',LATE)]:
        weights.append(np.load(HERE/(name+'.npz'))['w'][:n,[0,arms.index('U')]])
    rng = np.random.default_rng(TEST+52)
    results = []
    w = np.concatenate(weights,1)
    for row,j in zip(w,sites):
        x = challenge(rng.normal(size=(32768,10)))
        m = ndtr(-x[:,:8].max(1))
        s = ndtr(-x[:,8])
        assert (m>s).all()
        results.append([open_mass(q,j,x,m,s) for q in row])
    vals = np.array(results)
    assert np.isfinite(vals).all()
    print('independent H panels n, count, digest, seconds',n,len(x),digest(vals),monotonic()-tic)
    if n==512:
        np.save(HERE/'recovery.npy',vals)
    else:
        print('pilot max absolute MC vs conditional',abs(vals[:,:,0]-vals[:,:,1]).max())
        assert abs(vals[:,:,0]-vals[:,:,1]).max()<.02


def report():
    from report import Draws,line
    z = np.load(HERE/'recovery.npy')
    print('\nPost hoc release sensitivity. PCG64 2015052, 32768 independent H prefixes per start.')
    b = Draws(len(z))
    for k,name in enumerate(('conditional','observed')):
        n,u,a,v = z[:,:,k].T
        before = u-n
        after = v-a
        print('N,U before, after',name,z[:,:,k].mean(0))
        for key,x in [('before',before),('after',after),('half minus late',.5*before-after)]:
            line(name+' '+key,x.mean(),b.means(x))
        line(name+' residual fraction',after.mean()/before.mean(),b.means(after)/b.means(before))


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    else:
        run(int(sys.argv[1]))
