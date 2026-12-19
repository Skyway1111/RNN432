"""Paired seed bootstrap, including midranks within each resample."""
import numpy as np
from spec import BOOT


class Draws:
    def __init__(self,n,reps=20000,seed=BOOT):
        self.n = n
        self.count = np.empty((reps,n),dtype=np.float64)
        rng = np.random.default_rng(seed)
        for start in range(0,reps,500):
            block = self.count[start:start+500]
            for row,idx in zip(block,rng.integers(n,size=block.shape)):
                row[:] = np.bincount(idx,minlength=n)

    def means(self,values):
        assert len(values)==self.n
        return self.count@values/self.n

    def rank(self,x,y):
        def order(v):
            p = np.argsort(v)
            unique,inv = np.unique(v,return_inverse=True)
            start = np.r_[0,np.flatnonzero(np.diff(v[p]))+1]
            return p,inv,start

        def mid(w,key):
            p,inv,start = key
            mass = np.add.reduceat(w[:,p],start,axis=1)
            return (np.cumsum(mass,axis=1)-.5*mass-.5*self.n)[:,inv]

        a,b = order(x),order(y)

        def correlation(w):
            x,y = mid(w,a),mid(w,b)
            cov = (w*x*y).sum(1)
            vx = (w*x*x).sum(1)
            vy = (w*y*y).sum(1)
            return np.divide(cov,np.sqrt(vx*vy),out=np.full_like(cov,np.nan),where=vx*vy>0)
        return correlation(np.ones((1,self.n)))[0],np.concatenate([
            correlation(self.count[t:t+500]) for t in range(0,len(self.count),500)])


def check():
    from scipy.stats import spearmanr
    n = 37
    rng = np.random.default_rng(BOOT+1)
    x,y = rng.integers(7,size=(2,n))
    b = Draws(n,1000)
    mean,rep = b.rank(x,y)
    direct = np.random.default_rng(BOOT).integers(n,size=(1000,n))
    np.testing.assert_allclose(b.means(y),y[direct].mean(1),rtol=0,atol=1e-15)
    np.testing.assert_allclose(mean,spearmanr(x,y).statistic)
    raw = [spearmanr(x[z],y[z]).statistic for z in direct]
    np.testing.assert_allclose(rep,raw,rtol=0,atol=1e-14)
    print('1000 tied bootstrap correlations independently verified with direct indexed scipy; worst error',
          np.max(abs(rep-raw)))


if __name__=='__main__':
    check()
