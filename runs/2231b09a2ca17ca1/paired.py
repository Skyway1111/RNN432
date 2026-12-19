"""Pointwise 95% percentile bootstrap. The exchangeable unit is the training start."""
import numpy as np

B = 20000


def mean(x):
    q = np.asarray(x,float)
    return q.reshape(len(q),-1).mean(1)


def counts(n,seed):
    rng = np.random.default_rng(seed)
    return np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),size=B)))/n


def signs(f,r):
    return .5+.5*np.sign(f*r)


def display(name,calc,lower=-np.inf,upper=np.inf):
    lo,hi=np.quantile(calc[1:],[.025,.975])
    assert np.isfinite(calc).all(), name
    tag = ''
    if np.isfinite(lower) or np.isfinite(upper):
        tag = ('PASS' if lo>lower and hi<upper else 'MISS')+f' ({lower:g},{upper:g})'
    print(f'{name:48} {calc[0]: .8g} [{lo:.8g},{hi:.8g}] {tag}'.rstrip())


class Table:
    def __init__(self,n,seed):
        self.w = counts(n,seed)
        self.rows = []

    def add(self,name,x,lower=-np.inf,upper=np.inf):
        self.ratio(name,x,np.ones(len(x)),lower,upper)

    def ratio(self,name,x,y,lower=-np.inf,upper=np.inf):
        self.rows.append((name,mean(x),mean(y),lower,upper))

    def report(self):
        if not self.rows:return
        m = self.w@np.stack([p for row in self.rows for p in row[1:3]],1)
        for j,(name,_,_,lower,upper) in enumerate(self.rows):
            denom=m[:,2*j+1]
            if not np.all(denom):
                print(name,'undefined bootstrap draws',np.sum(denom==0),'estimate',m[0,2*j]/denom[0] if denom[0] else 'undefined')
            else:
                display(name,m[:,2*j]/denom,lower,upper)
        self.rows.clear()
