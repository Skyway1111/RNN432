import numpy as np

class Votes:
    def __init__(self,n,seed,sims=20000):
        self.n=n
        x=np.random.default_rng(seed).integers(0,n,(sims,n))
        self.mat=np.bincount((x+n*np.arange(sims)[:,None]).ravel(),minlength=sims*n).reshape(sims,n)/n
        self.mat=np.vstack([np.full(n,1/n),self.mat])
        self.tests={}
    def pool(self,z):
        a=np.asarray(z,dtype=float)
        assert a.shape[0]==self.n and np.isfinite(a).all()
        return (self.mat@a.reshape(self.n,-1)).reshape(-1,*a.shape[1:])
    def show(self,k,q,lo=None,hi=None):
        assert q.ndim==1 and len(q)==len(self.mat) and np.isfinite(q).all(),(k,q.shape)
        l,u=np.quantile(q[1:],[.025,.975])
        tag=''
        if lo is not None or hi is not None:
            assert k not in self.tests
            self.tests[k]=(lo is None or l>lo) and (hi is None or u<hi)
            tag='PASS' if self.tests[k] else 'MISS'
        print('%-30s % .8g [% .8g, % .8g]'%(k,q[0],l,u),tag)
        return q
    def mean(self,k,a,*rest,**kw):
        return self.show(k,self.pool(np.asarray(a).reshape(self.n,-1).mean(1)),*rest,**kw)
    def ratio(self,k,a,b,*rest,**kw):
        pa,pb=[self.pool(np.asarray(v).reshape(self.n,-1).mean(1)) for v in [a,b]]
        return self.show(k,pa/pb,*rest,**kw)
    def tally(self):
        print('passed',sum(self.tests.values()),'of',len(self.tests),'missed',[k for k,v in self.tests.items() if not v])
