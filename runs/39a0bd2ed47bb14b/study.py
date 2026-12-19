"""Bootstrap over complete paired starts, conditional on panels and pre-cut choices."""
from scipy.stats import rankdata
import numpy as np
import sys
from pack import HERE,CACHE,MOBILE,TIMES,MORE,ARMS,AFTER,TOTAL,load

B = 20000
SEED = 1712000


def ratio(x,y):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.asarray(x)/np.asarray(y)


def rho(x,y):
    a,b = rankdata(x),rankdata(y)
    a -= a.mean()
    b -= b.mean()
    return ratio(a@b,np.sqrt((a@a)*(b@b)))


def auc(x,y):
    y = np.asarray(y,bool)
    n = y.sum()
    return ratio(rankdata(x)[y].sum()-n*(n+1)/2,n*(len(y)-n))


def interval(x):
    take = np.isfinite(x)
    if not take.any():
        return np.nan,np.nan
    return np.quantile(x[take],[.025,.975])


def describe(name,v,s,cut=None,equiv=False):
    lo,hi = interval(s)
    verdict = ''
    if cut is not None:
        passed = (lo>-cut and hi<cut) if equiv else lo>cut
        verdict = ('PASS' if passed else 'MISS')+(' abs<' if equiv else ' >')+str(cut)
    weak = (~np.isfinite(s)).sum()
    print(f'{name:<43} {v: .7f} [{lo: .7f},{hi: .7f}]',verdict,
          f'undefined {weak}' if weak else '')
    return v,lo,hi


class Draw:
    def __init__(self,n,reps=B):
        self.n = n
        rng = np.random.default_rng(SEED)
        sample = rng.multinomial(n,np.full(n,1/n),size=reps)
        self.counts = sample.astype(float)/n

    def estimates(self,a):
        a = np.asarray(a,dtype=float)
        assert len(a)==self.n
        flat = a.reshape(self.n,-1)
        vals = np.vstack((flat.mean(0),self.counts@flat))
        return vals.reshape((-1,)+a.shape[1:])

    def mean(self,name,x,cut=None,equiv=False):
        v = self.estimates(x)
        return describe(name,v[0],v[1:],cut,equiv)

    def fraction(self,name,x,y,cut=None):
        v = ratio(*self.estimates(np.stack([x,y],1)).T)
        return describe(name,v[0],v[1:],cut)

    def rows(self,d):
        a = self.estimates(np.column_stack(list(d.values())))
        for k,v in zip(d,a.T):
            describe(k,v[0],v[1:])


class Scores:
    def __init__(self,data,arms,times):
        self.arms,self.times,self.data = arms,times,data
        self.metrics = {k:data['meta'][:,:,j] for j,k in enumerate(data['names'])}
        self.panels = {k:data['score'][:,:,:,j] for j,k in enumerate(data['fields'])}
        self.metrics.update({k:v.mean(1) for k,v in self.panels.items()})
        self.metrics['A10'] = (self.metrics['A']>10).astype(float)
        self.metrics['F10'] = (self.metrics['F']>10).astype(float)
        self.metrics['Q10'] = (self.metrics['all']>10).astype(float)
        self.metrics['Vnet'] = self.metrics['V']-self.metrics['Vsham']
        self.metrics['Vplus'] = self.metrics['V']*self.metrics['positive']
        self.metrics['hlGap'] = self.metrics['HL']-self.metrics['LL']
        self.metrics['newGap'] = self.metrics['new']-self.metrics['old']
        self.metrics['exclV'] = self.metrics['allV']-self.metrics['otherV']
        self.metrics['Yall'] = np.log1p(self.metrics['all'])
        self.metrics['Yelse'] = np.log1p(self.metrics['elseQ'])
        self.metrics['Ysender'] = np.log1p(self.metrics['sameRest'])
        self.metrics['Yalt'] = np.log1p(self.metrics['otherSource'])
        self.metrics['Jrel'] = ratio(self.metrics['J'],self.metrics['D'])
        self.metrics['JautoRel'] = ratio(self.metrics['Jauto'],self.metrics['D'])
        self.metrics['Lrel'] = ratio(self.metrics['L'],self.metrics['D'])
        self.metrics['Vconditional'] = ratio(self.metrics['V'],self.metrics['oldMass'].clip(min=1e-12))
        self.metrics['Ynaked'] = np.log1p(np.maximum(0,self.metrics['raw']))
        self.metrics['Qnorm'] = ratio(self.metrics['q'],self.metrics['all'].clip(min=1e-12))

    def __call__(self,a,name):
        return self.metrics[name][:,self.arms.index(a)]

    def pair(self,ab,name):
        return self(ab[0],name)-self(ab[1],name)

    def slope(self,a,name):
        return self.data['growth'][:,self.arms.index(a),:,MOBILE.index(name)]

    def slot(self,a):
        return self.data['w'][:,self.arms.index(a)]


class Study:
    def __init__(self,path=HERE,release=True,draws=B):
        self.base = Scores(load(path/'prefix.npz'),'N',(8192,))
        self.pred = load(path/'pred.npz')
        self.current = Scores(load(path/'active.npz'),ARMS,TIMES)
        self.n = n = len(self.pred['sites'])
        assert len(self.current('N','A'))==n and len(self.base('N','A'))==n
        if release:
            self.late = Scores(load(path/'release.npz'),AFTER+'X',MORE)
        self.high,self.match = self.pred['pairs'].T
        assert len(np.unique(self.pred['pairs']))==2*len(self.high)
        self.other = np.setdiff1d(np.arange(n),self.high)
        self.all = np.arange(n)
        self.h = np.isin(self.all,self.high)
        self.m = np.isin(self.all,self.match)
        self.draws = draws
        self.boot = Draw(n,draws)
        self.sub = Draw(len(self.high),draws)

    def gap(self,name,x,cut=None):
        h = self.h.astype(float)
        a,b,c,d = self.boot.estimates(np.stack([h*x,h,(1-h)*x,1-h],1)).T
        v = ratio(a,b)-ratio(c,d)
        return describe(name,v[0],v[1:],cut)

    def blocks(self,name,rows,weights=None):
        # Shared randomness is generated in blocks of 64. Keep complete blocks.
        if self.n<128:
            return
        if weights is None:
            weights = np.ones(self.n)
        b = Draw(self.n//64,self.draws)
        def reduce(x):
            return np.sum(x.reshape(-1,64),1)
        for label,x in rows.items():
            b.fraction('block64 '+name+' '+label,reduce(weights*x),reduce(weights))
