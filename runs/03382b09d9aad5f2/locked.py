"""Lock the total D while allowing individual ReLUs to switch. Exploratory."""
from io import BytesIO
from math import gcd
import sys
from time import process_time
import numpy as np
from scipy.optimize._highspy import _core

from data import HERE,ROOT,Network,draw,models
from exact import Case,dyadic,no,static_coeffs,yes
from restrict import bounds,signed_check
from run import save
from solve import Hull,Query,UNKNOWN


class LockedCase(Case):
    weak = False

    def bound(self,lo,hi,ind,weights):
        """An arbitrary multiple of sum(pair margins) - 4 D0 vanishes at equality."""
        y,_ = dyadic(weights)
        assert min(y)>=0
        w = [0]*38
        for j,a in zip(ind,y):
            w[j] += a
        mu = w[36]-w[37]
        norm = sum(w[:36])
        if self.weak and mu>0:
            return 1.
        for j in self.pair:
            w[j] += mu
        total = -mu*self.d4
        coef = [[0]*self.d for _ in range(4)]
        for j,v in enumerate(w[:36]):
            if v:
                for k,(a,b) in enumerate(zip(self.o[self.opp[j]],self.o[self.rivals[j]])):
                    coef[j//9][k] += v*(a-b)
        for u,c,l,h in zip(self.z,zip(*coef),lo,hi):
            pts = [l,h,*[-x for x in u if l < -x < h]]
            total += max(sum(b*max(0,a+t) for a,b in zip(u,c)) for t in pts)
        # No true margin used? Then the chosen branch must strictly
        # miss the permitted D range, a zero bound alone is insufficient.
        if not norm and total>=0:
            return 1.
        val = total/((norm or abs(mu))*self.den)
        assert (val==0)==(total==0)
        return val

    def direct(self,radius,fraction):
        """Exact rational correction in one coordinate to satisfy the equality, then check all logits."""
        y,k = dyadic(fraction)
        q = 1<<k
        assert all(abs(j)<=q for j in y)
        t = [a*r for a,r in zip(y,radius)]
        def coefficient(j,x):
            a,b,c,d = [max(0,u*q+x) for u in self.z[j]]
            return self.coef[j]*(a-b-c+d)
        values = [coefficient(j,x) for j,x in enumerate(t)]
        err = sum(values)-q*self.d4
        def test(candidate,den):
            assert all(abs(x)<=r*den for x,r in zip(candidate,radius))
            m = self.margins(candidate,den)
            mixed = sum(m[j] for j in self.pair)
            assert (self.weak and mixed<=self.d4*den) or mixed==self.d4*den
            return min(m)/(den*self.den)
        if err==0 or (self.weak and err<0):
            return test(t,q)
        for j,r in enumerate(radius):
            knots = sorted({-r*q,r*q,*[-v*q for v in self.z[j] if abs(v)<r]})
            seq = [coefficient(j,v) for v in knots]
            target = values[j]-err
            for a,b,u,v in zip(knots,knots[1:],seq,seq[1:]):
                if u==v or not min(u,v)<=target<=max(u,v):
                    continue
                den = abs(v-u)
                num = abs(target-u)
                g = gcd(den,num)
                den,num = den//g,num//g
                proposal = [v*den for v in t]
                proposal[j] = den*a+num*(b-a)
                value = test(proposal,q*den)
                if value>0:
                    return value
        return 0.


class LockedHull(Hull):
    def get(self):
        sol = super().get()
        if sol is None:
            return None
        obj,x,y = sol
        m = self.h.getSolution().row_dual[-1]
        if self.weak:
            m = min(m,0.)
        return obj,x,np.r_[y,max(m,0.),max(-m,0.)]


class LockedQuery(Query):
    def search(self):
        result = super().search()
        if result == UNKNOWN:
            for row in ((37,) if self.case.weak else (36,37)):
                if self.case.bound(self.lower,self.upper,[row],[1.])<0:
                    return no([row],[1.])
        return result

    def feasible(self,f,how):
        f = np.clip(f,-1.,1.)
        if self.case.direct(self.radius,f) > 0.:
            return yes(f)

    def run(self):
        r,z = self.rad,self.z
        knots = np.sort(np.concatenate([(-r)[None],np.clip(-z,-r,r),r[None]]),axis=0)
        keep = np.vstack((np.ones(self.d,bool),np.diff(knots,axis=0)>0))
        i,k = np.nonzero(keep.T)
        self.owner = i
        self.knots = knots[k,i]
        self.act = np.maximum(z[:,i].T+self.knots[:,None],0.)
        self.available = np.ones(len(i),bool)
        values = (self.act[:,:,None]*self.C[:,i].T.reshape(len(i),4,9)).reshape(len(i),36)
        self.lp = LockedHull(values.T/self.scale,i,self.d)
        self.relevance = np.abs(self.C.reshape(4,self.g,-1)).max(1)
        old = (self.C[self.ind]*np.maximum(z,0.)).sum(0)
        difference = (values[:,self.ind].sum(1)-old[i])/self.scale
        self.lp.weak = self.case.weak
        bottom = -_core.kHighsInf if self.case.weak else 0.
        status = self.lp.h.addRow(bottom,0.,len(i),np.arange(len(i),dtype=np.int32),difference)
        assert status != _core.HighsStatus.kError
        self.C = np.vstack([self.C,np.zeros((2,self.d))])
        return self.search()


def report(mode,result):
    with np.load(HERE/(mode+'.npz')) as f:
        a,b,flags = f['native'],f['final'],f['flags']
    a,b,flags = a[:len(result)],b[:len(result)],flags[:len(result)]
    print('modes [D per gate & mask fixed, D total fixed, D nonincreasing, free]')
    allm = np.concatenate([flags[:,:,[1]],result,flags[:,:,[3]]],axis=2)
    print('unknowns',(allm==0).sum((0,1)))
    for name,sel in [('all',np.ones_like(a)),('G',~a&b),('free repairs',~a&(flags[:,:,3]>0))]:
        print(mode,name,'N',sel.sum(),'reachable',(allm[sel]>0).sum(0),
              'rate',(allm[sel]>0).mean(0),'upper',(allm[sel]>=0).mean(0))


def run(mode,n,verify=False):
    repeat = mode=='rrepeat'
    seeds,ws = models()
    start = process_time()
    with np.load(HERE/(mode+'.npz')) as f:
        flags = f['flags']
        local = f['fixed']
        native = f['native']
    name = HERE/('lock_'+mode+'.npz')
    raw = BytesIO()
    if verify:
        with np.load(name) as f:
            fp = BytesIO(f['proofs'].tobytes())
            ref = f['lock']
    outcome = np.zeros((n,64,2),dtype=np.int8)
    nodes,tries = 0,0
    for i,w in enumerate(ws[:n,0]):
        net = Network(w)
        coeff = static_coeffs(w)
        panel = draw(ROOT+(4000 if repeat else 0)+i,64)
        z,delta = net.prepare(panel)
        for j in range(64):
            if native[i,j]:
                outcome[i,j] = 1
                continue
            if flags[i,j,3]<0:
                outcome[i,j] = -1
                continue
            c = LockedCase(coeff,panel[0][j,0],panel[1][j],panel[2][j])
            r = c.radius(8)
            if flags[i,j,1]>0:
                lo,hi = bounds(c,r,1)
                assert signed_check(c,lo,hi,1,local[i,j])>0
                outcome[i,j] = 1
                continue
            if c.d4<=0:
                outcome[i,j] = -1
                continue
            for k in range(2):
                c.weak = bool(k)
                if verify:
                    sign,gap,leaves = c.check(r,fp)
                else:
                    q = LockedQuery(c,net,z[j],delta[j],r,511)
                    proof = q.run()
                    nodes += q.nodes
                    tries += 1
                    raw.write(proof)
                    sign,gap,leaves = c.check(r,BytesIO(proof))
                outcome[i,j,k] = sign
                if sign==1:
                    outcome[i,j,1] = 1
                    break
                if k==1 and sign==-1:
                    outcome[i,j,0] = -1
        if i%64==63 or i==n-1:
            print(mode,i,'queries',tries,'nodes',nodes,'CPU',round(process_time()-start,2),flush=True)
    report(mode,outcome)
    if verify:
        assert not fp.read()
        np.testing.assert_array_equal(outcome,ref)
        print('all equality, inequality and tree proofs rechecked')
    elif n==len(seeds):
        save(name,lock=outcome,proofs=np.frombuffer(raw.getvalue(),np.uint8))


if __name__=='__main__':
    mode = sys.argv[1]
    if 'report' in sys.argv:
        report(mode,np.load(HERE/('lock_'+mode+'.npz'))['lock'])
    else:
        run(mode,3 if 'quick' in sys.argv else 304,'verify' in sys.argv)
