"""Convexify each 1-d response and branch only where the interpolated ReLU is slack."""
from fractions import Fraction
from math import lcm

import numpy as np
from scipy.optimize._highspy import _core

from exact import no, yes

UNKNOWN = b'\x03'
SUBSETS = ((np.arange(1,16)[:, None] >> np.arange(4)) & 1).astype(float)
SUBSETS /= SUBSETS.sum(1)[:, None]
METHODS = ('unknown','native','single cut','pair subset','shared','max D','LP hit','LP cut','tree hit','tree cut')


class Hull:
    """Maximize a common margin over independent mixtures of per-unit knot values."""
    def __init__(self, values, owner, d):
        m,n = values.shape
        A = np.zeros((n+1,m+d))
        A[:n,:m] = values.T
        A[np.arange(n),m+owner] = 1.
        A[n,:m] = -1.
        i,j = np.nonzero(A)
        ptr = np.r_[0,np.cumsum(np.bincount(i, minlength=n+1))].astype(np.int32)
        self.h = h = _core._Highs()
        for key, val in [('output_flag',False),('threads',1),('parallel','off'),
                         ('solver','simplex'),('presolve','off'),
                         ('primal_feasibility_tolerance',1.e-9),('dual_feasibility_tolerance',1.e-9)]:
            assert h.setOptionValue(key,val) == _core.HighsStatus.kOk
        inf = _core.kHighsInf
        # Colwise LP. Last variable is the free margin. Soft numerical warnings
        # (e.g. discarded tiny entries) cannot certify either answer.
        status = h.passModel(n+1,m+d,len(i),1,1,0.,
                             np.r_[np.zeros(n),-1.],np.r_[np.zeros(n),-inf],
                             np.full(n+1,inf),np.r_[np.zeros(m),np.ones(d)],
                             np.r_[np.full(m,inf),np.ones(d)],ptr,j.astype(np.int32),
                             A[i,j],np.zeros(n+1,np.int32))
        assert status != _core.HighsStatus.kError
        self.m = m

    def enable(self, subset, allowed):
        u = np.full(len(subset), _core.kHighsInf if allowed else 0.)
        assert self.h.changeColsBounds(len(subset),subset,np.zeros_like(u),u) == _core.HighsStatus.kOk

    def get(self):
        self.h.run()
        if self.h.getModelStatus() != _core.HighsModelStatus.kOptimal:
            return None
        s = self.h.getSolution()
        vals = np.array(s.col_value)
        return vals[-1],np.maximum(0.,vals[:-1]),np.maximum(0.,s.row_dual[:self.m])


class Query:
    def __init__(self, case, net, z, rad, radius, cap):
        self.case, self.net, self.z, self.rad, self.radius = case,net,z,rad,radius
        self.cap = cap
        self.nodes = self.fail = self.branch = 0
        self.root = float('nan')
        self.ind = np.array(case.pair)
        self.C = net.O[case.opp]-net.O[case.rivals]
        self.d = z.shape[1]
        self.g = len(net.O)-1
        self.scale = max(np.max(abs(net.live(z))), np.max(rad)*np.max(abs(net.O)),1.e-15)
        self.eps = self.scale*1.e-10
        self.lower = [-x for x in self.radius]
        self.upper = list(self.radius)
        self.method = 0
        self.cutsize = 0

    def feasible(self, t, how):
        x = np.clip(t,-1.,1.)
        scores = self.net.live(self.z,x*self.rad)
        q = scores[np.arange(4),self.case.labels]
        scores[np.arange(4),self.case.labels] = -np.inf
        if np.min(q - scores.max(1)) > self.eps and self.case.direct(self.radius,x) > 0:
            self.method = how
            return yes(x)

    def cut(self, ind, weights, how):
        if len(ind) and self.case.bound(self.lower,self.upper,ind,weights) <= 0.:
            self.cutsize = max(self.cutsize,len(ind))
            self.method = how
            return no(ind,weights)

    def query(self, shared, dshift):
        if min(self.case.base) > 0:
            self.method = 1
            return b'\0'
        if shared is not None:
            done = self.feasible(np.sign(self.net.a)*shared,4)
            if done:
                return done
        if dshift is not None:
            done = self.feasible(dshift,5)
            if done:
                return done
        z,r = self.z,self.rad
        low = np.maximum(z-r,0.)
        high = np.maximum(z+r,0.)
        ub = (self.C.reshape(4,self.g,-1)*np.where(
            self.C.reshape(4,self.g,-1) > 0, high[:,None],low[:,None])).sum(2).ravel()
        for j in np.flatnonzero(ub <= self.eps):
            done = self.cut([int(j)],[1.],2)
            if done:
                return done
        # The four pair differences yield simple small-support analytic witnesses.
        knots = np.sort(np.concatenate([(-r)[None],np.clip(-z,-r,r),r[None]],0),axis=0)
        act = np.maximum(z[None] + knots[:,None,:],0.)
        vals = act*self.C[self.ind]
        simple = (SUBSETS@vals).max(0).sum(1)
        for j in np.flatnonzero(simple <= self.eps):
            ind = self.ind[SUBSETS[j] > 0]
            done = self.cut(ind,[1.]*len(ind),3)
            if done:
                return done
        keep = np.vstack((np.ones(self.d,bool), np.diff(knots,axis=0) > 0))
        i,k = np.nonzero(keep.T)
        self.owner = i
        self.knots = knots[k,i]
        self.act = act[k,:,i]
        values = (self.act[:,:,None]*self.C[:,i].T.reshape(len(i),4,self.g)).reshape(len(i),-1)
        self.available = np.ones(len(i), bool)
        self.lp = Hull(values.T/self.scale,i,self.d)
        self.relevance = np.abs(self.C.reshape(4,self.g,-1)).max(1)
        done = self.search()
        if done == UNKNOWN:
            self.method = 0
        return done

    def search(self):
        if self.nodes >= self.cap:
            return UNKNOWN
        self.nodes += 1
        sol = self.lp.get()
        if sol is None:
            self.fail += 1
            return UNKNOWN
        bound,w,y = sol
        if self.nodes == 1:
            self.root = bound*self.scale
        if bound < 1.e-7:
            for tol in (1.e-11,0.):
                j = np.flatnonzero(y > tol)
                done = self.cut(j,y[j],7 if self.nodes == 1 else 9)
                if done:
                    return done
                if len(j) and np.ptp(y[j]) < 1.e-7:
                    done = self.cut(j,[1.]*len(j),7 if self.nodes == 1 else 9)
                    if done:
                        return done
            if abs(bound) < 1.e-8:
                # At all-off optima a boundary dual can round into the wrong
                # cone. Try interior choices and exact readout cancellations.
                j = np.flatnonzero(y > 1.e-10)
                small = [Fraction(float(u)).limit_denominator(65536) for u in y[j]]
                den = lcm(*(u.denominator for u in small))
                if small and den.bit_length() <= 53 and any(small):
                    done = self.cut(j,[int(u*den) for u in small],7 if self.nodes == 1 else 9)
                    if done:
                        return done
                if len(j) == 2:
                    a,b = self.C[j]
                    for u,v in zip(a,b):
                        if u*v < 0:
                            done = self.cut(j,[abs(v),abs(u)],7 if self.nodes == 1 else 9)
                            if done:
                                return done
                for unit in np.eye(len(j)):
                    for eps in (1.e-7,-1.e-7):
                        w2 = y[j]+eps*unit
                        if min(w2,default=0.) > 0:
                            done = self.cut(j,w2,7 if self.nodes == 1 else 9)
                            if done:
                                return done
            if bound <= 0.:
                self.fail += 1
                return UNKNOWN
        i = self.owner
        t = np.bincount(i,w*self.knots,minlength=self.d)
        x = np.divide(t,self.rad,out=np.zeros_like(t),where=self.rad!=0)
        hit = self.feasible(x,6 if self.nodes == 1 else 8)
        if hit:
            return hit
        # A non-adjacent convex mixture overestimates ReLU only across a knot.
        approx = np.zeros((self.d,4))
        np.add.at(approx,i,w[:,None]*self.act)
        loss = (approx.T-np.maximum(self.z+t,0.))*self.relevance
        for idx in np.argsort(loss.ravel())[::-1]:
            c,j = map(int,divmod(idx,self.d))
            if loss[c,j] <= 1.e-14*self.scale:
                self.fail += 1
                return UNKNOWN
            cut = -self.case.z[j][c]
            if self.lower[j] < cut < self.upper[j]:
                break
        else:
            self.fail += 1
            return UNKNOWN
        self.branch += 1
        knot = -self.z[c,j]
        parts = [0,1] if t[j] <= knot else [1,0]
        out = [UNKNOWN,UNKNOWN]
        for side in parts:
            # Only eliminate columns inside the parent interval, so restoration
            # cannot undo an earlier cut on the same unit.
            cols = (i == j)&self.available
            if side:
                cols &= self.knots < knot
                array = self.lower
            else:
                cols &= self.knots > knot
                array = self.upper
            coll = np.flatnonzero(cols).astype(np.int32)
            if not len(coll):
                self.fail += 1
                continue
            old,array[j] = array[j],cut
            self.lp.enable(coll,False)
            self.available[coll] = False
            out[side] = self.search()
            self.lp.enable(coll,True)
            self.available[coll] = True
            array[j] = old
            if out[side][:1] == b'\x01':
                return out[side]
            if self.nodes >= self.cap and out[1-side] == UNKNOWN:
                break
        if UNKNOWN in out:
            return UNKNOWN
        self.method = 9
        return bytes([2,4*j+c])+out[0]+out[1]
