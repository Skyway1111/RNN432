"""Behavioral and signed response scores. Each observation is one paired start."""
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp, softmax

from az import field, teachers
from base import T, TIMES, read
from trial import AUX

EVAL = 4096
VISITS = (0,1,4,8,16,32,64)
NATIVE = ("dynamic", "wrongV", "wrongU", "BFGS", "otherBFGS", "H", "fitted", "proj",
          "initial", "knownA", "knownAsec")
DIRECT = ("dynamic", "wrongU", "BFGS", "fitted", "knownZ", "knownZsec",
          "knownZfit", "knownZwrongU", "knownZopposite", "knownZproj")
NUMERIC = ("L", "disagreement", "alpha", "accZ", "accN", "ceZ", "ceN",
           "repairZ", "damageZ", "repairN", "damageN", "KL")
MEMORY = ("wrong", "stable", "returned", "restored", "wrongBoth", "sameWrong", "newWrong")


@lru_cache(3)
def test_panel(s):
    x = np.random.default_rng(s).standard_normal((EVAL, 10))
    y = teachers.labels(x)
    return x, y["Z"], y["N"]


def logits(w, x):
    a,r,o = field.unpack(w, 16, 10)
    h = np.maximum(a*x[:,:1], 0.)
    for t in range(1,10):
        np.maximum(h @ r.T+a*x[:,t:t+1], 0., out=h)
    return h @ o.T


def counts(a, b, p, q):
    """Exact ordered pair hits, predicted, observed and both changed."""
    actual, expected = a!=b, p!=q
    hit = actual & (a==p) & (b==q)
    return np.array([hit.sum(), expected.sum(), actual.sum(), (actual&expected).sum()])


def recovery(a, b, a0, b0, y):
    old = (a0!=b0)&(a0!=y)
    stable = old&(a==a0)
    wrong = a!=y
    return np.array([old.sum(), stable.sum(), (old&(b==a0)).sum(), (stable&(b==a0)).sum(),
                     (wrong&(b!=y)).sum(), (wrong&(b==a)).sum(), ((a==y)&(b!=y)).sum()])


class Scores:
    def __init__(self, cut, s):
        self.x, self.z, self.n = test_panel(s)
        a, b = (logits(cut[k][0], self.x) for k in ("A","B"))
        self.a0, self.b0 = a.argmax(1), b.argmax(1)
        p = softmax(a, axis=1)
        d = b-a
        q = p*(d-(p*d).sum(1, keepdims=True))
        self.project = q/(q*d).sum()
        self.denom = (q*d).mean()*10

    def projection(self, a, b):
        return np.sum(self.project*(b-a))

    def choice(self, w):
        return logits(w, self.x).argmax(1)

    def behavior(self, a, b):
        i = np.arange(len(self.x))
        p, q = a.argmax(1), b.argmax(1)
        acc, ce, delta = [], [], []
        k = logsumexp(b,axis=1)-logsumexp(a,axis=1)
        for y in (self.z,self.n):
            ad = q==y
            good = p==y
            acc.append(ad.mean()-good.mean())
            ce.append((k+a[i,y]-b[i,y]).mean())
            delta.extend([(~good & ad).mean(), (good & ~ad).mean()])
        kl = (k+(softmax(a, axis=1)*(a-b)).sum(1)).mean()
        return [self.projection(a,b), (p!=q).mean(), ce[0]-ce[1], *acc, *ce, *delta, kl]

    def measures(self, w, visits=VISITS):
        shape = (2,2,len(visits))
        out = np.empty((*shape, len(NUMERIC)))
        mem = np.empty((*shape,2,len(MEMORY)),int)
        direct = np.empty((2,len(visits),len(NUMERIC)))
        for j,t in enumerate(visits):
            for u in (0,1):
                a, z, n = (logits(arm[t], self.x) for arm in w[u])
                direct[u,j] = self.behavior(z,n)
                for v,b in enumerate((z,n)):
                    out[u,v,j] = self.behavior(a,b)
                    for l, y in enumerate((self.z,self.n)):
                        mem[u,v,j,l] = recovery(a.argmax(1), b.argmax(1), self.a0, self.b0, y)
        return dict(behavior=out, direct=direct, memory=mem)

    def L(self, w):
        """Compute a common scalar projection once per state."""
        a = np.array([np.sum(self.project*logits(wt, self.x)) for wt in w.reshape(-1,432)])
        a = a.reshape(w.shape[:-1])
        return a[:, 1:]-a[:, :1]

    def forecast_choices(self, trial, pred):
        natural = np.empty((2,len(TIMES),len(NATIVE),4), int)
        direct = np.empty((2,len(TIMES),len(DIRECT),4), int)
        for u in (0,1):
            for j,t in enumerate(TIMES):
                weights = trial["w"][u,:,t]
                a, z, n = map(self.choice, weights)
                b = (z,n)[u]
                future = pred["w"][:,:,t]
                pa, pz, pn = map(self.choice, future[u])
                pb = (pz,pn)[u]
                qa, qz, qn = map(self.choice, future[1-u])
                f = pred["d"][:,t]
                sec, fit, proj = f[8:10], f[2:4], f[4:6]
                wz, wn = map(self.choice, future[u,0]+sec)
                cz, cn = map(self.choice, future[u,0]+fit)
                natural[u,j] = [counts(a,b,p,q) for p,q in (
                    (pa,pb), (pa,(pn,pz)[u]), (qa,(qz,qn)[u]), (pa,(wz,wn)[u]),
                    (pa,(wn,wz)[u]), (pa,self.choice(future[u,0]+f[0])), (pa,(cz,cn)[u]),
                    (pa,self.choice(future[u,0]+proj[u])), (self.a0,self.b0),
                    (a,self.choice(weights[0]+future[u,1+u]-future[u,0])),
                    (a,self.choice(weights[0]+sec[u])))]
                d = future[:,2]-future[:,1]
                conditional = [d[u], sec[1]-sec[0], fit[1]-fit[0], d[1-u], -d[u], proj[1]-proj[0]]
                direct[u,j] = [counts(z,n,p,q) for p,q in (
                    (pz,pn),(qz,qn),(wz,wn),(cz,cn),
                    *((z,self.choice(weights[1]+r)) for r in conditional))]
        return dict(natPairs=natural, dirPairs=direct)

    def interventions(self, trial):
        w, aux = trial["w"], trial["aux"]
        all_arms = np.concatenate([w[:, :1,:T+1], aux], axis=1)
        scores = self.L(all_arms)
        c = np.empty((2,len(TIMES),len(AUX),4),int)
        for u in (0,1):
            for j,t in enumerate(TIMES):
                native, other = (self.choice(w[u,k,t]) for k in (1+u,2-u))
                for k in range(len(AUX)):
                    c[u,j,k] = counts(native, other, native, self.choice(aux[u,k,t]))
        return dict(aux=scores, auxPairs=c, fixed=self.L(trial["fixed"]),
                    copy=self.L(trial["copy"][None])[0,0], costs=trial["cost"])


def score(i, repeat=False):
    cut, pred = read("cut", i), read("pred", i)
    trial = read("repeat" if repeat else "trial", i)
    s = Scores(cut, (2039000 if i<0 else 2030000)+int(repeat))
    w = trial["w"]
    o = s.measures(w)
    o.update(s.forecast_choices(trial, pred))
    o.update(L=s.L(w[:,:,:T+1]), dynamic=s.L(pred["w"]), den=s.denom)
    np.testing.assert_allclose(o["L"][:,:,[0,1,4,8,16]],o["behavior"][:,:,:5,0],atol=1e-11)
    np.testing.assert_allclose(o["L"][:,:,0],1.,atol=1e-11)
    if not repeat:
        o.update(s.interventions(trial))
    return o
