"""Independent NumPy recurrence and literal output interventions."""
from time import process_time

import numpy as np
from scipy.special import ndtr

from common import ROOT, copies
import probe


def logits(w, x):
    h = np.zeros((len(x), 16))
    for t in range(10):
        h = np.maximum(0, h @ w[16:272].reshape(16,16).T + np.outer(x[:, t], w[:16]))
    return h @ w[272:].reshape(10,16).T


def correct(z, y):
    return np.array(z.argmax(1) == y, int)


def delete(z, rows, pos):
    z = z.copy()
    z[rows, pos] = -np.inf
    return z


def recount(w, x, inputs, z, ev):
    n = len(x)
    ix = np.arange(n)
    rank = np.argsort(x, axis=1)
    y, fifth = rank[:, -2], rank[:, -5]
    a, b, t, o, p, q = [logits(w, r) for r in inputs]
    for r, v in zip([a,b,t,o,p,q], z):
        np.testing.assert_allclose(r,v,atol=1e-9,rtol=1e-9)
        np.testing.assert_array_equal(r.argmax(1),v.argmax(1))
    u, v = correct(a,y), correct(b,y)
    d = v-u
    e = (ndtr(x) > (ndtr(x[ix,rank[:,-4]]) * (5/6))[:,None]) & (x < x[ix,rank[:,-4],None])
    score = abs(b-b[ix, fifth,None])
    score[ix,y] = score[ix,fifth] = np.inf
    near = abs(np.arange(10) - fifth[:,None])
    near[ix,y] = near[ix,fifth] = 100
    best = b.copy()
    best[ix,y] = best[ix,fifth] = -np.inf
    def check(key, z):
        np.testing.assert_array_equal(ev[:,probe.METRICS.index(key)], z, err_msg=key)
    for name, value in dict(raw=u,center=v,delta=d,fix=d>0,loss=d<0,order=correct(o,y)-u,
                            tied=correct(t,y)-v,iso5=correct(p,y)-u,iso6=correct(q,y)-u).items():
        check(name, value)
    other = np.where(u == 0, a.argmax(1), b.argmax(1))
    check("post5",d*(other==fifth))
    check("postE",d*e[ix,other])
    for name, pos in (("v5",fifth),("v4",rank[:,-4]),("v6",rank[:,-6]),("score",score.argmin(1)),
                      ("time",near.argmin(1)),("best",best.argmax(1))):
        r, c = delete(a,ix,pos), delete(b,ix,pos)
        check(name,d-correct(c,y)+correct(r,y))
        hybrid0, hybrid1 = a.copy(), b.copy()
        hybrid0[ix,pos] = a[ix,y] + (b[ix,pos]-b[ix,y])
        hybrid1[ix,pos] = b[ix,y] + (a[ix,pos]-a[ix,y])
        shap = d+correct(hybrid0,y)-correct(hybrid1,y)
        check("shap"+(name[1:] if name[0]=="v" else name.title()),shap)
        if name == "v5":
            check("abs5",np.abs(shap*d))
    check("vetoE",d-correct(np.where(e,-np.inf,b),y)+correct(np.where(e,-np.inf,a),y))


def pilot():
    t = process_time()
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0], 0, 5439014)
    f = np.linspace(.025,.999,150)
    for k in range(2,7):
        rule = probe.order_means(f,k)
        exact = probe.order_means(f,k,96)
        print("order k",k,"max error",abs(exact-rule).max())
        np.testing.assert_allclose(rule, exact, rtol=0, atol=5e-9)
        assert np.all(np.diff(rule,axis=1)<0)
    h, names = probe.batch(w, 5439015, True)
    np.testing.assert_array_equal(h[:,0],h[:,1:8].sum(1))
    print("all strata",len(names),"fields",len(probe.FIELDS),"rank/tie/BLAS/veto/hybrid OK, CPU",process_time()-t)
    t = process_time()
    for i in range(8):
        a, names = probe.batch(w,[5439016,i])
    print("CPU/131072 histories",process_time()-t)

