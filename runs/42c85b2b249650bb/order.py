"""Destroy serial correlations in the first 1024 ordered-pair batches only."""
import hashlib
import sys
import numpy as np
from scipy.signal import lfilter

from noise import gradients
from panels import observe,panels
from paths import BASE,ROOT,TMP,grids,load,sha,stats,virtual
from score import dot,risk,square


def gamma(gs):
    m = lfilter([.1],[1.,-.9],gs,axis=0)/(1-.9**np.arange(1,len(gs)+1))[:,None]
    return m[64:].var(0).sum()/gs.var(0).sum()


def forecast():
    g = grids(4096)
    perm = np.random.default_rng(BASE+5600).permutation(1024)
    assert np.array_equal(np.sort(perm),np.arange(1024))
    out = {"perm":perm}
    for j,ws in enumerate((load("dev0"),load("devU")[:,0])):
        rates = []
        for w in ws[:16]:
            f = gradients(w,g["A"][:1024])
            np.testing.assert_allclose(f.var(0),f[perm].var(0),rtol=1.e-12)
            rates.append([gamma(f),gamma(f[perm])])
        out["gamma"+str(j)] = np.array(rates)
        print("frozen state",j,"gamma medians",np.median(rates,0))
    for k in "AB":
        seq = g[k].copy()
        seq[:1024] = g[k][perm]
        assert np.array_equal(seq[np.argsort(perm)],g[k][:1024])
        assert np.array_equal(seq[1024:],g[k][1024:])
        print(k,"ordered and permuted input",sha(g[k]),sha(seq))
        for method in ("E","K"):
            ws = np.stack([virtual(w,seq,correct=method=="K") for w in load("test0")])
            c = observe(ws,panels("test"))[0].argmax(-1).astype(np.int8)
            out[method+k] = ws
            out["c"+method+k] = c
            print(method,k,"prediction",sha(ws),sha(c),stats())
    f = TMP/"order-extra.npz"
    np.savez(f,**out)
    print("order supplement",hashlib.sha256(f.read_bytes()).hexdigest())


def score():
    y = [load("test"+k)[:,:3].astype(float) for k in "12"]
    z = [load("choice"+k)[:,:3] for k in "12"]
    w0 = load("test0")[:,None]
    f = dict(np.load(TMP/"order-extra.npz"))
    m = {k:f[k] for k in ("gamma0","gamma1","perm")}
    for tag,keys in (("E","AB"),("K","DF"),("shuffleE","AB"),("shuffleK","AB")):
        if tag in ("E","K"):
            weights = [load("test"+k)[:,:3] for k in keys]
            choices = [load("choice"+k)[:,:3] for k in keys]
        else:
            weights = [f[tag[-1]+k] for k in keys]
            choices = [f["c"+tag[-1]+k] for k in keys]
        p = np.mean(weights,axis=0,dtype=float)
        m["raw"+tag] = np.mean([(s==t).mean(-1) for s in choices for t in z],0)
        m["sse"+tag] = np.stack([risk(p[:,j],y[0][:,j],y[1][:,j]) for j in range(3)],-1)
        u = (p-w0)[:,0]
        v = [(a-w0)[:,0] for a in y]
        m["scale"+tag] = np.sqrt(square(u)/np.mean([square(a) for a in v],0))
        m["angle"+tag] = np.mean([dot(u,a)/np.sqrt(square(u)*square(a)) for a in v],0)
    ref = dict(np.load(ROOT/"metrics.npz"))
    for k in "EK":
        np.testing.assert_allclose(m["sse"+k],ref["rawW"+k][:,:3])
        np.testing.assert_allclose(m["raw"+k],ref["raw"+k][:,:3,0])
    np.savez_compressed(ROOT/"order-stats.npz",**m)
    print("order contrasts stored",stats())


if __name__=="__main__":
    forecast() if sys.argv[1]=="forecast" else score()
