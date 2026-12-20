"""Check scoring identities and all arm shapes with development-only placeholders."""
import tempfile
from pathlib import Path
import numpy as np
import fit
import paths
import score
from primary import primary


def check():
    rng = np.random.default_rng(paths.BASE+7111)
    a,b,p = rng.normal(size=(3,9,27,10))
    z = np.arange(27)%3
    groups = [z, 3*z+np.arange(27)%5]
    aa = score.split(a,b,groups)
    for j,codes in enumerate([np.zeros_like(z),*groups]):
        segments = [np.where(codes==t)[0] for t in np.unique(codes)]
        val = sum(len(rows)*score.cov(a[:,rows].mean(1),b[:,rows].mean(1)) for rows in segments)/len(z)
        np.testing.assert_allclose(val,aa[:,:j+1].sum(1),atol=1e-12)
    def ij(a,b):
        return np.mean([((a[i]-a[j])*(b[i]-b[j])).sum()/2 for i in range(len(a)) for j in range(len(b)) if i!=j])
    f = score.cov(a,b)
    np.testing.assert_allclose(f.mean(),ij(a,b))
    for i in range(len(a)):
        np.testing.assert_allclose(f[i],9*ij(a,b)-8*ij(np.delete(a,i,0),np.delete(b,i,0)))
    np.testing.assert_allclose(score.cov(p,a+b-p).mean(),ij(p,a)+ij(p,b)-ij(p,p))
    print("Covariance, projection and pseudovalue checks passed")


def trial(tmp):
    p = paths.TMP
    paths.TMP = score.TMP = fit.TMP = tmp
    score.ROOT = tmp
    fit.panels = lambda mode: np.random.default_rng(paths.BASE+7112).normal(size=(144,10))
    n = 8
    for key in ("0","1","A","B","U","J","C","D","F","Dp","Fp"):
        v = np.load(p/("dev"+key+".npy"))[:n]
        paths.put("test"+key,v)
    paths.put("test2",paths.load("test1")[::-1].copy())
    fit.predict()
    for k in "HLV":
        for a in "AB":
            for label in ("choice","test"):
                paths.put(label+k+a,paths.load(label+a)[:,:3])
    score.prepare()
    m = {}
    score.weights(m)
    score.behavior(m)
    score.coherence(m)
    score.witness()
    t = primary(m,np.ones((2,n)))
    print(len(m),"metrics",len(t),"tests with dev placeholders",paths.stats())
    assert len(t)==10
    for j in (2,5):
        np.testing.assert_allclose(m["splitS"+str(paths.AGES[j])].sum(1),m["S"][:,j],atol=1e-12)
    for k in m:
        assert np.isfinite(m[k]).all(),k


if __name__=="__main__":
    check()
    with tempfile.TemporaryDirectory() as d:
        trial(Path(d))
