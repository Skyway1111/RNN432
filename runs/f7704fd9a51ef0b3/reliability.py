"""Posthoc isolation of the dependence on the start, conditional on the 104-member panel."""
import numpy as np
from behavior import get
from diagnostic import cross, dot
from paths import IDX, ROOT, TMP, budget


def main():
    p = np.load(TMP/"law-U.npy",mmap_mode="r")
    d = np.load(ROOT/"detail.npz")
    observed = [get("test"+str(t),"eval") for t in (1,2)]
    n = len(p)
    out = []
    for j in range(len(IDX)):
        a = p[:,j].astype(float)
        wrong_start = (a.sum(0)-a)/(n-1)
        tr = [q[:,j].argmax(-1) for q in observed]

        def brier(q):
            at = [np.take_along_axis(q,z[...,None],-1)[...,0] for z in tr]
            return (1+np.square(q).sum(-1)-at[0]-at[1]).mean(1)

        z = a.reshape(n,-1)
        v = (dot(z,z)-cross(z))/a.shape[1]
        target = d["choice"][:,j]
        cov = (target[:,5]+v)*.5
        np.testing.assert_allclose(brier(a),target[:,3],atol=1.e-12)
        # Independent covariance check, using hard one-hot outcomes directly.
        c = a-a.mean(0)
        direct = sum(np.take_along_axis(c,k[...,None],-1).mean() for k in tr)*.5*n/(n-1)
        np.testing.assert_allclose(cov.mean(),direct,atol=1.e-12)
        out.append(np.stack([v,cov,target[:,5],cov-v*.25,brier(wrong_start),
                             brier(.5*(a+wrong_start)),target[:,3]],-1))
    np.savez_compressed(ROOT/"reliability.npz", rows=np.stack(out,1))
    print("posthoc conditional reliability, covariance checked independently", budget())


if __name__=="__main__":
    main()
