"""Out-of-start RMS error organized by geometry and virtual movement."""
import sys
import numpy as np
from paths import IDX, ROOT, TMP, budget, sha
from weights import BLOCKS, load, panel as movement, trajectory

NAMES = ("geometry", "mag", "source", "both")


def groups(w0, delta):
    # delta axes: starts, ages, movement/increment, coordinate.
    shape = delta.shape
    geo = np.r_[np.zeros(16), (1+np.eye(16)).ravel(), np.full(144, 3), np.full(16, 4)].astype(int)
    geo = np.broadcast_to(geo, shape)
    win = (w0[:, None, :16]+delta[:,:,0,:16]).argmax(-1)
    src = win[:, :, None, None] == np.arange(432)%16
    mag = np.zeros(shape, dtype=int)
    for sl in BLOCKS:
        u = abs(delta[...,sl])
        # Relative to other entries in the same layer, with ties kept together.
        lim = np.quantile(u, [.5, .9, .98], axis=-1)[..., None]
        mag[..., sl] = (u[None]>lim).sum(0)
    return geo, 4*geo+mag, 2*geo+src, 8*geo+2*mag+src


def fit():
    w0 = load("dev",0).astype(float)
    truth = movement(w0, load("dev",1)[:,IDX].astype(float))
    sim = movement(w0, load("dev","U")[:,IDX].astype(float))
    est = []
    for i in range(len(w0)):
        train = np.flatnonzero(np.arange(len(w0)) != i)
        ids = np.r_[train, i]
        est.append(trajectory(w0[ids], truth[train], sim[ids])[0])
    res = (truth[:,:,:2]-np.asarray(est))**2
    tables = {}
    for name, group, factor in zip(NAMES, groups(w0, sim[:,:,:2]), [1,4,2,8]):
        table = np.empty((6,2,5*factor))
        for j in range(6):
            for k in range(2):
                g = group[:,j,k].ravel()
                n = np.bincount(g, minlength=5*factor)
                s = np.bincount(g, weights=res[:,j,k].ravel(), minlength=5*factor)
                if name == "geometry":
                    table[j,k] = s/n
                else:
                    prior = np.repeat(tables["geometry"][j,k], factor)
                    table[j,k] = (s+24*prior)/(n+24)
        tables[name] = table
        print("variance table", name, sha(table))
    np.savez(ROOT/"spread.npz", **tables)
    print("frozen leave-one-out RMS", budget())


def variances(w0, delta):
    with np.load(ROOT/"spread.npz") as f:
        return {k: f[k][np.arange(6)[None,:,None,None], np.arange(2)[None,None,:,None], g]
                for k,g in zip(NAMES, groups(w0, delta))}


def score():
    w0 = load("test",0).astype(float)
    tr = [movement(w0, load("test",k)[:,IDX].astype(float))[:,:,:2] for k in (1,2)]
    u = np.load(TMP/"w-U.npy")[:,:,:2]
    raw = np.load(TMP/"w-Ur.npy")[:,:,:2]
    r1,r2 = [(p-u)**2 for p in tr]
    sq = (r1+r2)*.5
    rows = {}
    for tag, v in variances(w0,raw).items():
        assert (v>0).all()
        cov = .5*((r1<=1.96**2*v)*1.+(r2<=1.96**2*v))
        rows["score-"+tag] = (np.log(v)+sq/v).mean(-1)
        rows["cover-"+tag] = cov.mean(-1)
        rows["power-"+tag] = v.sum(-1)
        rows["std2-"+tag] = (sq/v).mean(-1)
        for k, sl in zip("aRO", BLOCKS):
            rows[f"score-{k}-{tag}"] = (np.log(v[...,sl])+sq[...,sl]/v[...,sl]).mean(-1)
    np.testing.assert_allclose(sq.sum(-1), np.load(ROOT/"metrics.npz")["sse-U"][:,:,:2])
    np.savez_compressed(ROOT/"uncertainty.npz", **rows)
    print("calibration scores", budget())


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else score()
