"""Reduce each initialization to one paired row. No training or fitted parameters."""
from functools import lru_cache
import sys
import time

import numpy as np

from behavior import CAP, clock, forward, gain, get, labels, panel
from paths import CUTS, IDX, ROOT, TMP, budget, sha
from primary import bootstrap, inference
from weights import BLOCKS, METHODS, fields, load, panel as displacement


def norm(a):
    return np.einsum("...i,...i->...", a, a)


def pooled(pair, fn):
    return (fn(pair[0])+fn(pair[1]))*.5


def wstats(m, name, prediction, truth, detail=False):
    a, b = truth
    diff2 = ((prediction-a)**2 + (prediction-b)**2)*.5
    m["sse-"+name] = diff2.sum(-1)
    if not detail:
        return
    for k, block in zip("aRO", BLOCKS):
        m[f"sse-{k}-{name}"] = diff2[..., block].sum(-1)
    m["sign-"+name] = pooled(truth, lambda y: .5+.5*np.sign(prediction*y).mean(-1))
    m["cos-"+name] = pooled(truth, lambda y: (prediction*y).sum(-1)/np.maximum(np.sqrt(norm(prediction)*norm(y)), 1e-35))
    m["energy-"+name] = norm(prediction)


def weights(m, starts):
    truth = [displacement(starts, load("test", k)[:, IDX].astype(float)) for k in (1,2)]
    a, b = truth
    m["sse-floor"] = .5*norm(a-b)
    for k, block in zip("aRO", BLOCKS):
        m[f"sse-{k}-floor"] = .5*norm((a-b)[..., block])
    m["sign-sibling"] = .5+.5*np.sign(a*b).mean(-1)
    m["cos-sibling"] = (a*b).sum(-1)/np.maximum(np.sqrt(norm(a)*norm(b)), 1.e-35)
    wstats(m, "zero", np.zeros_like(a), truth, True)
    for path in sorted(TMP.glob("w-*.npy")):
        tag = path.stem[2:]
        p = np.load(path, mmap_mode="r")
        wstats(m, tag, p, truth, tag in ["U", "Q", "C", "Ur", "Qr", "Fr", "Cr", "Us", "init", "UF"])
        if tag == "U":
            # Direct increment estimator and change between consecutive predicted means.
            m["inc-difference"] = pooled(truth, lambda g: norm(np.diff(p[:,:,0], axis=1, prepend=0)-g[:,:,1]))
            m["sse-wrong-start"] = pooled(truth, lambda g: norm(np.roll(p, 1, 0)-g))
        if tag in ("Ur", "Qr", "Cr", "Fr"):
            pabs = starts[:, None]+p[:, :, 0]
            m["abs-weight-"+tag] = norm(pabs)
    transfer = np.load(TMP/"transfer.npy")
    m["sse-transfer"] = pooled(truth, lambda g: norm(transfer-g[:, -1,:2]))
    m["abs-weight-target"] = pooled(truth, lambda g: norm(starts[:, None]+g[:,:,0]))
    for tag in ("K", "L"):
        z = np.load(TMP/f"adjust-{tag}.npz")
        p = displacement(starts, z["state"].astype(float))
        wstats(m, tag, p, [a[:, :3], b[:, :3]], True)
    return truth


def choices(m, tag, ch, tr, y):
    def scores(g):
        same = ch == g
        err = g != y
        assert (err.sum(-1) > 0).all()
        return np.stack([same.mean(-1), (same & err).sum(-1)/err.sum(-1),
                         (same & err).mean(-1), ((ch != y) != err).mean(-1)], -1)
    s = pooled(tr, scores)
    for i, typ in enumerate(["same", "wrong", "wrongmass", "errmiss"]):
        m[typ+"-"+tag] = s[..., i]


def probabilities(m, tag, tr, y):
    p = np.load(TMP/f"law-{tag}.npy", mmap_mode="r")
    brier = []
    ebrier = []
    modal = []
    hardwrong = []
    conditional = []
    flag = []
    for j in range(len(CUTS)):
        q = p[:, j].astype(float)
        row = np.arange(len(y))
        pp = q[:, row, y]
        targets = [t[:, j] for t in tr]
        def b(q, t):
            return 1.+norm(q)-2*np.take_along_axis(q, t[..., None], axis=-1)[..., 0]
        brier.append(pooled(targets, lambda t: b(q, t).mean(-1)))
        ebrier.append(pooled(targets, lambda t: ((pp-(t==y))**2).mean(-1)))
        modal.append(q.argmax(-1))
        q[:, row, y] = 0.
        hardwrong.append(q.argmax(-1))
        q /= np.maximum(q.sum(-1, keepdims=True), 1e-300)
        conditional.append(pooled(targets, lambda t: (b(q, t)*(t != y)).sum(-1)/(t != y).sum(-1)))
        ix = np.argpartition(pp, len(y)//10, axis=1)[:, :len(y)//10]
        flag.append(pooled(targets, lambda t: np.take_along_axis(t != y, ix, axis=1).mean(1)))
    m["brier-"+tag] = np.stack(brier, 1)
    m["errbrier-"+tag] = np.stack(ebrier, 1)
    m["whichwrong-"+tag] = np.stack(conditional, 1)
    m["flag-"+tag] = np.stack(flag, 1)
    choices(m, "modal-"+tag, np.stack(modal, 1), tr, y)
    q = np.stack(hardwrong, 1)
    m["oraclewrong-"+tag] = pooled(tr, lambda t: (q==t).sum(-1)/(t!=y).sum(-1))


def behavior(m, w0):
    y = labels(panel("eval"))
    tr = [get("test"+str(k), "eval").argmax(-1).astype(np.int8) for k in (1,2)]
    a, b = tr
    m["brier-floor"] = (a != b).mean(-1)
    m["errbrier-floor"] = .5*((a!=y) != (b!=y)).mean(-1)
    m["brier-solver"] = (a!=y).mean(-1)+(b!=y).mean(-1)
    m["same-sibling"] = 1.-m["brier-floor"]
    m["wrong-sibling"] = pooled(tr, lambda g: ((a==b)&(g!=y)).sum(-1)/(g!=y).sum(-1))
    m["errrate"] = m["brier-solver"]*.5
    m["same-solver"] = 1.-m["errrate"]
    sr = [get("test"+str(k), "role") for k in (1,2)]
    m["role-sibling"] = (sr[0]==sr[1])*1.
    inp = np.where(w0[:,:16].max(1)>0, w0[:,:16].argmax(1), -1)
    m["role-input"] = pooled(sr, lambda g: 1.*(inp[:, None]==g))
    for tag in METHODS:
        c = get("test"+tag, "eval").argmax(-1).astype(np.int8)
        choices(m, tag, c, tr, y)
        if tag == "U":
            choices(m, "mispaired", np.roll(c, 1, 0), tr, y)
            for k, idx in enumerate(np.array_split(np.arange(len(y)), 2)):
                choices(m, f"panel{k}", c[..., idx], [v[..., idx] for v in tr], y[idx])
        role = get("test"+tag, "role")
        m["role-"+tag] = pooled(sr, lambda g: 1.*(role==g))
    for tag in ["prior", *METHODS]:
        probabilities(m, tag, tr, y)
    for tag in ("K", "L"):
        c = np.load(TMP/f"adjust-{tag}.npz")["choice"]
        choices(m, tag, c, [v[:, :3] for v in tr], y)
    return tr


def aggregate(m):
    ag = [get(f"test{k}", "ag") for k in (1,2)]
    tc = [clock(get(f"test{k}", "acc"))*1. for k in (1,2)]
    m["ag-target"] = np.mean(ag, axis=0)
    m["ag-floor"] = .5*(ag[0]-ag[1])**2
    m["clock-ab"] = np.stack(tc, 1)
    m["clock-floor"] = .5*(tc[0]-tc[1])**2
    base = clock(get("dev1", "acc"))
    for tag in ["prior", *METHODS]:
        if tag == "prior":
            pairs = [("prior", get("dev1", "ag").mean(0), np.mean(base)),
                     ("median", np.median(get("dev1", "ag"),0), np.median(base))]
        else:
            z = np.load(TMP/f"cal-{tag}.npz")
            pairs = [(tag, get("test"+tag,"ag"), clock(get("test"+tag, "acc"))),
                     (tag+"cal", z["ag"], z["clock"])]
        for name, g, h in pairs:
            m["ag-"+name] = np.broadcast_to(g, ag[0].shape)
            m["ag-mae-"+name] = pooled(ag, lambda t: abs(t-g))
            m["ag-mse-"+name] = pooled(ag, lambda t: (t-g)**2)
            m["clock-"+name] = np.broadcast_to(h, tc[0].shape)
            m["clock-mae-"+name] = pooled(tc, lambda t: abs(t-h))
            m["clock-mse-"+name] = pooled(tc, lambda t: (t-h)**2)


def collect():
    m = {}
    starts = load("test", 0).astype(float)
    weights(m, starts)
    print("weight scores", budget())
    behavior(m, starts)
    print("choice scores", budget())
    aggregate(m)
    assert all(np.isfinite(v).all() and len(v)==len(starts) for v in m.values())
    inference(m, bootstrap(len(starts)))
    np.savez_compressed(ROOT/"metrics.npz", **m)
    print("metrics", len(m), budget())


if __name__ == "__main__":
    collect()
