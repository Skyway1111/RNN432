"""Replay a sealed forecast and ordinary target. Verify scores via a second forward path."""
import sys
import time
import numpy as np
import torch
from az import learner
from behavior import get, panel
from design import batches, grid, run
from paths import BASE, BIN, CUTS, H, IDX, ROOT, TMP, budget, sha
from weights import load

torch.set_num_threads(1)


def permute(x, perm):
    leading = x.shape[:-1]
    a = x[..., :16][...,perm]
    r = x[...,16:272].reshape(*leading,16,16)[...,perm,:][...,perm]
    o = x[...,272:].reshape(*leading,10,16)[...,perm]
    return np.concatenate([a, r.reshape(*leading,256), o.reshape(*leading,160)], -1)


def independent(w, xx, compare=False):
    # Unit-first tensor order. Accumulate detector fit against the running record directly.
    x = torch.tensor(xx.T.copy(), dtype=torch.float64)
    a, r, o = torch.tensor(w.astype(float)).split([16,256,160])
    h = torch.zeros((16, len(xx)), dtype=x.dtype)
    u = torch.zeros(len(xx), dtype=x.dtype)
    err = torch.zeros(16, dtype=x.dtype)
    for v in x:
        h = torch.relu(torch.addmm(a[:,None]*v, r.view(16,16), h))
        inc = torch.relu(v-u)
        u = u+inc
        err += (h[:,:2048]/a[:,None]-inc[:2048]).square().sum(1)
    c = torch.where(a>0, err, torch.inf).argmin().item() if (a>0).any() else -1
    logits = o.view(10,16) @ h
    pair = (logits.float().argmax(0).numpy(), c)
    if compare:
        return *pair, int(np.sum(logits.argmax(0).numpy() != pair[0]))
    return pair


def verify_forward():
    truth = np.load(ROOT/"metrics.npz")
    x = panel("eval")
    y = np.argpartition(x, -2, axis=1)[:, -2]
    probs = [np.load(TMP/f"law-{tag}.npy", mmap_mode="r") for tag in ("U","Q","prior")]
    checked = disagreements = roles = float_changes = 0
    for t in (2,5):
        choices, detects = [], []
        for tag in ("U","1","2"):
            zz = get("test"+tag, "eval")
            labels = []
            r = []
            for i,w in enumerate(load("test",tag)[:,IDX[t],0]):
                g, c, changes = independent(w,x,True)
                float_changes += changes
                labels.append(g)
                r.append(c)
                checked += len(x)
                disagreements += int(np.sum(g != zz[i,t].argmax(1)))
                roles += int(c != get("test"+tag, "role")[i,t])
            choices.append(np.stack(labels))
            detects.append(np.array(r))
        p, a, b = choices
        hits = .5*((p==a).mean(1)+(p==b).mean(1))
        wrong = np.mean([np.array([np.mean(q[tg!=y]==tg[tg!=y]) for q,tg in zip(p,z)]) for z in (a,b)],0)
        pred = np.mean([detects[0] == u for u in detects[1:]],0)
        for v, key in zip((hits, wrong, pred), ("same-U","wrong-U","role-U")):
            np.testing.assert_allclose(v, truth[key][:,t], rtol=0, atol=2.e-6)
        print("torch endpoints", CUTS[t], "agreement, mistake, detector", hits.mean(), wrong.mean(), pred.mean())
        for pp, tag in zip(probs, ("U","Q","prior")):
            rows = []
            for i in range(len(a)):
                law = pp[0 if len(pp)==1 else i, t].astype(float)
                score = sum(np.square(law-np.eye(10)[g[i]]).sum() for g in (a,b))/(2*len(x))
                rows.append(score)
            np.testing.assert_allclose(rows, truth["brier-"+tag][:,t], rtol=0, atol=2.e-6)
    print("independent argmax count", checked, "differences", disagreements, "detector differences", roles)
    print("FP64 to FP32 argmax changes", float_changes)
    print("independent one-hot residual Brier passes at both ages", budget())


def verify_sse():
    u = np.load(TMP/"w-U.npy")
    w0 = load("test", 0).astype(float)
    y = np.load(ROOT/"metrics.npz")
    for t in (2,5):
        errs, incs, signs = [], [], []
        for rep in (1,2):
            raw = load("test",rep).astype(float)
            w = raw[:,IDX[t],0]
            prev = raw[:,IDX[t-1],0]
            d = w-prev
            errs.append(np.linalg.norm((w0+u[:,t,0])-w, axis=-1)**2)
            incs.append(np.linalg.norm(u[:,t,1]-d, axis=-1)**2)
            p = load("test","U")[:,IDX[t],0] - load("test","U")[:,IDX[t-1],0]
            valid = (p!=0)&(d!=0)
            signs.append(np.where(valid,(p>0)==(d>0),.5).mean(1))
        for est, target in zip((errs,incs,signs), [y["sse-U"][:,t,0], y["sse-U"][:,t,1], y["sign-Ur"][:,t,1]]):
            np.testing.assert_allclose(np.mean(est,0),target,rtol=1e-12)
    print("independent W, displacement and sign metrics pass", budget())


def exact():
    # Different chunk boundaries verify replay when the training batches are known.
    t0 = time.process_time()
    state = learner.initial(BASE)
    rng = np.random.Generator(np.random.PCG64(BASE+1000))
    expected = load("test",1)[0]
    for j in range(H//128):
        x = rng.standard_normal(128*10*1024, dtype=np.float32).reshape(128,10,1024)
        learner.advance(state, 128*j, x)
        if j % 4 == 3:
            np.testing.assert_array_equal(state, expected[j//4])
    print("known future stream, exact 64/64 W,m,v states; final digest", sha(state), "CPU", time.process_time()-t0)


def gauge(count=12):
    seq = batches("U", grid("U"))
    starts, pred = load("test",0), load("test","U")
    perm = np.arange(16)[::-1]
    rows = []
    for i in range(count):
        w0 = starts[i]
        rev = permute(w0,perm)
        assert len(np.unique(w0[:16])) == 16
        # Canonical inputs coincide exactly, so deterministic replay gives one path.
        np.testing.assert_array_equal(permute(w0,np.argsort(w0[:16])), permute(rev,np.argsort(rev[:16])))
        rerun = permute(run(rev, seq, "U"), perm)
        if not i:
            np.testing.assert_array_equal(run(w0,seq,"U"), pred[i])
        w = pred[i,IDX,0].astype(float)
        wp = rerun[IDX,0].astype(float)
        x = panel("eval")[:2048]
        c = np.array([np.mean(independent(g,x)[0]!=independent(h,x)[0]) for g,h in zip(w,wp)])
        rows.append(np.stack([np.square(w-wp).sum(-1),np.square(w-w0).sum(-1),c],-1))
    out = np.asarray(rows)
    np.savez_compressed(ROOT/"gauge.npz", rows=out)
    print("U exact repeat all taps. Hidden order reversed at initialization then undone at forecasts.",count)
    print("W drift SSE over movement", out[:,:,0].sum(0)/out[:,:,1].sum(0))
    print("choice difference", out[:,:,2].mean(0), "canonical-input identity passes", budget())


if __name__ == "__main__":
    if len(sys.argv)==1 or sys.argv[1]=="scores":
        verify_sse()
        verify_forward()
        exact()
    if len(sys.argv)==1 or sys.argv[1]=="gauge":
        gauge()
