"""Select specific wrong answers from frozen probabilities alone."""
import sys
import numpy as np
from behavior import get, labels, panel
from paths import CUTS, ROOT, TMP, sha


def select():
    x = panel("eval")
    y = labels(x)
    n = round(len(x)*.01)
    data = {}
    for key in ("U","Q","prior"):
        p = np.load(TMP/f"law-{key}.npy",mmap_mode="r")
        ix, guess, prob = [], [], []
        for j in (2,5):
            a = p[:,j].copy()
            a[:, np.arange(len(y)), y] = -1
            c = a.argmax(-1)
            z = a.max(-1)
            idx = np.argpartition(-z, n-1, axis=-1)[:, :n]
            ranks = np.argsort(-np.take_along_axis(z,idx,axis=1),axis=1)
            idx = np.take_along_axis(idx,ranks,axis=1)
            ix.append(idx)
            guess.append(np.take_along_axis(c,idx,axis=1))
            prob.append(np.take_along_axis(z,idx,axis=1))
        for label, rows in zip(("index","guess","prob"),(ix,guess,prob)):
            data[f"{key}-{label}"] = np.stack(rows,1)
    np.savez_compressed(TMP/"specific.npz", **data)
    print("specific selections", n, sha(np.concatenate([v.ravel() for v in data.values()])))


def score():
    d = np.load(TMP/"specific.npz")
    t = [get(f"test{k}", "eval")[:,[2,5]].argmax(-1) for k in (1,2)]
    x = panel("eval")
    y = labels(x)
    out = {}
    for k in ("U","Q","prior"):
        idx = d[k+"-index"]
        guesses = d[k+"-guess"]
        proba = d[k+"-prob"]
        actual = np.stack([np.take_along_axis(v,idx,axis=-1) for v in t])
        assert (y[idx]!=guesses).all()
        hits = (actual == guesses).mean((0,-1))
        errors = (actual != y[idx]).mean((0,-1))
        out["hit-"+k] = hits
        out["err-"+k] = errors
        out["p-"+k] = np.broadcast_to(proba.mean(-1),hits.shape)
        if k=="U":
            out["input"] = x[idx[0,:,0]]
            out["examples"] = np.column_stack([idx[0,:,0], y[idx[0,:,0]],guesses[0,:,0],proba[0,:,0],actual[:,0,:,0].T])
        print(k,"predicted specific wrong, actual specific wrong, any error", proba.mean((0,2)), hits.mean(0), errors.mean(0))
    np.savez_compressed(ROOT/"specific.npz", **out)


if __name__ == "__main__":
    select() if sys.argv[1]=="select" else score()
