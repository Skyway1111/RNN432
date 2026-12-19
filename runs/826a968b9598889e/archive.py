"""Per-start evidence and stage digests. Reconstruct trajectories from cut states."""
from hashlib import sha256
import sys

import numpy as np

from base import CUT,ROOT,T,digest,log,read,write
from flow import inverse

FILE = ROOT/"evidence.npz"
STAGES = ("fork","mask","cut","pred","sites","tangent","trial","repeat",
          "score","repScore","account","sparse","anchor","count")
KEEP = {
    "fork": ("root",),
    "mask": ("O","mode"),
    "pred": ("L","first","s","valid","scales","top","hyp","f"),
    "tangent": ("proj","tangent","valid","scalar","eig"),
    "trial": (),
    "repeat": ()
}


def summarize(i):
    carry = {}
    out = {}
    for name in STAGES:
        row = read(name,i)
        out["hash_"+name] = np.bytes_(digest(row))
        if name in ("pred","trial","cut"):
            carry[name] = row
        for k in KEEP.get(name,row):
            data = row[k]
            out[name+"_"+k] = data.astype(np.float32) if name=="cut" else data
    a = carry["cut"]["A"]
    stock = carry["trial"]["w"][:,:,:T+1]
    d = np.diff(stock,axis=2)
    out["motion"] = (d**2).sum(-1)
    p = inverse(a[2],CUT)
    actual = carry["trial"]["edit"]*np.sqrt(p)
    forecast = carry["pred"]["edit"]*np.sqrt(p)
    out["force"] = np.stack([(actual**2).sum(-1),(forecast**2).sum(-1),
                             (forecast*actual).sum(-1),(forecast[:,::-1]*actual).sum(-1)],-1)
    return out


def data(indices):
    summaries = [summarize(i) for i in indices]
    res = {k:np.stack([r[k] for r in summaries]) for k in summaries[0]}
    res.update({"dev_"+k:v for k,v in read("calib",0).items()})
    res["index"] = np.array(indices)
    return res


def show(src):
    print("archive", len(src["index"]), digest(src), sum(v.nbytes for v in src.values()))
    for key in STAGES:
        h = sha256()
        for a in src["hash_"+key]:
            h.update(bytes(a))
        print("SHA256",key,len(src["index"]),h.hexdigest())


def load():
    with np.load(FILE) as f:
        return dict(f)


def verify(src, indices):
    for i in indices:
        summary = summarize(i)
        for k,r in summary.items():
            np.testing.assert_array_equal(r,src[k][i])
        log("matched stage digests and summaries",i)


if __name__=="__main__":
    if len(sys.argv)==1:
        show(load())
    elif sys.argv[1]=="restore":
        src=load()
        write("calib",0,**{k[4:]:v for k,v in src.items() if k.startswith("dev_")})
    elif sys.argv[1]=="collect":
        source = data(range(128))
        if FILE.exists():
            assert digest(load())==digest(source)
        else:
            np.savez_compressed(FILE,**source)
        show(source)
    elif sys.argv[1]=="dev":
        show(data([-1]))
    else:
        verify(load(),list(map(int,sys.argv[1:])))
