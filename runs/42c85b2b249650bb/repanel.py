"""Repeat the choice and detector endpoints on fresh queries, with no changes to advice."""
import hashlib
import sys
import numpy as np
from fit import METHODS,prior,probabilities
from panels import EYE,observe
from paths import BASE,ROOT,TMP,load,stats
from score import cov


def panel():
    return np.vstack([np.random.default_rng(BASE+k).standard_normal((2048,10)) for k in (6004,6005)])


def predict():
    x = panel()
    f = dict(np.load(ROOT/"advice.npz"))
    dev = {k:observe(f["grid"+k][:,-1],x)[0] for k in "ABUC"}
    base = prior(observe(f["target"][:,-1],x)[0],x,f["mix"][-1])
    raw = {k:observe(load("test"+k)[:,-1],x)[0] for k in "ABUC"}
    out = {}
    for tag in "EUC":
        keys = METHODS[tag]
        out["p"+tag] = probabilities([raw[k] for k in keys],[dev[k] for k in keys],base,f["mix"+tag][-1]).astype("f4")
    for key in ("A","B","D","F","Dp","Fp"):
        z,d = observe(load("test"+key)[:,2],x)
        out["c"+key] = z.argmax(-1).astype(np.int8)
        out["d"+key] = d
    path = TMP/"repanel.npz"
    np.savez(path,**out)
    print("extra query forecasts",hashlib.sha256(path.read_bytes()).hexdigest(),stats())


def score():
    x = panel()
    mass = len(x)
    f = dict(np.load(TMP/"repanel.npz"))
    q = [observe(load("test"+k)[:,[2,-1]],x) for k in "12"]
    a,b = [z.argmax(-1) for z,_ in q]
    da,db = [d[:,-1] for _,d in q]
    y1,y2 = EYE[a[:,-1]],EYE[b[:,-1]]
    m = {"S":cov(y1,y2)/mass}
    for tag in "EUC":
        p = f["p"+tag].astype(float)
        m[tag] = cov(p,y1+y2-p)/mass
    for tag,keys in (("E","AB"),("K","DF"),("P",("Dp","Fp"))):
        m["raw"+tag] = np.mean([(f["c"+k]==y[:,0]).mean(-1) for k in keys for y in (a,b)],0)
    m["same"] = cov(f["cA"]==f["cB"],a[:,-1]==b[:,-1])/mass
    m["sel"] = f["dA"]==f["dB"]
    m["hit"] = da==db
    np.savez_compressed(ROOT/"repanel-stats.npz",**m)
    print("fresh panel checked",stats())


if __name__=="__main__":
    predict() if sys.argv[1]=="forecast" else score()
