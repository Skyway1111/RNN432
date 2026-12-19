"""Post-score diagnostic. Keep the matched H forcing but use finite AdamW updates."""
import sys
import numpy as np

from base import ROOT, answer, file, normal, seed
from flow import step
from score import Target, scores


def one(i):
    with np.load(file("start",i)) as z:
        initial = z["state"]
    with np.load(file("prior",i)) as z:
        H = z["H"]
    with np.load(file("matched2_",i)) as z:
        g,f = z["g"],z["f"]
        ordinary = z["w"][-1,0]
        linear = z["d"][-1,6]
    live = np.stack([initial,initial],axis=1)
    for t in range(128):
        d = .5*(live[0,0]-live[0,1])
        change = H@d-f[t]
        live = step(live,np.stack((g[t]+change,g[t]-change)),t)
    # Match the baseline H forecast's common center exactly.
    d = .5*(live[0,0]-live[0,1])
    with np.load(file("trial2_",i)) as z:
        actual = z["states"][-1,0,:,0]
    x = normal(seed(i,5),16384)
    obs = Target(scores(actual,x),answer(x))
    c,e = obs.compare(scores(np.stack((ordinary+d,ordinary-d)),x))
    coord = int(abs(linear).argmax())
    return np.r_[e,c[:2,:2].ravel(),coord,linear[coord],d[coord],.5*(actual[0,coord]-actual[1,coord])]


def evaluate():
    out = np.stack([one(i) for i in range(112)])
    rng = np.random.default_rng(2115000)
    draw = rng.integers(112,size=(20000,112))
    def ratio(a,b):
        return np.r_[a.sum()/b.sum(),a[draw].sum(1)/b[draw].sum(1)]
    def line(name,v):
        print(name,v[0],np.quantile(v[1:],[.025,.975]))
    print("Saturation diagnostic. MSE / zero and ordered all, wrong F1")
    def report(k,e,c):
        s = [ratio(e[:,0],e[:,1]),*[ratio(c[:,0,j],c[:,1,j]) for j in (0,1)]]
        for name,v in zip(("MSE","all","wrong"),s):
            line(k+" "+name,v)
        return s
    target = report("live H",out[:,:4],out[:,4:8].reshape(-1,2,2))
    with np.load(ROOT/"evidence.npz") as z:
        for name in ("H","smooth","jump"):
            prefix = "128/forecast/"+name+"/"
            e = z[prefix+"error"]
            alternative = report(name,e,z[prefix+"count"])
            line("live H minus "+name+" wrong F1",target[2]-alternative[2])
            print(name,"vs finite, tail cases 76 and 57, MSE rel zero",
                  np.c_[e[:,0]/e[:,1],out[:,0]/out[:,1]][[76,57]])
    print("max absolute H direction per start, coordinate, H, live H, actual")
    print(out[[76,57],8:])
    print("worst 3 by live H logit squared error",np.argsort(out[:,0])[-3:])
    print("all finite",np.isfinite(out).all())
    for i,row in enumerate(out):
        print("saturation",i,*row)


if __name__=="__main__":
    if len(sys.argv)>1:
        for i in map(int,sys.argv[1:]):
            print(i,one(i))
    else:
        evaluate()
