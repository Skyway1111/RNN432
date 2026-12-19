"""Cross the predicted saddle at fixed decisions, then shift its location through the gradient."""
import sys
import numpy as np

from az import centers as c, overlap as o
from edits import POWER
from law import ideal, covector, symmetric, stiffness, critical
from train import train, rates
from records import DEV, load, save, stats

SLOPES = np.array([20.,40.,80.]) if DEV else np.array([24.,48.,96.])
LAM = np.arange(6., 29., 2.)
MODES = ["N","drop","double","sham"]
AGE, AMP, SCALE = 3072,.2,.08
H = np.array([32,64,128,256])


def setup():
    s,l = [v.ravel() for v in np.meshgrid(SLOPES,LAM,indexing="ij")]
    pair = []
    for sign in [-1., 1.]:
        th = symmetric(s,l,sign*AMP/2,sign*AMP/2)
        base = np.zeros((len(s),3,10))
        base[:,0,0] = 1.
        base[:,0] = c.expand(base[:,0],th)
        vv = (SCALE*c.FREQUENCY/ideal(th))**2
        base[:,2] = vv[:,[0,1,4,5,6,7,2,3,2,3]]*(1-.999**AGE)
        np.testing.assert_allclose(c.pack(base,AGE)[0], th, atol=1e-13)
        np.testing.assert_allclose(stats(base[:,0])[0], sign*AMP)
        assert max(o.mass(base[:,0],base[:,0])[:,2]) < 1e-12
        pair.append(base)
    states = np.repeat(np.stack(pair,1)[:,None],len(MODES),1).reshape(-1,3,10)
    cfg = np.tile(np.repeat([POWER[tag] for tag in MODES],2,axis=0),(len(s),1))
    return states,cfg,s,l


def theory(s,l,exact=False):
    G,b = covector(symmetric(s,l,AMP/2,AMP/2),1,exact)
    preds = []
    for tag in MODES:
        d = {"N":1,"drop":0,"double":2,"sham":1}[tag]
        if exact:
            _,raw = covector(symmetric(s,l,AMP/2,AMP/2),d,True)
            if tag == "sham":
                _,cut = covector(symmetric(s,l,AMP/2,AMP/2),0,True)
                raw += (cut-b)*[1,-1]
        else:
            raw = stiffness(s,l,d).sum(-1)*AMP/2
            if tag == "sham":
                diff = stiffness(s,l,0)-stiffness(s,l,1)
                raw += diff.sum(-1)*AMP/2*[1,-1]
        pred = np.linalg.solve(G,raw[...,None]).sum(1)
        t = np.arange(1,H[-1]+1)
        dt = np.cumsum(rates()[AGE:AGE+len(t),0]*(1-.9**t))[H-1]
        preds.append(1 + pred*dt/(SCALE*AMP))
    return np.stack(preds,1).reshape(len(SLOPES),len(LAM),len(MODES),len(H))


def freeze():
    z,cfg,s,l=setup()
    seed = np.arange(2380100,2380108) if DEV else np.arange(2384000,2384192)
    thresholds = np.array([[critical(q,d) for d in (1,0,2)] for q in SLOPES])
    save("onsetp",seed=seed,init=z,cfg=cfg,asym=theory(s,l),finite=theory(s,l,True),
         critical=thresholds,slope=SLOPES,lam=LAM,h=H)


def run():
    d=load("onsetp")
    w=np.broadcast_to(d["init"],(len(d["seed"]),*d["init"].shape))
    path,info=train(d["seed"],w,AGE,AGE+H,d["cfg"],2)
    W=path[:,:,:,0].reshape(len(w),len(SLOPES),len(LAM),len(MODES),2,len(H),10)
    z=stats(W)[0]
    save("onset",seed=d["seed"], z=z, info=info[:,:,3:].sum(1), sample=W[:4])
    if DEV:
        print(np.round(((z[...,1,:]-z[...,0,:])/(2*AMP)).mean(0)[...,2],5))


if __name__ == "__main__":
    if sys.argv[1] in ("freeze","pilot"):
        freeze()
    if sys.argv[1] in ("run","pilot"):
        run()
