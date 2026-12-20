"""Learn the query marginal and the additional dependence on W0 separately."""
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from panels import EYE, observe, panels
from paths import AGES, ROOT, TMP, load, put, stats

LAYER = (slice(16),slice(16,272),slice(272,None))
METHODS = {"U":"U","A":"A","C":"C","E":"AB","J":"J","K":"DF"}
TEMPS = (.25,1.,4.)


def features(z):
    yield EYE[z.argmax(-1)]
    for temp in TEMPS:
        yield softmax(z/temp,axis=-1).astype(float)


def average(zs):
    return [sum(parts)/len(parts) for parts in zip(*(features(z) for z in zs))]


def marginal(z,y,loo):
    order = y.argsort(axis=1)
    shape = z.shape if loo else z.shape[1:]
    yield np.full(shape,.1)
    for i in (-2,-1,-3):
        yield np.broadcast_to(EYE[order[:,i]],shape)
    for f in features(z):
        yield (f.sum(0)-f)/(len(f)-1) if loo else f.mean(0)


def fit_mix(fs, y, simplex):
    x = np.stack(fs).reshape(len(fs),-1)
    g = (x@x.T)/(y.size/10)
    b = x@y.ravel()/(y.size/10)
    if not simplex:
        g += .01*np.diag(g.diagonal())
    p = np.ones(len(b))/len(b)
    c = [dict(type="eq",fun=lambda w: w.sum()-1, jac=lambda w: np.ones_like(w))] if simplex else []
    res = minimize(lambda w: (.5*w@g@w-b@w,g@w-b),p,jac=True,method="SLSQP",
                   bounds=[(0.,None)]*len(b),constraints=c,options={"ftol":1e-13,"maxiter":200})
    assert res.success, res.message
    return res.x


def project(p):
    """Euclidean projection on each ten-class simplex."""
    q = np.sort(p,axis=-1)[...,::-1]
    shift = ((q.cumsum(-1)-1)/np.arange(1,11)).max(-1,keepdims=True)
    return np.maximum(p-shift,0.)


def prior(z,x,coef):
    return sum(c*f for c,f in zip(coef,marginal(z,x,False)))


def adjust(zs,coef):
    d = 0.
    for c,fs in zip(coef,zip(*(features(z) for z in zs))):
        if c>0:
            d = d+(c/len(fs))*sum(fs)
    return np.broadcast_to(d,zs[0].shape)


def probabilities(zs, dev_zs, base, coef):
    return project(base+adjust(zs,coef)-adjust(dev_zs,coef).mean(0))


def mfit(w0, v, target):
    """Ridge on same-coordinate movements so far. Two outputs, total and latest."""
    coefs = np.zeros((len(AGES),3,2,len(AGES)+2))
    z,t = v-w0[:,None], target-w0[:,None]
    inc = np.diff(target,axis=1,prepend=w0[:,None])
    for j in range(len(AGES)):
        for k,sl in enumerate(LAYER):
            x = np.stack([w0[:,sl],*z[:,:j+1,sl].transpose(1,0,2)],-1)
            y = np.stack([t[:,j,sl],inc[:,j,sl]],-1)
            e = np.array([(u[:,j,sl]**2).sum(1) for u in (z,t)])
            weight = 1/np.maximum(1.,(e/np.median(e,axis=1,keepdims=True)).max(0)/1.5)
            r = np.repeat(weight/weight.sum()/x.shape[1],x.shape[1])[:,None]
            x,y = x.reshape(-1,j+2),y.reshape(-1,2)
            mu, my = (r*x).sum(0),(r*y).sum(0)
            sd = np.sqrt((r*(x-mu)**2).sum(0)).clip(1.e-12)
            x = (x-mu)/sd
            b = np.linalg.solve(x.T@(r*x)+.10*np.eye(j+2),x.T@(r*(y-my)))/sd[:,None]
            coefs[j,k,:,:j+3] = np.vstack([my-mu@b,b]).T
    return coefs


def mpredict(w0,v,coefs):
    z = v-w0[:,None]
    out = np.empty((*v.shape[:2],2,432))
    for j in range(len(AGES)):
        for k,sl in enumerate(LAYER):
            x = np.stack([np.ones_like(w0[:,sl]),w0[:,sl],*z[:,:j+1,sl].transpose(1,0,2)],1)
            out[:,j,:,sl] = coefs[j,k,:,:j+3]@x
    out[:,:,0] += w0[:,None]
    return out


def paths(group,keys):
    return sum(load(group+k).astype(float) for k in keys)/len(keys)


def calibrate():
    x = panels("dev")
    wt = paths("dev","1")
    init = paths("dev","0")
    z = {k:observe(load("dev"+k),x)[0] for k in "1UABCDFJ"}
    y = EYE[z["1"].argmax(-1)]
    mix = np.stack([fit_mix(list(marginal(z["1"][:,j],x,True)),y[:,j],True)
                    for j in range(len(AGES))])
    print("marginal mix",mix)
    advice = dict(mix=mix,target=wt.astype(np.float32))
    for name,keys in METHODS.items():
        sim = paths("dev",keys)
        advice["weight"+name] = mfit(init,sim,wt)
        coeffs = []
        for j in range(len(AGES)):
            fs = average([z[k][:,j] for k in keys])
            bs = fit_mix([f-f.mean(0) for f in fs],y[:,j]-y[:,j].mean(0),False)
            coeffs.append(bs)
        advice["mix"+name] = np.stack(coeffs)
        print(name,"specific mix",advice["mix"+name])
        # Fourfold development forecast. Fit weights on starts outside the fold.
        pred = np.empty_like(sim)
        for k in range(4):
            keep = np.arange(len(init))%4 != k
            beta = mfit(init[keep],sim[keep],wt[keep])
            pred[~keep] = mpredict(init[~keep],sim[~keep],beta)[:,:,0]
        for target,label in ((sim,"raw"),(pred,"CV")):
            print(name,label,"W/frozen",((target-wt)**2).sum((0,2))/((init[:,None]-wt)**2).sum((0,2)))
        print(name,"mean raw choice agreement",np.mean([(z[k].argmax(-1)==z["1"].argmax(-1)).mean((0,2)) for k in keys],0))
    advice.update({"grid"+k:load("dev"+k) for k in "UABCDFJ"})
    np.savez_compressed(ROOT/"advice.npz",**advice)
    print("advice fitted on development",stats())


def predict():
    x = panels("test")
    f = dict(np.load(ROOT/"advice.npz"))
    put("query",x)
    dev = {k:observe(f["grid"+k],x)[0] for k in "UABCDFJ"}
    z = observe(f["target"],x)[0]
    p0 = np.stack([prior(z[:,j],x,f["mix"][j]) for j in range(len(AGES))])
    put("base",p0)
    w0 = paths("test","0")
    for k in ("U","A","B","C","D","F","J","Dp","Fp"):
        score,role = observe(load("test"+k),x)
        if len(k)==1:
            put("scores"+k,score)
            put("role"+k,role)
        put("choice"+k,score.argmax(-1).astype(np.int8))
        del score
    for name,keys in METHODS.items():
        v = paths("test",keys)
        put("what"+name,mpredict(w0,v,f["weight"+name]))
        z1 = [np.load(TMP/("scores"+k+".npy"),mmap_mode="r") for k in keys]
        p = np.empty_like(z1[0])
        for j in range(len(AGES)):
            p[:,j] = probabilities([a[:,j] for a in z1],[dev[k][:,j] for k in keys],p0[j],f["mix"+name][j])
        assert np.allclose(p.sum(-1),1.,atol=3.e-7)
        put("law"+name,p)
        del z1,p
    print("predictions ready",stats())


if __name__=="__main__":
    if sys.argv[1]=="dev":
        calibrate()
    elif sys.argv[1]=="held":
        predict()
    else:
        raise SystemExit("dev|held")
