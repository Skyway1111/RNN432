"""Exploratory receiver choices before revealing either suffix."""
import sys

import numpy as np
from scipy.special import ndtr

from cases import CAL, CUTS, O, T, TEST, base, ci, models, quartets, vector
from edits import Eval, avg, energy, joint, mean
from run import cost
from stress import pairkey


def truncated(b, w, t, high):
    """E[(b+wZ)+ | Z>t] or E[(b+wZ)+ | Z<t], Z standard normal."""
    root = -b / w
    lo, hi = np.where(w>0, root, -np.inf), np.where(w>0, np.inf, root)
    if high:
        lo = np.maximum(lo,t)
    else:
        hi = np.minimum(hi,t)
    p = np.where(lo>0, ndtr(-lo)-ndtr(-hi), ndtr(hi)-ndtr(lo))
    moment = (np.exp(-lo**2/2)-np.exp(-hi**2/2)) / np.sqrt(2*np.pi)
    return np.where(hi>lo, b*p + w*moment, 0) / ndtr(-t if high else t)


def check():
    from scipy.integrate import quad
    err = []
    for b,w in ((2,3), (-2,3), (0.5,-1), (-3,-2)):
        for t in (-2.,-.25,1.5,3.):
            for high in (True,False):
                lo,hi = (t,np.inf) if high else (-np.inf,t)
                edges = [lo,*([-b/w] if lo < -b/w < hi else []),hi]
                def f(z):
                    return max(0,b+w*z)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
                q = sum(quad(f,l,h,epsabs=1e-14)[0] for l,h in zip(edges,edges[1:]))
                err.append(abs(q / ndtr(-t if high else t)-truncated(b,w,t,high)))
    print("Conditional means vs 32 independent quadratures max error", max(err))
    assert max(err)<1e-10


def pulse_table(m, k):
    pulse = m.forward(np.eye(k)) @ m.wh.T
    finite = np.maximum(0,pulse + 2*m.wi)-np.maximum(0,pulse - m.wi)
    return pulse, finite


def predict(m,c,cal):
    # Use the two positions, then an independent calibration, then both ordered prefixes.
    k, r = c.k, np.arange(len(c.w))
    contrast = m.wo[c.a]-m.wo[c.b]
    prod = m.scores(k)["prod"]
    pulse, finite = pulse_table(m, k)
    table = np.zeros((k*k,len(m.wi)))
    np.add.at(table, pairkey(cal.c), cal.contrib * cal.w[:,None])
    prefix = c.x[:,0,:,:k]
    pre = m.forward(prefix) @ m.wh.T
    z = []
    for high, t in ((True,c.a), (False,c.b)):
        z.append(truncated(pre,m.wi,prefix[r,0,t][:,None,None],high))
    h = np.stack(z,1)
    u = (h[:,0,0]-h[:,0,1]-h[:,1,0]+h[:,1,1])/4
    logits = h @ m.wo.T
    # Which unit leaves the smallest worst-case margin at mean conditional logits?
    margin = np.empty_like(u)
    for i, col in enumerate(m.wo.T):
        updated = logits - O * T[:,:,None] * (u[:,i,None,None,None] * col)
        y = np.take_along_axis(updated,c.y[...,None],axis=3)[...,0]
        np.put_along_axis(updated,c.y[...,None],-np.inf,axis=3)
        margin[:,i] = (y - updated.max(3)).min((1,2))
    choice = dict(globalProd=np.full(len(r),prod.argmax()),
                  pairProd=(abs(contrast*m.wi)).argmax(1), pairOut=abs(contrast).argmax(1),
                  saturated=(contrast*np.sign(m.wi)*(pulse[c.a]-pulse[c.b])).argmax(1),
                  finite=(contrast*(finite[c.a]-finite[c.b])).argmax(1),
                  pairCal=table[pairkey(c)].argmax(1), condI=(contrast*u).argmax(1),
                  condMargin=margin.argmin(1))
    return choice, logits, u


def evaluate(m,c,cal):
    choices, forecast, expected = predict(m,c,cal)
    e = Eval(m,c)
    r = np.arange(len(c.w))
    by_policy = {}
    j0 = joint(e.acc)
    original = forecast.argmax(-1)
    pk = choices["pairProd"]
    d0 = e.u[r,pk,None] * m.wo.T[pk]
    ref = np.sqrt(energy(d0))
    for key,i in choices.items():
        d = e.u[r,i,None] * m.wo.T[i]
        edited = e.edited(T*d[:,None]).argmax(-1)
        clamp = (T + np.sign(m.wi[i])[:,None,None]) * d[:,None]
        loss = j0 - joint(edited == c.y)
        bounded = j0 - joint(e.did(clamp))
        # Equal centered norm relative to the per-position product policy.
        length = np.sqrt(energy(d))
        common = np.minimum(length,ref)
        def equal(x, norm):
            dose = np.divide(common,norm,out=np.zeros_like(norm),where=norm>0)
            return joint(e.did(T*(x*dose[:,None])[:,None]))
        advantage = equal(d0,ref)-equal(d,length)
        estimate = expected[r,i,None]*m.wo.T[i]
        altered = (forecast - O * T[:,:,None] * estimate[:,None,None]).argmax(-1)
        pred = joint(original==c.y)-joint(altered==c.y)
        by_policy[key] = np.stack([loss, bounded, advantage,
                                  avg(altered==edited), avg(original==edited), avg(edited==c.y),
                                  pred==loss, loss==0, c.pair(estimate-d)*4],1)
    return by_policy


def main(smoke=False, offset=70000):
    check()
    for n,k in CUTS[:2]:
        seed, size = (470999,1024) if smoke else (base(n,k)+offset,TEST)
        c = quartets(n,k,size,seed)
        cal = quartets(n,k,size if smoke else CAL,470999 if smoke else base(n,k))
        print(f"Exploratory n={n} k={k} seed={seed} N={size} original calibration")
        out = []
        for label,m in models(n):
            data = evaluate(m,c,Eval(m,cal))
            out.append(data)
            print(label, "pure/clamp J loss", " ".join(f"{key}={vector(mean(v[:,:2],c.w))}"
                                                       for key,v in data.items()))
        print("J pure, clamp, paired vs pairProd pure, clamp, equal pure advantage, predicted edited winner",
              "vs original forecast vs task, predicted J change vs zero, conditional I residual")
        for key in out[0]:
            x = np.mean([o[key] for o in out],0)
            diff = x[:,:2]-np.mean([o["pairProd"][:,:2] for o in out],0)
            print(key, *[ci(v,c.w) for v in (*x[:,:2].T,*diff.T,x[:,2])],
                  vector(mean(x[:,3:8],c.w)), ci(x[:,8],c.w))
        cost("forecast")


if __name__ == "__main__":
    main("--smoke" in sys.argv)
    if "--smoke" not in sys.argv:
        main(offset=80000)
