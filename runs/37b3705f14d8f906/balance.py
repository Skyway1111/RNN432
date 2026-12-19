"""Crossed signs with the same additional squared length in gradients and steps."""
import sys

import numpy as np

from base import AGE, D, END, R, answer, dot, normal, read, seed, write
from flow import ETA, Point, inputs, inv, step
from lesson import triple
from score import Target, comparison, plusminus, scores

LABELS = ("sum","opp")


def projection(state,t,g,p,f,last,coeff):
    w,m,_ = state
    a = p[R]
    root = np.sqrt(a)
    c = .9*m[R]+.1*g[R]+(1-.9**(AGE+t+1))*.001*w[R]/a
    basis = np.linalg.qr(np.stack([g[R],c],1)*root[:,None])[0]
    q = root*(last+coeff*(f[R]-last))
    v = q-basis@(basis.T@q)
    return v/root,q@q,v@v


def scale(edits):
    f,raw,rem = map(np.array,zip(*edits))
    size = rem.min()
    out = np.zeros((len(f),D))
    out[:,R] = f*np.sqrt(np.divide(size,rem,out=np.zeros_like(rem),where=rem>0))[:,None]
    return out,size,np.stack((raw,rem),1)


def forecast(i):
    state = read("start",i)["state"]
    pred = read("matched2_",i)
    H = read("prior",i)["H"]
    d,m = np.zeros((2,D)),np.zeros((2,D))
    norms = []
    for t in range(END):
        g = pred["g"][t]
        nxt = step(state,g,t)
        p = inv(nxt[2],t+1)
        f = pred["f"][t]
        last = pred["last"][t]
        edits = [projection(state,t,g,p,f,last,k) for k in (1,-1)]
        u,size,_ = scale(edits)
        norms.append(size)
        m = .9*m+.1*(d@H-u)
        d = d*(1-.001*ETA[t])-ETA[t]*p*m/(1-.9**(AGE+t+1))
        state = nxt
    np.testing.assert_array_equal(state,pred["w"][-1])
    write("matchnorm",i,d=d,norms=norms)


def balanced(i):
    start = read("start",i)["state"]
    root = np.sqrt(inv(start[2],0))
    state = start
    live = np.stack([start]*4)
    pred = read("matched2_",i)
    length,checks = [],[]
    for t,(x,y) in enumerate(inputs(i,2,END)):
        T = triple(x)
        state = step(state,pred["g"][t],t)
        p = inv(state[2],t+1)
        edits,gs = [],[]
        for k,s in enumerate(live):
            point = Point(s[0],x)
            g = point.ce(y)
            f,last = point.force(T,split=True)
            edits.append(projection(s,t,g,p,f,last,1 if k<2 else -1))
            gs.append(g)
        u,size,norms = scale(edits)
        u[1::2] *= -1
        w,m,_ = live.transpose(1,0,2)
        g = np.array(gs)
        h = g-u
        b = 1-.9**(AGE+t+1)
        vel = .9*m+.1*g+.001*b*w/p
        vel_after = .9*m+.1*h+.001*b*w/p
        def energy(z):
            return dot(z*p,z)
        gain_g = energy(h)-energy(g)
        gain_step = (energy(vel_after)-energy(vel))/.01
        err = np.stack([energy(u)-size,gain_g-size,gain_step-size])
        checks.append(np.max(abs(err),axis=1)/max(size,1.e-15))
        length.append(np.r_[size,norms.ravel(),energy(g),energy(vel)])
        live = np.stack((w-ETA[t]/b*p*vel_after,.9*m+.1*h,np.broadcast_to(state[2],w.shape)),axis=1)
    np.testing.assert_array_equal(state,pred["w"][-1])
    if np.max(checks)>1.e-7:
        raise ArithmeticError(("relative intervention energy error",np.max(checks)))
    x = normal(seed(i,11),8192)
    y = answer(x)
    forecasts = read("matchnorm",i)["d"]
    out = {}
    for j,name in enumerate(LABELS):
        pair = live[2*j:2*j+2,0]
        d = (pair[0]-pair[1])*.5/root
        true = Target(scores(pair,x),y)
        out[name+"/length"] = d@d
        out[name+"/rate"] = true.mass
        for a,delta in (("same",forecasts[j]),("swap",forecasts[1-j])):
            comparison(out,name+"/"+a,true,scores(plusminus(state[0],delta),x))
    out["energy"] = np.mean(length,axis=0)
    out["check"] = np.max(checks,axis=0)
    out["end"] = live[:,0]
    write("balanced",i,**out)
    if i<0:
        print(i,"error",out["check"],"gain",out["opp/length"]/out["sum/length"],
              "incidence",out["opp/rate"]-out["sum/rate"])


if __name__=="__main__":
    for i in map(int,sys.argv[2:]):
        if sys.argv[1]=="forecast":
            forecast(i)
        else:
            balanced(i)
