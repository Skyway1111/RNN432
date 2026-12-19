"""Blind mean forecast, then conditional derivatives along the ordinary suffix alone."""
from functools import lru_cache
import sys

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from az import response
from base import AGE, D, END, R
from base import panel, read, seed, write
from flow import ETA, Point, inputs, inv, matrices, project, step, tangent
from lesson import triple

STOPS = (4,16,64,128)
NAMES = ("blind","first","smooth","scalar","prob","jump","H","initial","project")
GROUPS = ("A","R","O","F","H9")


@lru_cache(6)
def design(s,k):
    return ndtri(qmc.Sobol(10,scramble=True,seed=s).random_base2(k))


@lru_cache(4)
def force_data(s,k):
    x = design(s,k)
    return x,triple(x)


def mean_force(w,i,early=False):
    x,T = force_data(panel(i,4 if early else 1),14 if early else 16)
    f = np.zeros((6,D))
    for k in range(0,len(x),2048):
        p = Point(w,x[k:k+2048])
        t = T[k:k+2048]
        u,r = p.force(t,"I",split=True)
        f[0] += u
        f[1,R] += r
        f[2] += p.force(t,"V")
        f[3] += p.force(t,"B")
        lin,direct = p.linear_mean(t)
        f[4] += lin
        f[5,R] += direct
    return f*(2048/len(x))


def prior(i):
    state = read("start",i)["state"]
    w,m,v = state
    p = inv(v,0)
    H,K = response.curvature(matrices(w),design(panel(i,2),12))
    root = np.sqrt(np.outer(p,p))
    eig,vectors = np.linalg.eigh(H*root)
    stability = eig[-1]*max(ETA[:END])
    if stability>36:
        H = (vectors*np.minimum(eig,36/max(ETA[:END])))@vectors.T/root
    mean = mean_force(w,i)
    y = np.zeros(D)
    q = np.zeros(D)
    curves = []
    for t,eta in enumerate(ETA[:END]):
        q = .9*q+.1*(H@y-mean[0])
        y = (1-.001*eta)*y-eta*p*q/(1-.9**(AGE+t+1))
        if t+1 in STOPS:
            curves.append(y)
    write("prior",i,H=H,K=K,mean=mean,blind=np.array(curves),stability=stability)


def masks_jump(a,y,d):
    """Half difference of two backward gradients at thresholds shifted by the JVP."""
    da,dr,_ = matrices(d)
    dh = np.zeros_like(a.h[0])
    plus,minus = [],[]
    for j in range(10):
        s = a.h[j]@a.r.T + a.x[:,j:j+1]*a.a
        ds = dh@a.r.T + a.h[j]@dr.T + a.x[:,j:j+1]*da
        dh = ds*a.masks[j]
        plus.append(s+ds>0)
        minus.append(s-ds>0)
    return .5*(a.ce(y,plus)-a.ce(y,minus))


def matched(i,stream=2):
    state = read("start",i)["state"]
    p = inv(state[2],0)
    pre = read("prior",i)
    H,mean = pre["H"],pre["mean"][0]
    d = np.zeros((3,len(NAMES)+len(GROUPS),D))
    history,weights,forces,parts,gradients = [],[],[],[],[]
    for t,(x,y) in enumerate(inputs(i,stream,END)):
        a = Point(state[0],x)
        T = triple(x)
        g = a.ce(y)
        f,last = a.force(T,split=True)
        nxt = step(state,g,t)
        dw = d[0]
        dg = dw@H.T
        dg[2] = a.product(dw[2],y)
        dg[3] = a.product(dw[3],y)
        dg[4] = a.product(dw[4],y,smooth=False)
        dg[5] = a.product(dw[5],y)+masks_jump(a,y,dw[5])
        for j in (2,4,5,6):
            dg[j] -= f
        dg[3] -= project(f,g,p)
        dg[7] -= mean
        dg[8] -= project(f,mean,p)
        by = dg[len(NAMES):]
        by[0,:16] -= f[:16]
        by[1,R] -= f[R]
        by[2,272:] -= f[272:]
        by[3,R] -= last
        by[4,R] -= f[R]-last
        d = tangent(d,g,dg,nxt,t)
        forces.append(f)
        parts.append(last)
        gradients.append(g)
        state = nxt
        if t+1 in STOPS:
            out = d[0].copy()
            out[0] = pre["blind"][len(history)]
            out[1] = p*mean
            out[1] *= .001/np.linalg.norm(out[1])
            np.testing.assert_allclose(out[6],out[-5:-2].sum(0),atol=2e-10)
            np.testing.assert_allclose(out[-4],out[-2:].sum(0),atol=2e-10)
            history.append(out)
            weights.append(state.copy())
    write(f"matched{stream}_",i,w=np.stack(weights),d=np.stack(history),f=np.stack(forces),
          last=np.stack(parts),g=np.stack(gradients))


if __name__=="__main__":
    stage = sys.argv[1]
    for i in map(int,sys.argv[2:]):
        if stage=="prior":
            prior(i)
        else:
            matched(i,int(stage))
