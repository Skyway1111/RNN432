"""Hard-answer transfer with a locked global pair score and disjoint refinements."""
from functools import cache
from itertools import combinations
from pathlib import Path
import subprocess
import sys
from time import process_time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import fmin_l_bfgs_b
from scipy.special import ndtr

from triples import SAVE, TARGET, answer, digest, normal
from az.field import unpack

BASE = 'da647576ef78d351aca2fef97c833783fdfcd47a'
FOLDER = 'runs/f3d07790fbea32db/'
PARENT = SAVE/'pair'


def load_base():
    PARENT.mkdir(exist_ok=True)
    for name in ['data.py','learn.py','student.py','edge.cpp']:
        p = PARENT/name
        data = subprocess.check_output(['git','show',BASE+':'+FOLDER+name])
        if not p.exists() or p.read_bytes()!=data:
            p.write_bytes(data)
    sys.path.insert(0,str(PARENT))


load_base()
from data import choices
from learn import scores, pin
from student import Design

I,J,K = np.array(list(combinations(range(10),3))).T
R,S = np.array(list(combinations(range(10),2))).T
L,M = np.where(~np.eye(10,dtype=bool))
PHI = 1/np.sqrt(2*np.pi)


def q1(u):
    return PHI*(1-np.exp(-u*u/2))+u*ndtr(-u)


def q2(u):
    from scipy.special import erf
    q = ndtr(-u)
    return u*q*q + PHI*(1-2*q*np.exp(-u*u/2)) - erf(u)/(2*np.sqrt(np.pi))


D = quad(lambda t:ndtr(-t)**3,0,12,epsabs=1e-14)[0]


def features(x,key):
    u = np.maximum(x,0)
    v = u-PHI
    if key=='cap':
        s = u[:,:,None]
        q = np.clip(5*(u[:,None,:]/np.where(s>0,s,1)-.9),0,1)*(s>0)
        q[:,np.arange(10),np.arange(10)]=0
        return u[:,L]*q[:,L,M]*np.minimum((q.sum(2)[:,L]-q[:,L,M]),1)
    if key in ('sq','blur','expand','near','mid','div','angle','sup','sub'):
        import angular
        levels = dict(sq=[1.],blur=[.7,.9,1.1,1.3],expand=[.4,.65,1.,1.55,2.],
                      near=[.9,1.1],mid=[.5,1.,1.5],div=[.3,.6,.9],angle=[.25,.5,1.,2.,4.],
                      sup=[1.5],sub=[.5])[key]
        return angular.angular(x,levels)
    if key in ('lo','bell','imb','cool','tri','cubic'):
        a = np.minimum(u,.8)-q1(.8)
        b = v
        if key=='bell':
            a = 2*a-v
        if key=='imb':
            b = a
            a = v
        if key=='cool':
            b = (u>1)-ndtr(-1.)
        if key=='tri':
            b = a
        if key=='cubic':
            a = np.minimum(u,1.5)-q1(1.5)
            b = v-a
        return a[:,L]*b[:,M]*(b.sum(1,keepdims=True)-b[:,L]-b[:,M])
    if key=='min3':
        w = q1(u)
        c = q2(u)
        f = np.minimum(np.minimum(u[:,I],u[:,J]),u[:,K])
        f += c[:,I]+c[:,J]+c[:,K]-D
        for i,j in ((I,J),(I,K),(J,K)):
            f -= np.minimum(w[:,i],w[:,j])
        return f
    if key=='prod':
        return v[:,I]*v[:,J]*v[:,K]
    if key in ('gate','pair','soft','raw'):
        if key=='soft':
            v = np.minimum(u,1.5)-q1(1.5)
        if key=='raw':
            v = x
        w = q1(u)
        m = np.minimum(u[:,R],u[:,S])-w[:,R]-w[:,S]+PHI-1/(2*np.sqrt(np.pi))
        if key=='pair':
            return m
        return m*(v.sum(1,keepdims=True)-v[:,R]-v[:,S])
    if key in ('aggregate','lin','bs'):
        if key=='lin':
            v = x
        a = v[:,L]
        b = v[:,M]
        if key=='bs':
            a = (np.minimum(u,.8)-q1(.8))[:,L]
        return a*b*(v.sum(1,keepdims=True)-v[:,L]-v[:,M])
    if key in ('wide','tail'):
        if key=='wide':
            return np.minimum(u[:,L],.5*u[:,M])
        return np.maximum(u[:,L]-u[:,M]-.5,0)
    raise KeyError(key)


def design(x, keys):
    v = np.hstack([features(x,k) for k in keys.split('+')])
    return v


def fit(z, f, y, steps=30, ridge=.00025):
    n,d = f.shape
    sd = np.maximum(.0001,np.sqrt(np.mean(f*f,0)))
    f = f/sd
    z = z.astype(np.float64)
    rows = np.arange(n)

    def fg(v):
        a = v.reshape(d,10)
        h = z+f@a
        h -= h.max(1,keepdims=True)
        l = -h[rows,y].sum(dtype=np.float64)
        np.exp(h,out=h)
        p = h.sum(1,keepdims=True)
        l += np.log(p).sum(dtype=np.float64)
        h /= p
        h[rows,y]-=1
        return l/n+.5*ridge*(v@v), ((f.T@h).ravel()/n).astype(float)+ridge*v
    v,l,log = fmin_l_bfgs_b(fg,np.zeros(10*d),maxiter=steps,factr=1e5,pgtol=1e-6)
    if log['warnflag']==2:
        print('correction linesearch',log['task'],log['nit'],np.max(abs(log['grad'])))
    assert np.isfinite(v).all()
    return v.reshape(d,10)/sd[:,None],(log['nit'],l,np.max(abs(log['grad'])))


def rates(q,y,a):
    hit = q==y
    good = hit & (y!=a)
    return np.array([hit.mean(), good.sum()/(y!=a).sum(), good.sum()/(q!=a).sum(),
                     (q!=a).mean(), ((q!=a)&(y==a)).mean()])


def models(i):
    from az.zoo import checkpoint
    if i<0:
        for age in (1024,4096,8192,16384):
            yield age,checkpoint(-i-1,age*1024)
    else:
        with np.load(SAVE/f'd{i}.npz') as data:
            for age in (1024,4096):
                yield age,unpack(data[f'N{age}'][0],16,10)


def pilot(i, keys, n):
    x,b,t = (normal(s,n) for s in (1937400,1937401,1937402))
    a = answer(t)
    pl = Design(x,'P',0)
    for age,w in models(i):
        start = process_time()
        ys = choices(w,x)
        c,log = pl.fit(ys,46,2e-6,0)
        z,z2 = (scores(v,'P',0,c) for v in (b,t))
        y,y2 = (choices(w,v) for v in (b,t))
        base = rates(z2.argmax(1),y2,a)
        print('P', i,age,n,digest(*w),log, np.round(base,6),round(process_time()-start,3))
        for key in keys:
            start = process_time()
            f,g = (design(v,key) for v in (b,t))
            c,log = fit(z,f,y)
            r = rates((z2+g@c).argmax(1),y2,a)
            print('correction',i,age,key,len(c),np.round(log,6),np.round(r-base,6),
                  round(process_time()-start,3))


if __name__=='__main__':
    pilot(int(sys.argv[1]),sys.argv[3:],int(sys.argv[2]))
