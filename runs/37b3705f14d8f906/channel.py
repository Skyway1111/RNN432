"""Mixed supervision projected onto the final transfer and the earlier prefix."""
import sys
import numpy as np
from scipy.special import ndtr

from base import A, R, O, DEN, D, dot, panel, read, seed, write
from flow import Point, integrate, inv
from order import CHI, IJ, SIGNS, mixed


def draw(s,n):
    rng = np.random.default_rng(s)
    x = rng.standard_normal((n,10))
    ij = IJ[rng.integers(len(IJ),size=n)]
    index = np.column_stack([ij,np.full(n,8)])
    old = rng.standard_normal((n,3))
    out = np.repeat(x[:,None],8,axis=1)
    for k in range(8):
        r = np.arange(n)[:,None]
        out[r,k,index] = np.where(SIGNS[k]>0,x[r,index],old)
    return out.reshape(-1,10),np.repeat(index,8,axis=0)


def target(x,index):
    u = ndtr(np.take_along_axis(x,index,axis=1))
    rank = u.argsort(1)
    positions = np.take_along_axis(index,rank,axis=1)
    _,v,w = np.take_along_axis(u,rank,axis=1).T
    a,b = 7*(1-w)*w**6,v**7
    Y = np.repeat(((1-a-b)/7)[:,None],10,axis=1)
    j = np.arange(len(x))
    Y[j,positions[:,0]] = 0.
    Y[j,positions[:,1]] = b
    Y[j,positions[:,2]] = a
    return 224*mixed(Y)


def direction(p,T,remove):
    h = p.h[9]
    b = h@p.r.T
    if remove:
        b -= mixed(b)
    v,k,l = integrate(p.a,b)
    a = T@p.o
    db = a*k
    if remove:
        db -= mixed(db)
    g = p.back(db,T.T@v,p.masks,(a*l).sum(0))
    return g,np.mean(dot(T,v@p.o.T))/DEN


def field(i,n=8192,stream=10):
    w = read("start",i)["state"][0]
    x,index = draw(seed(i,stream),n)
    t = target(x,index)
    out = np.zeros((2,D))
    val = np.zeros(2)
    for j in range(0,len(x),2048):
        p = Point(w,x[j:j+2048])
        for k in (0,1):
            g,v = direction(p,t[j:j+2048],k)
            out[k] += g
            val[k] += v
    return out*(2048/len(x)),val*(2048/len(x))


def pilot(i,n):
    v = read("start",i)["state"][2]
    g = read("prior",i)["mean"][0]
    (a,x),(b,y) = [field(i,n,k) for k in (10,11)]
    f = np.stack([g,a[0],b[0],a[1],b[1],a[0]-a[1],b[0]-b[1]])
    A = f*np.sqrt(inv(v,0))
    m = A@A.T
    print(i,n,"I",x,y)
    print("P Gram/mean",np.round(m/m[0,0],3))


if __name__=="__main__":
    for i in map(int,sys.argv[2:]):
        pilot(i,int(sys.argv[1]))
