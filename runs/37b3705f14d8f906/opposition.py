"""Explore whether the final recurrent use opposes earlier uses in the output metric."""
import numpy as np
from base import read, R, normal,seed,center
from flow import inv
from score import scores,split,plusminus
from predict import GROUPS,NAMES
from trial import ARMS


def gram(x,y,p=1.):
    a = np.sum(x*p*x)
    b = np.sum(y*p*y)
    c = np.sum(y*p*x)
    return np.array([a,b,c,a+b+2*c,a+b-2*c])


def explore(i):
    s = read("start",i)["state"]
    P = inv(s[2],0)
    p = read("matched2_",i)
    f = read("prior",i)["mean"]
    kernels = [gram(f[1],np.r_[np.zeros(16),f[0,R],np.zeros(160)]-f[1],P)]
    z = read("trial2_",i)
    for j,t in enumerate((4,16,64,128)):
        w = p["w"][j,0]
        x = normal(seed(i,5),2048)
        def D(a):
            return center(split(scores(a,x))[1])
        da,db = p["d"][j,-2:]
        u,v = D(plusminus(w,da)),D(plusminus(w,db))
        kernels.append(gram(da,db,1/P))
        kernels.append(gram(u,v))
        a,b,r = [D(z["states"][j,ARMS.index(k),:,0]) for k in ("F","H9","R")]
        h = gram(a,b)
        h[-1] = np.sum(r*r)
        kernels.append(h)
    return kernels


if __name__=="__main__":
    z = np.array([explore(i) for i in range(-1,-9,-1)])
    print("gram rows initial P, then d/P, output Hforecast, actual F H9 R in steps 4,16,64,128")
    print(z.mean(0))
    def cos(v): return v[...,2]/np.sqrt(v[...,0]*v[...,1])
    print("cosine",np.round(cos(z.mean(0)),3))
    print("per start\n",np.round(cos(z),3))
