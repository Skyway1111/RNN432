"""Does the absolute recurrent drive teach a triple containing the last input?"""
import sys

import numpy as np
from scipy.special import ndtr, softmax
import torch

from az import zoo
from az.field import pack, unpack
from base import DEN, ROOT, center, digest, dot, read, seed, write
from lesson import triple
from score import Target, comparison

torch.set_num_threads(1)
KEYS = ("V","B","W")
SIZES = ((4,3),(16,10))
FILE = ROOT/"terminal.npz"


def small_seed(i,k):
    return 2116000+k*100+i if i>=0 else 2119000+k*100-1-i


def signal(x):
    if x.shape[1]==10:
        swap = [0,1,2,3,4,5,6,7,9,8]
        return triple(x[:,swap])[:,swap]
    u = ndtr(x)
    a = 2*u*(1-u)
    b = (1-a)/2
    y = np.eye(3)[x.argsort(1,kind="stable")[:,1]]
    out = y-1/3+b.sum(1,keepdims=True)+a-b
    for i,j,k in ((0,1,2),(0,2,1),(1,2,0)):
        top = u[:,i]>u[:,j]
        out[:,i] -= np.where(top,1-u[:,i],u[:,i])
        out[:,j] -= np.where(top,u[:,j],1-u[:,j])
        out[:,k] -= abs(u[:,i]-u[:,j])
    return out


def gradient(w,x,y,T,d,arm,dose):
    """Combined derivative, including the inactive branch of the absolute drive."""
    n = x.shape[1]
    a,r,o = unpack(w,d,n)
    h = [np.zeros((len(x),d))]
    for t in x.T:
        b = h[-1]@r.T
        s = b+t[:,None]*a
        h.append(np.maximum(s,0.))
    p = softmax(h[-1]@o.T,axis=1)-y
    v = .5*dose*(arm!="B")
    u = .5*dose*((arm=="B")-(arm=="W"))
    go = p.T@h[-1]-T.T@(v*abs(s)+u*abs(b))
    c = T@o
    adj = (p@o)*(s>0)-v*c*np.sign(s)
    ga = x[:,-1]@adj
    adj -= u*c*np.sign(b)
    gr = adj.T@h[-2]
    for j in range(n-2,-1,-1):
        adj = (adj@r)*(h[j+1]>0)
        ga += x[:,j]@adj
        gr += adj.T@h[j]
    return pack((ga,gr,go))/len(x)


def validate(x,T,g,w,y,d,arm,dose):
    a,r,o = [torch.tensor(v,requires_grad=True) for v in unpack(w,d,x.shape[1])]
    X = torch.tensor(x)
    h = torch.zeros(len(X),d,dtype=torch.double)
    for token in X.T:
        b = h@r.T
        s = b+token[:,None]*a
        h = s.relu()
    v = {"V":s.abs(),"B":b.abs(),"W":s.abs()-b.abs()}[arm]/2
    loss = torch.nn.functional.cross_entropy(h@o.T,torch.tensor(y))-dose*((v@o.T)*torch.tensor(T)).sum()/len(x)
    independent = pack([z.numpy() for z in torch.autograd.grad(loss,(a,r,o))])
    np.testing.assert_allclose(g,independent,atol=1e-11)
    print("terminal gradient",d,arm,dose,np.max(abs(g-independent)))


def start(i):
    state = zoo.training(zoo.initialize(small_seed(i,1),(4,3)))
    rng = torch.Generator().manual_seed(small_seed(i,3))
    for _ in range(1024):
        x = torch.randn((1024,3),generator=rng)
        zoo.update(state,x,x.sort(dim=1,stable=True).indices[:,1])
    return zoo.snapshot(state)


def learn(i,d,n):
    age = 1024 if n==3 else 4096
    initial = start(i) if n==3 else read("start",i)["state"]
    variants = np.tile(initial,(3,2,1,1))
    rng = torch.Generator().manual_seed(small_seed(i,5) if n==3 else seed(i,2))
    for t in range(age,age+128):
        x = torch.randn((1024,n),generator=rng).double().numpy()
        T = signal(x)
        y = np.eye(n)[x.argsort(1,kind="stable")[:,-2]]
        lr = .04/np.sqrt(d)*min(1.,t/16384)*max(.01,.01**(2*t/2**20))
        for j,arm in enumerate(KEYS):
            for k,dose in enumerate((1,-1)):
                w,m,v = variants[j,k]
                g = gradient(w,x,y,T,d,arm,dose)
                if t==age and (i<0 or i==0):
                    validate(x,T,g,w,y,d,arm,dose)
                m *= .9
                m += .1*g
                v *= .999
                v += .001*g*g
                w *= 1-.001*lr
                w -= lr*m/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
    return initial,variants


def measure(x,w,T,d,y):
    n = x.shape[1]
    a,r,o = unpack(w,d,n)
    h = np.zeros((len(x),d))
    for token in x[:,:-1].T:
        h = np.maximum(h@r.T+token[:,None]*a,0)
    b = h@r.T
    z = np.maximum(b+x[:,-1:]*a,0)@o.T
    c = center(z)
    den = 4/15 if n==3 else DEN
    pos = z.argmax(1)
    return z,np.array([dot(T,z-np.maximum(b,0)@o.T).mean()/den/np.sqrt(dot(c,c).mean()),
                       np.mean(pos==y),T[np.arange(len(x)),pos].mean()/den])


def compute(i):
    stats = {}
    for d,n in SIZES:
        s = str(n)+"/"
        init,arms = learn(i,d,n)
        x = np.random.default_rng(small_seed(i,7) if n==3 else seed(i,5)).standard_normal((16384,n))
        y = x.argsort(1,kind="stable")[:,-2]
        T = signal(x)
        if n==3:
            u = ndtr(x)
            check = np.empty_like(x)
            for j in range(3):
                a,b,c = np.roll(u,-j,axis=1).T
                check[:,j] = -2*((a-(b<=a))*(a-(c<=a))-1/3-(b*b+c*c)/2+np.maximum(b,c))
            np.testing.assert_allclose(check,T,atol=5e-14)
        stats[s+"power"] = dot(T,T).mean()
        stats[s+"state"] = init
        stats[s+"end"] = arms
        stats[s+"start"] = measure(x,init[0],T,d,y)[1]
        for k,key in enumerate(KEYS):
            (zp,p),(zm,m) = [measure(x,v[0],T,d,y) for v in arms[k]]
            z = np.stack((zp,zm))
            if k==0:
                ref = Target(z,y)
            stats[s+key+"/D"] = (p-m)/2
            comparison(stats,s+key,ref,z)
            if i<0:
                print("dev end",n,key,(p-m)/2,stats[s+key+"/count"][4])
    write("terminal",i,**stats)


def report(a):
    from report import CI
    c = CI(48)
    L,M,U = c.line,c.avg,c.ratio
    with np.load(ROOT/"evidence.npz") as f:
        L("same first 48 B9/V9",U(f["128/B/D/Z"][:48],f["128/V/D/Z"][:48]))
    for n in (3,10):
        s = str(n)+"/"
        v = a[s+"V/D"][:,0]
        L(s+"T energy",M(a[s+"power"]))
        L(s+"D Z V",M(v),0.)
        L(s+"abs B / V",abs(M(a[s+"B/D"][:,0]))/M(v),.40,True)
        L(s+"W/V",U(a[s+"W/D"][:,0],v),.6)
        L(s+"B changes",M(a[s+"B/count"][:,4,0]),.002)
        for k in KEYS:
            u = a[s+k+"/count"]
            for j,metric in enumerate(("Z","acc","choice")):
                L(s+k+" D "+metric,M(a[s+k+"/D"][:,j]))
            for j,k2 in enumerate(("all","wrong")):
                L(s+k+" change "+k2,M(u[:,4,j]))
                L(s+k+" F1 "+k2,U(u[:,0,j],u[:,1,j]))
    print("terminal bounds",c.bounds)


if __name__=="__main__":
    if sys.argv[1] in ("collect","audit","recount"):
        rows = [read("terminal",i) for i in range(1 if sys.argv[1]=="audit" else 48)]
        values = {k:np.array([v[k] for v in rows]) for k in rows[0]}
        print("terminal",len(rows),digest(values))
        if sys.argv[1]=="collect" and not FILE.exists():
            np.savez_compressed(FILE,**values)
        with np.load(FILE) as f:
            for k,v in values.items():
                np.testing.assert_array_equal(f[k][:len(v)],v)
        if len(rows)>1:
            report(values)
    else:
        for i in map(int,sys.argv[1:]):
            compute(i)
