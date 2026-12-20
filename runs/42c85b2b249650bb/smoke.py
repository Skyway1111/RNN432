"""Tiny fresh-stream checks against autograd and explicit moment calculations."""
import numpy as np
import torch
from az import learner, zoo
from paths import BASE, grids, variant, ordinary, virtual, stats, sha

seed = BASE+7000
rng = np.random.default_rng(seed+1)
torch.set_num_threads(2)
x = rng.standard_normal((8,10,1024),dtype=np.float32)
s = learner.initial(seed)
ref = zoo.training(zoo.initialize(seed))
learner.advance(s,0,x)
for row in x:
    t = torch.from_numpy(row.T.copy())
    zoo.update(ref,t,t.sort(dim=1,stable=True).indices[:,-2])
err = np.max(abs(s-zoo.snapshot(ref)),axis=1)
print("8 native steps vs torch max abs W,m,v",err)
assert (err < [1e-6,5e-7,5e-8]).all()
g = grids(1024)
for key in "AB":
    y = g[key].transpose(0,2,1).reshape(-1,10)
    p = y[:900].argsort(axis=1)[:,-2:].reshape(10,90,2)
    assert np.isfinite(y).all() and len(np.unique(p[0],axis=0)) == 90
    assert np.all(p==p[0])
assert np.array_equal(g["U"],np.concatenate([g["A"],g["B"]],2))
assert np.array_equal(g["C"],np.concatenate([g["U"][::2],g["U"][1::2]],2))
for key in "AU":
    z = g[key]
    s = learner.initial(seed)
    ref = s.copy()
    variant(s,0,z,0)
    learner.advance(ref,0,z)
    print(key,"control", np.max(abs(s-ref),axis=1))
    assert np.array_equal(s,ref)
    s = learner.initial(seed)
    largest = np.zeros(3)
    for t in range(16):
        b = z[t:t+1]
        grad = np.zeros_like(s)
        grad[0] = s[0]
        learner.advance(grad,t,b)
        d = grad[1].astype(float)/.1
        w,m,v = s.astype(float)
        m = .9*m+.1*d
        c = ((.1*.9**np.arange(t+1)/(1-.9**(t+1)))**2).sum()
        q = max(0.,(b.shape[2]/1024-c)/max(1e-12,1-c))
        v = .999*v+.001*(q*d*d+(1-q)*(m/(1-.9**(t+1)))**2)
        lr = .01*t/16384*.01**(2*t/1048576)
        w = (1-.001*lr)*w-lr*m/(1-.9**(t+1))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        variant(s,t,b,1)
        largest = np.maximum(largest,np.max(abs(s-np.stack([w,m,v])),axis=1))
    print(key,"16 adjusted one-step max abs W,m,v",largest)
    assert (largest < [1e-7,1e-8,1e-10]).all()
s = learner.initial(seed)
ref = s.copy()
variant(s,0,g["C"][:1],2)
learner.advance(ref,0,np.repeat(g["C"][:1],2,0))
assert np.array_equal(s,ref)
for key in "ABUC":
    a = virtual(s[0],g[key])
    assert np.array_equal(a,virtual(s[0],g[key]))
    print("1024 virtual repeat",key,sha(a))
a = ordinary(7010,1,1024)
assert np.array_equal(a,ordinary(7010,1,1024))
print("1024 ordinary repeat",sha(a),stats())
