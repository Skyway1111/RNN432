"""Independent interpolation, recurrence and scoring checks. Repeat primary edits on new inputs."""
from itertools import combinations
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import ndtr,ndtri

from grids import path
from model import END,weights,lookup,orthogonal,forward
from products import fmt


def alternative(raw,x):
    k = 97
    grid = np.linspace(-4.5,4.5,k)
    # Integrate each hat independently. Unlike the analytic weights used in the study.
    z,a = np.polynomial.legendre.leggauss(24)
    z = (grid[1:,None]+grid[:-1,None]+np.diff(grid)[:,None]*z).ravel()/2
    prob = np.tile(a,k-1)*np.exp(-z*z/2)*(grid[1]-grid[0])/np.sqrt(8*np.pi)
    m = np.array([prob@np.interp(z,grid,row) for row in np.eye(k)])
    m[[0,-1]] += ndtr(-4.5)
    assert abs(m.sum()-1)<1e-12
    c = np.eye(k)-m[None]
    pts = np.clip(x,-4.5,4.5)
    g = np.broadcast_to(raw[0],x.shape).copy()
    for i,table in enumerate(raw[1:1+10*k].reshape(10,k,10)):
        g += RegularGridInterpolator((grid,),c@table)(pts[:,i:i+1])
    for s,table in zip(combinations(range(10),2),raw[1+10*k:].reshape(45,k,k,10)):
        p = c @ table.transpose(2,0,1) @ c.T
        g += RegularGridInterpolator((grid,grid),p.transpose(1,2,0))(pts[:,s])
    return g


def inputs(seed,n):
    gen = np.random.default_rng(seed)
    p = gen.normal(size=(n,7))
    u = np.sort(p,axis=1)
    m,s = ndtr(u[:,-1]),ndtr(u[:,-2])
    low = gen.random((n,3))*s[:,None]
    high = gen.random((n,3))*m[:,None]
    high[np.arange(n),gen.integers(0,3,n)] = gen.uniform(m,1)
    alt = np.where(p==u[:,-1:],u[:,-2:-1],np.where(p==u[:,-2:-1],u[:,-1:],p))
    return np.stack([np.c_[v,ndtri(b)] for v in (p,alt) for b in (high,low)]),np.minimum(s**3,3*(1-m)*m*m)


def replay(name):
    iid = np.concatenate([np.random.default_rng(s).normal(size=(32768,10)) for s in (966210,966310,967220)])
    Q,w = zip(*(inputs(s,8192) for s in (966407,966507,967221)))
    x = np.vstack([iid,np.concatenate(Q,axis=1).reshape(-1,10)])
    weightsq = np.concatenate(w)
    wi,wh,wo = weights(name)
    h = np.zeros((16,len(x)))
    for col in x.T:
        h = (wh@h+wi[:,None]*col).clip(min=0)
    f = (wo@h).T
    f -= f.mean(1,keepdims=True)
    raw = np.mean([np.load(path(10,name,END,j)) for j in (0,1)],axis=0)
    g = alternative(raw,x)
    rows = np.arange(0,len(x),7)
    old = lookup(orthogonal(raw,10,97),x[rows])[1]
    original = forward(weights(name),x[rows])
    print('replay_maxdiff',name,'forward',abs(original-f[rows]).max(),'projection',abs(old-g[rows]).max())
    np.testing.assert_allclose(g[rows],old,rtol=1e-11,atol=5e-10)
    np.testing.assert_allclose(f[rows],original,rtol=1e-11,atol=5e-10)
    y = np.argpartition(x,-2,axis=1)[:,-2]
    def rates(a):
        choices = (a[:len(iid)].argmax(1)==y[:len(iid)])
        z = a[len(iid):].copy()
        idx = np.arange(len(z)),y[len(iid):]
        target = z[idx].copy()
        z[idx] = -np.inf
        r = (target>z.max(1)).reshape(4,-1).all(0)
        return choices,r
    base,pair = rates(f),rates(g)
    shams = [rates(f-(f-g)[:,(np.arange(10)+i)%10]) for i in range(10)]
    a,b = [np.array([base[j],pair[j],np.mean([v[j] for v in shams],axis=0)]) for j in (0,1)]
    return [a[:,:65536],a[:,65536:],b[:,:16384],b[:,16384:]],weightsq


if __name__=='__main__':
    all_rows = []
    for name in sys.argv[1:]:
        z,weightsq = replay(name)
        all_rows.append(z)
    for j,(tag,mass) in enumerate(zip(('iid replay','iid new','R7 replay','R7 new'),
                                     (1,1,weightsq[:16384],weightsq[16384:]))):
        f,g,a = np.mean([z[j] for z in all_rows],axis=0)
        print(tag,'F G rot F-G rot-G',*(fmt(v*mass,mass) for v in (f,g,a,f-g,a-g)))
