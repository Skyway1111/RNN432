"""Independent randomized integration tables, or a full three-axis Gaussian quadrature."""
import sys
from time import process_time
import numpy as np

from model import CACHE, END, NAMES, STOPS, digest, knots, masses, orthogonal, sobol, substitutions, thin, weights
from products import product_logits


def path(n,name,t,b):
    return CACHE/f'grid{n}_{name}_{t}_{b}.npy'


def size(n,t):
    if n==3:
        return (129 if t==END else 65),0
    return (97,12) if t==END else (49,10)


def grid3(w,k):
    g = knots(k)
    m = masses(g)
    z = product_logits(w,np.tile(g,(1,3,1))).reshape(k,k,k,3)
    p = np.array([np.tensordot(z,m,axes=(j,0)) for j in (2,1,0)])
    u = np.stack([p[0].transpose(1,0,2),p[0],p[1]]) # integrate first axis of each
    u = np.einsum('i,jikd->jkd',m,u)
    c = m @ u[0]
    return np.concatenate([c[None],u.reshape(-1,3),p.reshape(-1,3)])


def build(n,name,t):
    k,bits = size(n,t)
    w = weights(name,t,n)
    h = digest(np.concatenate([a.ravel() for a in w]))
    for panel in range(2):
        start = process_time()
        if n==10:
            seed = 963000+100*NAMES.index(name)+2*STOPS.index(t)+panel
            z = substitutions(w,sobol(n,bits,seed),grid=knots(k))
            count = (1<<bits)*len(z)
        else:
            seed = '-'
            j = k if panel==0 else (k+1)//2
            z = grid3(w,j)
            count = j**3
        assert np.isfinite(z).all()
        np.save(path(n,name,t,panel),z)
        print(n,name,t,panel,seed,k,bits,count,h[:16],digest(z)[:16],
              f'{process_time()-start:.3f}',flush=True)


def tables(n,name,t,audits=False):
    k,_ = size(n,t)
    x,y = [np.load(path(n,name,t,p)) for p in range(2)]
    full = (x+y)/2 if n==10 else x
    out = {'G':orthogonal(full,n,k)}
    if audits:
        out['halfgrid'] = orthogonal(thin(full,n,k),n,(k+1)//2)
        if n==10:
            out['scr0'] = orthogonal(x,n,k)
            out['scr1'] = orthogonal(y,n,k)
        else:
            out['coarse'] = orthogonal(y,n,(k+1)//2)
    return out


if __name__=='__main__':
    print('grid n name step panel SobolSeed primaryK anchorBits forwards weightSHA16 rawSHA16 CPU')
    for name in sys.argv[1:]:
        for n in ((10,) if name=='example' else (10,3)):
            for t in ((END,) if name=='example' else STOPS):
                build(n,name,t)

