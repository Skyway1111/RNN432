"""Small deterministic checks plus the existing strict parity certificates."""
from ast import parse,literal_eval,Assign
from itertools import product
from math import comb
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from forecast import demotion_edit,designs
from grids import grid3
from model import NAMES,anchors,center,forward,knots,lookup,masses,orthogonal,pairs,sobol,substitutions,weights
from products import decompose,inversion,product_inputs,product_logits,project,tail,transform


def close(a,b,atol=1e-10):
    np.testing.assert_allclose(a,b,rtol=2e-12,atol=atol)


def certificates():
    tree = parse(Path('experiments/choice_order.py').read_text())
    boxes = next(literal_eval(s.value) for s in tree.body if isinstance(s,Assign) and s.targets[0].id=='BOXES')
    for name,spec in boxes.items():
        w = weights('s1',n=3) if name=='small1' else weights(name)
        x = np.array(list(product(*[s if isinstance(s,tuple) else (s,) for s in spec])))
        base = max(float(v).as_integer_ratio()[1] for a in w for v in a.flat)
        wi,wh,wo = [np.rint(a*base).astype(np.int64).astype(object) for a in w]
        h = np.zeros((8,len(wi)),object)
        for t,v in enumerate(x.T):
            h = np.maximum(h@wh.T+v[:,None].astype(object)*wi*base**t,0)
        z = h@wo.T
        gap = min(np.sort(z,axis=1)[:,-1]-np.sort(z,axis=1)[:,-2])
        p = np.array([(-1)**i.bit_count() for i in range(8)])
        y = z.argmax(1)
        assert gap>0 and y[0]!=y[1] and (np.where(p>0,y[0],y[1])==y).all()
        f = forward(w,x)
        assert np.array_equal(y,f.argmax(1))
        g = f-p[:,None]*(p@f)/8
        miss = np.sum(g.argmax(1)!=y)
        assert miss>0
        print('certificate',name,'even/odd',y[0],y[1],'gap',gap/base**(x.shape[1]+1),
              'local pair disagreements',miss)


def conditional_D(x):
    """Check adjacent formula against conditional expectations summed over every subset."""
    n = len(x)
    z,w = np.polynomial.legendre.leggauss(32)
    e = np.r_[-12.,np.sort(x),12.]
    t = ((e[1:,None]+e[:-1,None]+np.diff(e)[:,None]*z)/2).ravel()
    w = (np.diff(e)[:,None]*w/2).ravel()
    p = ndtr(t)[:,None]
    out = np.zeros(n)
    for s in [()]+[(i,) for i in range(n)]+pairs(n):
        m = np.isin(np.arange(n),s)
        a = np.where(m, t[:,None]>=x,p)
        b = np.array([np.delete(a,i,axis=1).prod(1) for i in range(n)]).T
        u = m*x-2*w@((1-a)*b)
        out += (-1)**len(s)*comb(n-1-len(s),2-len(s))*u
    return center(out-x+2*np.maximum(x-np.sort(x)[-2],0))


def checks():
    rng = np.random.default_rng(962040)
    # Check every entry of the compiled conditional kernels against independent recurrence.
    w = weights('s0')
    x,y = rng.normal(size=(2,16,10))
    z = substitutions(w,y,x)
    grid = knots(5)
    raw = substitutions(w,y,grid=grid)
    j = 0
    for i,s in enumerate([()]+[(a,) for a in range(10)]+pairs(10)):
        h = y.copy()
        h[:,s] = x[:,s]
        close(z[:,i],forward(w,h))
        for idx in np.ndindex((len(grid),)*len(s)):
            h[:,s] = grid[list(idx)]
            close(raw[j],forward(w,h).mean(0))
            j += 1
    assert j==len(raw)
    p = rng.permutation(16)
    gain = np.exp(rng.uniform(-2,2,16))
    wi,wh,wo = w
    wg = (wi[p]*gain,wh[p][:,p]*gain[:,None]/gain,wo[:,p]/gain)
    close(substitutions(wg,y,x),z)
    close(center(z+rng.normal(size=z.shape[:-1]+(1,))),z)
    table = orthogonal(raw,10,5)
    close(lookup(table,np.zeros((1,10)))[1][0],table[0]+table[1][:,2].sum(0)+table[2][:,2,2].sum(0))
    print('substitutions',z.shape,'grid',len(raw),'hidden permutation/positive scaling, output shifts OK')
    for n in (3,10):
        w = weights('s0',n=n)
        x,y = rng.normal(size=(2,16,n))
        rank,gap,edit,delta = demotion_edit(x)
        close(delta,np.array([conditional_D(v) for v in x]),2e-7)
        assert np.all(edit>=-1e-10)
        if n==3:
            close(delta,0)
        _,_,feat = designs(x,forward(w,x))
        assert all(np.isfinite(v).all() for v in feat.values())
        close(sobol(n,6,962041),sobol(n,6,962041))
        def pin(a):
            return center(-3*a-2*np.maximum(a[:,None,:]-a[:,:,None],0).sum(2))
        hybrid = []
        for s in [()]+[(i,) for i in range(n)]+pairs(n):
            h = y.copy()
            h[:,s] = x[:,s]
            hybrid.append(pin(h))
        close(anchors(np.stack(hybrid,1))[2],pin(x))
        assert np.array_equal(pin(x).argmax(1),rank[:,1])
        for q in (2,3,4):
            T = np.array([[comb(j,i)*(1-1/q)**i*(1/q)**(j-i) for i in range(n+1)]
                          for j in range(n+1)])
            close(T @ inversion(n,q),np.eye(n+1))
            close(T @ tail(n,q),(np.arange(n+1)>2).astype(float))
            sites = rng.normal(size=(1,n,q))
            pts,d = product_inputs(sites)
            f = product_logits(w,sites)
            idx = rng.integers(q**n,size=64)
            close(f[0,idx],forward(w,pts[0,idx]))
            coef,e = decompose(f,q,d)
            close(project(coef,q,d,n),f)
            close(e.sum(),np.mean((f*f).sum(2)))
            # Null under arbitrary nonlinear pair functions and output shifts.
            u = center(np.sin(pts[:,:,0:1]+pts[:,:,1:2])*rng.normal(size=n)
                       + np.cos(pts[:,:,-2:]).sum(-1,keepdims=True)*rng.normal(size=n))
            close(project(transform(u,n,q),q,d,2),u)
        print('n',n,'pinball null, D integral, q=2/3/4 sampler, transform, exact thinning algebra OK')
    g,m = knots(9),masses(knots(9))
    w = weights('s1',n=3)
    tab = grid3(w,9)
    x = np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)
    z = forward(w,x).reshape(9,9,9,3)
    close(np.einsum('ijkd,i,j,k->d',z,m,m,m),tab[0])
    for i,c in enumerate(('ijkd,j,k->id','ijkd,i,k->jd','ijkd,i,j->kd')):
        close(np.einsum(c,z,m,m),tab[1+i*9:1+(i+1)*9])
    for i,c in enumerate(('ijkd,k->ijd','ijkd,j->ikd','ijkd,i->jkd')):
        close(np.einsum(c,z,m).reshape(-1,3),tab[28+i*81:28+(i+1)*81])
    print('n3 independent weighted grid marginals OK')


def roundtrip():
    sites = np.random.default_rng(962057).normal(size=(1,3,32))
    for name in NAMES[:5]:
        z = product_logits(weights(name,n=3),sites)
        h = transform(transform(z,3,32),3,32,True)
        changed = z.argmax(-1)!=h.argmax(-1)
        tied = (z==z.max(-1,keepdims=True)).sum(-1)>1
        close(z,h)
        assert not (changed&~tied).any()
        print('roundtrip n3 q32',name,'max abs',abs(z-h).max(),'ties',tied.sum(),
              'changed',changed.sum(),'strict changes',(changed&~tied).sum())


if __name__=='__main__':
    checks()
    certificates()
    roundtrip()
