"""Estimate Gaussian interaction energy without inversion or noisy squared plug-ins."""
import sys
import numpy as np
from model import CACHE,END,NAMES,STOPS,anchors,forward,lookup,norm2,pairs,substitutions,weights
from products import estimate,fmt,label_mass
from grids import tables
from three import order3


def dot(x,y):
    return np.einsum('ij,ij->i',x,y)


def truth(x,y):
    n = x.shape[1]
    best = (-x).argsort(1)[:,1]
    def labels(s):
        a = y.copy()
        a[:,s] = x[:,s]
        return (-a).argsort(1)[:,1]
    same = np.array([labels(s)==best for s in [()]+[(i,) for i in range(n)]+pairs(n)])
    approx = (same[n+1:].sum(0)-(n-2)*same[1:n+1].sum(0)
              +((n-1)*(n-2)//2)*same[0])
    return 1-approx


def data(seed,n,count):
    gen = np.random.default_rng(seed)
    for i in range(0,count,4096):
        yield gen.standard_normal((2,min(4096,count-i),n))


def label_check(n,count):
    pieces=[]
    for seed in (966600+n,966700+n):
        piece = np.concatenate([truth(x,y) for x,y in data(seed,n,count)])
        print('anchored label',n,seed,len(piece),fmt(piece))
        pieces.append(piece)
    print('label joint',n,'true orders 1 2 >2',*label_mass(n),'estimated >2',fmt(np.concatenate(pieces)))


def measure(w,table,x,y):
    c = table[0]
    u,g = lookup(table,x)
    f = forward(w,x)
    z = substitutions(w,y,x)
    a,b,d = anchors(z)
    total = norm2(f)
    v = dot(f-c,f-a)
    h = dot(f-u,f-b)
    r = dot(f-g,f-d)
    stats = [total,total-v,v-h,h-r,r,dot(f,f-d),norm2(f-g),
             dot(f-g,d-g),norm2(f-u),dot(f-d,f-d)]
    if x.shape[1]==10:
        stats.append(dot(f-g,order3(w,x,y,z)))
    return np.column_stack(stats)


def profile(n,name,t):
    w = weights(name,t,n)
    table = tables(n,name,t)['G']
    count = 262144 if n==10 and t==END else 32768
    values = []
    for seed in (966600+n,966700+n):
        rows = np.concatenate([measure(w,table,x,y) for x,y in data(seed,n,count)])
        values.append(rows)
    z = np.concatenate(values)
    split = [fmt(block[:,4],block[:,0]) for block in values]
    print('direct',n,name,t,len(z),fmt(z[:,0]),
          *(fmt(u,z[:,0]) for u in z[:,1:10].T),*split,flush=True)
    if n==10:
        direct = z[:,[0,4,10]]
        d,x,v = direct.T
        print('direct3',name,t,len(d),'V3',fmt(v,d),'V>3',fmt(x-v,d),'V3/V>2',fmt(v,x),flush=True)
        if t==END:
            np.save(CACHE/f'v3_{name}.npy',direct)
    return z[:,[0,4]]


def compare(results):
    print('Prior #495 nominal ratios, anchored means, signed deltas. Prior SE unknown')
    comp = {}
    for name,ref in zip(NAMES,(.05717,.06463,.14540,.08209,.05452,.12963)):
        d,x = results[name].T
        m,se = estimate(x,d)
        comp[name] = m,(x-m*d)/d.mean()
        print('prior anchor diff',name,ref,m,m-ref,'SE',se)
    for name in ('s2','example'):
        for other in ('s0','s4'):
            d1,z1 = comp[name]
            d2,z2 = comp[other]
            print('paired excess',name,other,fmt(d1-d2+z1-z2))


if __name__=='__main__':
    print('Anchored PCG64 966600+n,966700+n. Mean(SE) by row. Last 2 columns split panels')
    print('n net update N total||f||² normalized energies order 0 1 2 >2 >2-noCV '
          'table-residual excess table->1 one-anchor-residual split-A split-B')
    for n in map(int,sys.argv[1:]):
        label_check(n,262144 if n==10 else 32768)
        results = {}
        for name in NAMES if n==10 else NAMES[:5]:
            for step in ((END,) if name=='example' else STOPS):
                results[name] = profile(n,name,step)
        if n==10:
            compare(results)
