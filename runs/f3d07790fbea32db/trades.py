"""A sampled lower bound for *every* pairwise decision rule, independent of the fit."""
import ctypes as ct
from functools import cache
from itertools import combinations
import subprocess
import sys
from time import process_time
import numpy as np
from scipy.special import ndtr, ndtri, rel_entr
from data import CACHE, HERE, END, choices, digest, weights
from fit import ARCHIVE, predict

BITS = (np.arange(256)[:,None] >> np.arange(8)) & 1
MOMENTS = np.column_stack([np.ones(256,int), BITS,
                            *[BITS[:,i]*BITS[:,j] for i,j in combinations(range(8),2)]])


@cache
def packer():
    src = HERE/'trades.cpp'
    path = CACHE/(digest(np.frombuffer(src.read_bytes(),dtype=np.uint8))+'.so')
    if not path.exists():
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',
                        str(src),'-o',str(path)], check=True)
    f = ct.CDLL(str(path)).pack
    a = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
    f.argtypes = [ct.c_int, a, a, a]
    f.restype = None
    return f


def find(y):
    n = len(y)
    tape = np.zeros((n,32,8),np.uint8)
    totals = np.zeros(n,np.uint8)
    assert y.shape==(n,256) and y.max()<10 and y.min()>=0
    packer()(n,np.ascontiguousarray(y,dtype=np.uint8),totals,tape)
    r,s = np.nonzero(np.arange(32)<totals[:,None])
    cells = tape[r,s].astype(int)
    assert len(np.unique(256*r[:,None]+cells))==cells.size
    assert np.array_equal(MOMENTS[cells[:,:4]].sum(1), MOMENTS[cells[:,4:]].sum(1))
    z = y[r[:,None],cells]
    assert np.all(z[:,0]!=z[:,4]) and np.all(z[:,:4]==z[:,0,None]) and np.all(z[:,4:]==z[:,4,None])
    return r,cells


def strict(w, x):
    """Independently propagate integers on the exact dyadic sample and stored weights."""
    exp = max(float(v).as_integer_ratio()[1].bit_length()-1 for a in w for v in a.flat)
    wi,wh,wo = [np.ldexp(a,exp).astype(np.int64).astype(object) for a in w]
    e = max(float(v).as_integer_ratio()[1].bit_length()-1 for v in x.flat)
    xi = np.frompyfunc(int,1,1)(np.ldexp(x,e))
    np.testing.assert_array_equal(xi.astype(float),np.ldexp(x,e))
    h = 0
    for t, u in enumerate(xi.T):
        h = np.maximum(0,(h@wh.T if t else 0)+(u[:,None]*(1 << (t*exp)))*wi)
    z = h@wo.T
    assert ((z==z.max(1,keepdims=True)).sum(1)==1).all()
    return z.argmax(1)


def templates(n, seed, all_rows=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,10))
    ranks = x.argsort(1)[:,::-1]
    coin = rng.integers(2,size=n)
    r = np.arange(n)
    a,b = ranks[r,coin],ranks[r,coin+1]
    j = np.where(coin,ranks[:,0],ranks[r,rng.integers(2,10,size=n)])
    u,v = x[r,a],x[r,b]
    use = np.ones(n,bool) if all_rows else (u-v<.125)|(v<.15)
    active = r[use]
    u,v,a,b,j = (t[use] for t in (u,v,a,b,j))
    H,L = ndtr(-u),ndtr(v)
    wh = 8*H/(L+8*H)
    # The seven low variables use antithetic values conditional on being below v.
    rnd = rng.random((len(u),7))
    lo = ndtri(L[:,None]*rnd)
    hi = ndtri(L[:,None]*(1-rnd))
    sites = np.stack([np.column_stack([lo,ndtri(L*rng.random(len(L)))]),
                      np.column_stack([hi,-ndtri(H*rng.random(len(H)))])],axis=1)
    idx = np.arange(10)
    mask = (idx!=a[:,None]) & (idx!=b[:,None]) & (idx!=j[:,None])
    other = np.broadcast_to(idx,mask.shape)[mask].reshape(-1,7)
    cols = np.column_stack([other,j])
    for off in range(0,len(active),128):
        f = slice(off,off+128)
        rows = np.arange(len(u[f]))[:,None]
        cube = np.empty((len(rows),10,256))
        cube[rows[:,0],a[f],:] = u[f,None]
        cube[rows[:,0],b[f],:] = v[f,None]
        cube[rows,cols[f],:] = sites[f][:,BITS.T,np.arange(8)[:,None]]
        yield active[f], wh[f], np.ascontiguousarray(cube.transpose(0,2,1)),a[f],b[f]


def kl_lower(x, alpha=.05/4):
    """For each iid draw the capped statistic is in [0,1/128]."""
    p = np.minimum(128*x,1.).mean()
    lo,hi = 0.,p
    for _ in range(70):
        q = (lo+hi)*.5
        kl = rel_entr(p,q)+rel_entr(1-p,1-q)
        if len(x)*kl > np.log(1/alpha):
            lo = q
        else:
            hi = q
    return lo/128


def run(names,n,seed,dev):
    allw = [weights(name) for name in names]
    lower = np.zeros((len(names),n))
    ns = np.zeros((len(names),4),int)
    pool = [[] for name in names]
    started = process_time()
    count = 0
    print('trades PCG64',seed,'templates',n,'conditional on gap<.125 or lower<=.15 (others counted zero)')
    for ids,wh,cube,a,b in templates(n,seed):
        count += len(ids)
        if dev:
            correct = cube.argsort(2)[:,:,-2]
            assert (correct[:,:128]==b[:,None]).all() and (correct[:,128:]==a[:,None]).all()
            assert not len(find(correct)[0])
        for m,w in enumerate(allw):
            y = choices(w,cube.reshape(-1,10)).reshape(-1,256)
            r,z = find(y)
            if len(r)==0:
                continue
            cost = np.min(np.where(z<128,1-wh[r,None],wh[r,None]),1)/128
            selected = cube[r[:,None],z]
            saved = y[r[:,None],z]
            np.testing.assert_array_equal(strict(w,selected.reshape(-1,10)),saved.ravel())
            np.add.at(lower[m],ids[r],cost)
            crosses = (z.min(1)<128)&(z.max(1)>=128)
            candidates = ((saved==a[r,None])|(saved==b[r,None])).all(1)
            ns[m] += (len(r),crosses.sum(),candidates.sum(),len(np.unique(r)))
            pool[m].append((selected,saved))
    print('templates active',count,'of',n,'CPU before student comparisons',round(process_time()-started,3))
    for name,vals,counts,blocks in zip(names,lower,ns,pool):
        print('forced',name,'sets/mixed/candidate/grids',*counts,'mean/samplingSE/KL95family',
              *(f'{q:.10f}' for q in (vals.mean(),vals.std(ddof=1)/np.sqrt(n),kl_lower(vals))))
        if not blocks:
            continue
        xx = np.concatenate([p[0] for p in blocks])
        yy = np.concatenate([p[1] for p in blocks])
        print('strict dyadic checked',name,len(xx)*8,'sha',digest(xx,yy),
              'example sets first cube rows 0:4 vs 4:8',yy[0].tolist())
        print(np.array2string(xx[0],precision=8,max_line_width=200))
        if not dev:
            for key in ('sort','P','T','S','Wide'):
                pred = (xx.argsort(2)[:,:,-2] if key=='sort' else
                        predict('main',name,END,key,xx.reshape(-1,10)).argmax(1).reshape(-1,8))
                miss = (pred!=yy).sum(1)
                if key in ('sort','P','Wide'):
                    assert miss.min()>=1
                print('on trades',name,key,'fail counts [0..8]',*np.bincount(miss,minlength=9))
    print('trades CPU',round(process_time()-started,3))


def check():
    # Deliberately force multiple independent parity patterns and ties outside them.
    y = ((BITS[:,:3].sum(1)%2)*7+1)[None]
    n,idx = find(y)
    assert len(n)>0
    print('synthetic parity packed',len(n),'of 32')
    rng = np.random.default_rng(1779959)
    pure = (MOMENTS@rng.normal(size=(MOMENTS.shape[1],64))>0).T.astype(int)
    assert len(find(pure)[0])==0
    rows = []
    for ids,wh,cube,a,b in templates(2048,1779958,True):
        rows.append(np.stack([cube[:,:128].mean(1),cube[:,128:].mean(1)],1))
        assert np.isfinite(cube).all()
    print('synthetic pairwise null passed',len(pure),'template chunks',len(rows))


if __name__=='__main__':
    if sys.argv[1]=='dev':
        check()
        run(('s0','s1'),2048,1779957,True)
    else:
        run(ARCHIVE,int(sys.argv[1]),1771000,False)
