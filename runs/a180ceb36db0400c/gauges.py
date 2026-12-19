"""Exploratory sensitivity to choice-preserving changes of the represented scores."""
import ctypes as ct
from functools import cache
import hashlib
import subprocess
import sys
from time import process_time
import numpy as np

from energy import dot
from evaluate import avg,show
from forecast import panels
from intervene import choices,quartets,reversal
from model import CACHE,HERE,NAMES,align,anchors,center,forward,knots,lookup,norm2,orthogonal,pairs,sobol,substitutions,thin,weights
from products import fmt
from three import pack


@cache
def kernel():
    files = [HERE/f'{name}.cpp' for name in ('gauges','three','pairs')]
    sha = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    path = CACHE/(sha+'.so')
    if not path.exists():
        subprocess.run(['g++','-shared','-fPIC','-O3','-march=native','-ffp-contract=fast','-fno-math-errno',
                        '-std=c++17',str(files[0]),'-o',str(path)],check=True)
    op = ct.CDLL(str(path)).variants
    p = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i = ct.c_int
    op.argtypes = (p,p,i,p,i,i,i,p,p)
    op.restype = None
    return op


def generate(w,y,k,subsets=None):
    grid = knots(k)
    wt = pack(w)
    read = np.ascontiguousarray(w[2]-w[2].mean(0))
    ys = align(y)
    if subsets is None:
        subsets = [()]+[(i,) for i in range(10)]+pairs(10)
    out = np.zeros((sum(k**len(s) for s in subsets),41))
    j = 0
    for s in subsets:
        n,m = (s+(10,10))[:2]
        kernel()(wt,read,len(ys),ys,n,m,k,grid,out[j:])
        j += k**len(s)
    return out/len(y)


def row_scale(v,n):
    return v/np.where(n>0,np.sqrt(n/10),1)[...,None]


def scores(f,r2):
    floor = np.partition(f,-3,axis=-1)[...,-3,None]
    clipped = np.maximum(f,floor)
    last = f.copy()
    last[...,-1] = clipped[...,-1]
    return {'raw':f,'radial':row_scale(f,r2),'unit':row_scale(f,norm2(f)),
            'clip':center(clipped),'last':center(last),'others':center(f+clipped-last)}


def values(raw):
    a,b,c,d = center(raw[:,:40].reshape(-1,4,10)).transpose(1,0,2)
    e = np.zeros_like(a)
    e[:,-1] = raw[:,40]
    return dict(raw=a,radial=b,unit=c,clip=d,last=center(a+e),others=center(d-e))


def audit():
    w = weights('s0')
    y = np.random.default_rng(962061).normal(size=(16,10))
    k = 5
    vals = values(generate(w,y,k))
    count = 0
    for s in [()]+[(i,) for i in range(10)]+pairs(10):
        x = y.copy()
        for ix in np.ndindex((k,)*len(s)):
            x[:,s] = knots(k)[list(ix)]
            f = scores(forward(w,x),norm2(x))
            for key,a in f.items():
                np.testing.assert_allclose(a.mean(0),vals[key][count],atol=1e-9)
            count += 1
    print('all represented score means OK',count)
    t = process_time()
    gen = generate(w,sobol(10,9,962062),49,pairs(10)[::3])
    print('timing 15 pairs x49x49x512',process_time()-t,'max',abs(gen).max())


def independent(x,w,f,gs):
    # Use the iid test queries, with fresh anchors to estimate V>2 in each score convention.
    rng = np.random.default_rng(967240)
    values = {key:[] for key in f}
    for start in range(0,len(x),2048):
        s = slice(start,min(start+2048,len(x)))
        a = x[s]
        b = rng.normal(size=a.shape)
        diff = a*a-b*b
        sq = norm2(b)[:,None]+np.column_stack([np.zeros(len(a)),diff,
                        *(diff[:,i]+diff[:,j] for i,j in pairs(10))])
        z = scores(substitutions(w,b,a),sq)
        for key,v in z.items():
            values[key].append(dot(f[key][s]-gs[key][s],f[key][s]-anchors(v)[2]))
    return {key:np.concatenate(val) for key,val in values.items()}


def investigate(name,x,xx,target,k,bits):
    w = weights(name)
    seeds = [964000+2*NAMES.index(name)+p for p in range(2)]
    start = process_time()
    raw = [generate(w,sobol(10,bits,s),k) for s in seeds]
    h = hashlib.sha256()
    for a in raw:
        h.update(a)
    print('gauge setup',name,seeds,k,bits,'queries',2*(1<<bits)*len(raw[0]),h.hexdigest(),
          'CPU',process_time()-start,flush=True)
    both = np.vstack([x,xx])
    f = scores(forward(w,both),norm2(both))
    g,alt = {},{}
    for key,val in values((raw[0]+raw[1])/2).items():
        g[key] = lookup(orthogonal(val,10,k),both)[1]
        coarse = lookup(orthogonal(thin(val,10,k),10,(k+1)//2),x)[1]
        alt[key] = {'halfgrid':coarse.argmax(1)}
        orig = f[key]
        np.testing.assert_array_equal(orig.argmax(1),f['raw'].argmax(1))
        if key in ('clip','last','others'):
            gap = lambda z:np.diff(np.sort(z,axis=1)[:,-2:],axis=1)
            np.testing.assert_allclose(gap(orig),gap(f['raw']),atol=1e-10)
    for panel,a in enumerate(raw):
        for key,v in values(a).items():
            alt[key][f'scr{panel}'] = lookup(orthogonal(v,10,k),x)[1].argmax(1)
    old = abs(center((g['raw']-g['last'])[:,:9])).max()
    assert old < 1e-9
    print('same strict choices, top-two margins preserved by clip variants. old9 projection max delta',old,flush=True)
    rank = (-x).argsort(1)
    energy = independent(x,w,f,g)
    out = {}
    for key in f:
        a,b = f[key][:len(x)],g[key][:len(x)]
        z = choices(a,b,rank,False)
        r = reversal(f[key][len(x):],g[key][len(x):],target)
        j = b.argmax(1)
        print('gauge-energy',name,key,'V>2',fmt(energy[key],norm2(a)),
              'squared residual',fmt(norm2(a-b),norm2(a)))
        out[key] = dict(F=z['f'],G=z['g'],rot=z['rot'],flip=z['flip'],last=(j==9),
                        RF=r['F'],R=r['G'],Rrot=r['rot'])
        for label,p in alt[key].items():
            out[key][label] = p==rank[:,1]
            out[key][label+'Flip'] = p!=j
    return out


def report(name,out,m):
    for key,z in out.items():
        print('gauge',name,key,show(z,'F G rot flip last'),
              'G-raw',fmt(z['G'].astype(float)-out['raw']['G']),
              'rot-G',fmt(z['rot']-z['G']),show(z,'RF R Rrot',m),
              'Rrot-R',fmt((z['Rrot']-z['R'])*m,m),
              show(z,'halfgrid halfgridFlip scr0 scr0Flip scr1 scr1Flip'),flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        audit()
    else:
        k,bits = map(int,sys.argv[1:3])
        x = panels(10,32768)
        xx,target,m = quartets(10,7,8192)
        rows = []
        for name in sys.argv[3:]:
            z = investigate(name,x,xx.reshape(-1,10),target,k,bits)
            report(name,z,m)
            rows.append(z)
        report('equal-model',{key:avg([r[key] for r in rows]) for key in rows[0]},m)
