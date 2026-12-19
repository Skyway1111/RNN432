"""ARC M2,2. Four assignments form one paired contrast per start."""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
from pathlib import Path
import ctypes as ct
import os
import subprocess
import time

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
TMP = ROOT/'.cache'
TMP.mkdir(exist_ok=True)
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['OPENBLAS_NUM_THREADS']=='1'
assert os.environ['OMP_NUM_THREADS']=='2'
B, WARM, LATE = 1024, 16384, 32768
TIMES = np.array([32,64,128,256,384,512,640,768,896,1024,1280,1536,1792,2048,2560,3072,4096,
                  6144,8192,12288,WARM,24576,LATE])
ASSIGN = np.array([[0,0],[0,1],[1,0],[1,1]])
CONTRAST = np.array([.5,-.5,-.5,.5])
RATES = np.arange(LATE)
lr = .04/np.sqrt(2.)*np.minimum(RATES/WARM,1.)*.01**(2*RATES/2**20)
RATES = np.column_stack([.001*lr,lr/(1-.9**(RATES+1)),1/np.sqrt(1-.999**(RATES+1))])
MODES = ['full','square','second','first','flip','native','race']


def rng(seed,stage):
    return np.random.default_rng([int(seed),stage])


def initial(seeds):
    import torch
    from az.tiny import initial
    torch.set_num_threads(1)
    return np.stack([initial(int(s)) for s in seeds])


def rows(jobs,fn):
    """Always at most two active threads, including the caller."""
    it = iter(jobs)
    with ThreadPoolExecutor(1) as pool:
        for one in it:
            two = next(it,None)
            if two is None:
                yield fn(one)
            else:
                pending=pool.submit(fn,two)
                yield fn(one)
                yield pending.result()


def collect(results):
    z = list(results)
    return {k: np.stack([u[k] for u in z]) for k in z[0]}


def digest(z):
    h=sha256()
    for k in sorted(z):
        h.update(k.encode())
        h.update(np.ascontiguousarray(z[k]))
    return h.hexdigest()


def save(name,z):
    for k,v in z.items():
        if np.asarray(v).dtype.kind=='f': assert np.isfinite(v).all(),k
    np.savez_compressed(ROOT/(str(name)+'.npz'),**z)
    print(name,len(z['seed']),digest(z),flush=True)


def load(name):
    with np.load(ROOT/(str(name)+'.npz')) as f:
        return dict(f)


@cache
def engine():
    flags=['-std=c++17','-O3','-march=native','-ffast-math','-fopenmp-simd',
           '-mprefer-vector-width=512','-fPIC','-shared']
    inputs=[ROOT/'engine.cpp',ROOT/'polar.h',ROOT/'gradient.h',ROOT.parent.parent/'az/tiny.cpp']
    h=sha256(str(flags).encode()+b''.join(p.read_bytes() for p in inputs)).hexdigest()[:16]
    path=TMP/('kernel-'+h+'.so')
    if not path.exists():
        subprocess.run(['g++',*flags,str(inputs[0]),'-o',str(path)],check=True)
    lib=ct.CDLL(str(path))
    types={'i':ct.c_int,'d':np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS'),
           'a':np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')}
    for name,spec in [('population','iddd'),('donor','iiddddd'),('run','iiiiiidddaddadadd'),('compare','iddd'),('exp_test','idd')]:
        f=getattr(lib,name)
        f.restype=None
        f.argtypes=[types[c] for c in spec]
    return lib


@cache
def radius():
    # Tabulated Rayleigh moments, as in noise-moments.
    x,weight=np.polynomial.legendre.leggauss(128)
    r=6*(1+x)
    mass=6*weight*r*np.exp(-.5*r*r)
    y=np.arange(-4095,4096)/4096
    f=r*expit((y/(1-abs(y)))[:,None]*r)
    return np.vstack([[0.,0.],np.column_stack([f@mass,(f*f)@mass]),[np.sqrt(np.pi/2),2.]])


def amplitude(w,n,block,x):
    z=np.zeros((3,10))
    z[0]=w
    scale=np.empty((n,10))
    engine().donor(n,block,radius(),RATES,x,z,scale)
    return scale,z


def window(base,power,n,raw=False):
    """Constant dose over n steps. Match Adam-weighted (or unweighted) energy."""
    total=power if np.isscalar(power) else power@base
    return np.full(n,np.sqrt(total/(n if raw else base[:n].sum())))


def config(scale,names):
    # Dose, mode, site persistence in updates (0 held), controls.
    n=len(scale)
    base=.999**-np.arange(n,dtype=float)
    arms=[]
    dose=[]
    for name in names:
        if name=='native':
            arms.append([5,0,0,0,0,0,0,0])
            dose.append(np.zeros((n,2)))
            continue
        design,mode,repeat,control=(name+':::').split(':')[:4]
        kind={'L':1,'remove':-2,'add':2}.get(design,0)
        s=scale[:,int(design[:1]=='V')]
        if kind:
            s=np.full(n,float(kind==1))
        elif design in ['minN','minV','ownN','ownV']:
            local=scale[:,2:6] if design[-1]=='N' else scale[:,6:]
            s=local.min(1)
        elif design[0] in 'NV':
            suffix=design[1:]
            if suffix:
                raw=suffix.startswith('u')
                if raw: suffix=suffix[1:]
                s=window(base,s@s if raw else s*s,int(suffix),raw)
        elif design[0]=='P':
            p,h=design[1:].split('/')
            raw=h.startswith('u')
            s=window(base,float(p)**2,int(h.lstrip('u')),raw)
        else: raise ValueError(name)
        x=np.pad(s,(0,n-len(s))) if len(s)<n else s
        swap=int(control[1:]) if control.startswith('s') else 0
        assert abs(swap)<=n
        for k,(i,j) in enumerate(ASSIGN):
            amt=local[:,[i,2+j]] if design.startswith('own') else np.column_stack([x,x])
            match=ref=0
            if control in ['global','layer','clock','layers']:
                match=1 if control in ['global','clock'] else 3
                if control in ['clock','layers']:
                    assert names[0]==design and design in ('N','L','V')
                    mode='native'
                    ref=k
                else:
                    assert names[-1]=='native'
                    ref=(len(names)-1)*4
            arms.append([MODES.index(mode or 'full'),i,j,int(repeat or 0),match,ref,swap,kind])
            dose.append(amt)
    assert len(arms)<=128 and len(dose)==len(arms)
    return np.array(arms,np.int32),np.stack(dose)


def sites(w):
    return np.concatenate([w[...,:2],w[...,8:]-w[...,6:8]],-1)


def support(weights):
    """Dyadic open rays. 1 first only, 2 second only, 3 both, 0 all ties."""
    frac=[float(x).as_integer_ratio() for x in weights]
    den=max(q for n,q in frac)
    a,b,r,s,u,v,i,j,l,m=[n*(den//q) for n,q in frac]
    d,e=l-i,m-j
    if a*b<0:
        return int(min(d,e)<0)+2*int(max(d,e)>0)
    if a*b>0:
        a,b=abs(a),abs(b)
        t=(r*a+s*b)*b-(u*a+v*b)*a
        first=d if t>0 else e if t<0 else 0
        last=a*d+b*e
        return int(min(first,last)<0)+2*int(max(first,last)>0)
    # Degenerate vertical inputs.
    from az.tiny import unpack
    from experiments.tiny_sectors import sectors
    signs={z for _,z,_ in sectors(unpack(weights))}
    return int(-1 in signs)+2*int(1 in signs)


def supports(w):
    return np.fromiter(map(support,w.reshape(-1,10)),np.int8).reshape(w.shape[:-1])


def trial(job,names,span=1536,end=WARM,block=0,stage=10,blind=True,times=TIMES):
    seed,w=job
    assert span<=end<=LATE and span%512==0 and end%512==0
    assert block>=-1 and (not block or 512%block==0)
    lib=engine()
    data=rng(seed,stage)
    first=np.empty(0) if block>0 else data.standard_normal((span,2,B))
    scale,donor=amplitude(w,span,block,first)
    cfg,dose=config(scale,names)
    sign=rng(seed,stage+1).choice([-1.,1.],(span,2))
    draw=rng(seed,stage+2).integers(0,2,span,dtype=np.int32)
    a=len(cfg)
    z=np.zeros((a,3,10))
    z[:,0]=w
    events=np.zeros((a,3,4),np.int32)
    info=np.zeros((a,56))
    assert block==0 or not np.any(abs(cfg[:,7])==2)
    path=np.empty((512,a,10))
    times=times[times<=end]
    snaps=np.empty((len(times),a,10))
    for t in range(0,end,512):
        x=first if block>0 else first[t:t+512] if t<span else data.standard_normal((512,2,B))
        lib.run(t,512,a,span,block,int(blind),radius(),RATES,x,cfg,dose,sign,draw,z,events,info,path)
        ix=(times>t)&(times<=t+512)
        if ix.any(): snaps[ix]=path[times[ix]-t-1]
        if t+512==span:
            cut=z.copy()
            cutinfo=info.copy()
            if names[-1]=='native': np.testing.assert_array_equal(z[-1],donor)
        if t+512==min(4096,end): early=events.copy()
    assert np.isfinite(snaps).all() and np.isfinite(z).all()
    return dict(seed=seed,start=w,snaps=snaps,cut=cut,events=events,early=early,
                info=info[:,:6].copy(),cutinfo=cutinfo,power=(scale**2).sum(0),
                weighted=(scale**2*.999**(-np.arange(span)[:,None])).sum(0),
                fourth=(scale**4*.999**(-2*np.arange(span)[:,None])).sum(0))


def cohort(seeds,names,**kw):
    w=initial(seeds)
    engine()
    radius()
    tick=time.process_time()
    z=collect(rows(zip(seeds,w),lambda job:trial(job,names,**kw)))
    print('cost',len(seeds),len(names),kw,round(time.process_time()-tick,3),flush=True)
    return z


def summarize(z,names,times):
    y=z['snaps'][...,:len(names)*4,:]
    t0=time.process_time()
    p=(supports(y)==3).reshape(len(y),len(times),len(names),4)@CONTRAST
    print('support cpu',round(time.process_time()-t0,3),flush=True)
    print('times',times)
    print('Δ, nonzero, by assignment',flush=True)
    for name,r in zip(names,p.transpose(2,1,0)):
        print(name,'mean',np.round(r.mean(1),3),'nonzero',np.count_nonzero(r,axis=1),
              'hist',np.bincount(2+(r[-1]*2).astype(int),minlength=5))
    return p


if __name__=='__main__':
    import sys
    n,block,end,span=map(int,sys.argv[1:5])
    names=sys.argv[5:]
    z=cohort(np.arange(2137000,2137000+n),names+['native'],end=end,span=span,block=block)
    print('energy medians raw and age-adjusted L2',*[np.sqrt(np.median(z[k],axis=0)) for k in ('power','weighted')])
    summarize(z,names,TIMES[TIMES<=end])
