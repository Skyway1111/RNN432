"""No training or evaluation imports. Rebuild signals, spectra and repeated answer effects."""
import ctypes as ct
from functools import cache
from hashlib import sha256
from pathlib import Path
from subprocess import run
import sys
from time import process_time

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'.cache'
CONDITIONS = 'EWPRGOI'
GROUPS = [range(i,i+4) for i in (1,5,9,13,17)]+[range(i,i+2) for i in (21,23)]
SLOTS = np.arange(10)
K = np.arange(1,6)/10
COS = np.cos(2*np.pi*K[:,None]*SLOTS)
SIN = np.sin(2*np.pi*K[:,None]*SLOTS)


@cache
def build():
    CACHE.mkdir(exist_ok=True)
    lib = CACHE/'verify.so'
    run(['g++','-std=c++17','-O3','-march=native','-shared','-fPIC',str(ROOT/'check.cpp'),'-o',str(lib)],check=True)
    fn = ct.CDLL(str(lib)).check
    ary = lambda t: np.ctypeslib.ndpointer(t,flags='C_CONTIGUOUS')
    fn.restype = None
    fn.argtypes = [ct.c_int]*3+[ary(np.float32)]+[ary(float)]*4+[ary(np.uint8)]
    return fn


def panels(new=False,dev=False):
    if new:
        g = np.random.default_rng(1896300)
        return g.normal(size=(4096,10)),g.normal(size=(4096,10)),g.normal(size=(4096,16))
    first = 1899964 if dev else 1894000
    c = 1899971 if dev else 1894050
    rng = np.random.default_rng
    return (rng(c).normal(size=(2048,10)),
            np.vstack([rng(k).normal(size=(4096,10)) for k in [first,first+1]]),
            np.vstack([rng(k).normal(size=(4096,16)) for k in [first+2,first+3]]))


def spectra(a,b):
    p = np.sum((COS@a)*(COS@b)+(SIN@a)*(SIN@b),axis=-1)
    p[...,:4] *= 2
    z = p.sum(-1,keepdims=True)
    return np.divide(p,z,out=np.zeros_like(p),where=z!=0)


def check(w,panels):
    cal,x,eta = panels
    vals = np.zeros((*w.shape[:-1],3,10,16))
    answers = np.empty((*w.shape[:-1],len(x),3),dtype='u1')
    assert w.shape[-1]==432 and eta.shape==(len(x),16)
    build()(w.size//432,len(cal),len(x),np.ascontiguousarray(w),cal,x,eta,vals,answers)
    return vals,answers


def agreement(c,d,y):
    # Compare each same-arm pair to its shifted or cross-frequency counterpart.
    def prob(a,b):
        s = a==b
        return np.array([s.mean((1,2)),(s&(a!=y)).mean((1,2))]).T
    same = prob(c,d)
    cross = .5*(prob(c,d[:,[2,3,0,1]])+prob(c,d[:,[3,2,1,0]]))
    return np.stack((same-cross,same-prob(c,d[:,[1,0,3,2]])),2)


def imprint(s,idx):
    return .5*(s[...,0]-s[...,3])[:,idx].reshape(len(s),2,-1,3).mean(2).transpose(1,0,2)


def analyze(a,b,pan,digest=None):
    x = pan[1]
    y = np.argpartition(x,-2,axis=1)[:,-2]
    wa = np.concatenate([a,b],1)
    v,c = check(wa,pan)
    if digest is not None:
        got = np.stack([np.frombuffer(sha256(row).digest(),dtype='u1') for row in c])
        np.testing.assert_array_equal(got,digest)
    na = a.shape[1]
    s = spectra(v,v)
    a0,b0 = c[:,:na,:,0],c[:,na:,:,0]
    e = a0!=y
    f = np.cos((a0.astype(int)-y)*2*np.pi/10)-np.cos((a0.astype(int)-y)*8*np.pi/10)
    fp = (f*e).sum(-1)/e.sum(-1)
    d = np.stack([agreement(a0[:,i],b0[:,i],y) for i in GROUPS[:5]],1)
    return v,s,d,a0,fp


def fixture():
    def source(name):
        return np.load(CACHE/f'dev-0000-{name}.npz')
    with source('A2') as a,source('B2') as b:
        wa,wb = a['w'][:,:,-1],b['w'][:,:,-1]
    start = process_time()
    with source('proof') as proof:
        v,s,d,c,f = analyze(wa,wb,panels(dev=True),proof['digest'])
    print('all clean and paired decisions exact',8*46*8192*3)
    print('368 models 8192 rows CPU s including build',process_time()-start)
    with source('scoreA2') as z,source('causal') as q:
        truth = np.stack([z['spec'][:,:,-1,0],z['spec'][:,:,-1,3],q['power'][:,:,0]],2)
        print('largest power error, answer differences',abs(truth-s[:,:25]).max(),(z['win']!=c).sum())
        np.testing.assert_allclose(truth,s[:,:25],rtol=0,atol=5e-9)
        np.testing.assert_array_equal(c,z['win'])
        np.testing.assert_allclose(f,z['freq'][:,:,-1,0]-z['freq'][:,:,-1,3],atol=1e-12)


def ci(x):
    rng = np.random.default_rng(1896301)
    n = len(x)
    v = np.reshape(x,(n,-1))
    wt = rng.multinomial(n,np.ones(n)/n,5000)/n
    return np.stack([v.mean(0),*np.quantile(wt@v,[.025,.975],axis=0)],1)


def audit(n,new):
    pan = panels(new)
    with np.load(ROOT/'weights.npz') as z:
        a,b = z['a'][:n],z['b'][:n]
    with np.load(ROOT/'evidence.npz') as z:
        digest = z['checks'][:n]
        ref = z['ct_spectra'][:n]
        compare = z['ct_agree'][:n]
        quality = z['ct_quality'][:n]
    print('Independent C++ audit, fresh panel',new,n,'starts')
    st = process_time()
    results = []
    for i in range(0,n,8):
        v,s,d,c,fp = analyze(a[i:i+8],b[i:i+8],pan,None if new else digest[i:i+8])
        ans = (c==pan[1].argsort(1)[:,-2]).mean(-1)
        results.append((s,d,ans,fp))
    s,d,q,f = [np.concatenate(t) for t in zip(*results)]
    print('cpu s',process_time()-st)
    if not new:
        print('all clean and paired decisions exact',n*46*8192*3)
        print('maximum absolute error spectra, D, accuracy',
              np.max(abs(s-ref)),np.max(abs(d-compare)),np.max(abs(q-quality)))
        np.testing.assert_allclose(s,ref,atol=1e-9,rtol=0)
        np.testing.assert_allclose(d,compare,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(q,quality)
    for name,idx in zip(CONDITIONS,GROUPS):
        left,right = imprint(s,idx)
        err = .5*(f[:,idx].reshape(n,2,-1).mean(2)@np.array([1.,-1.]))
        print(name,'S O Q errors rows mean, lo, hi')
        print(ci(np.column_stack((left-right,err))).round(6))
    for name,t in zip(CONDITIONS,np.moveaxis(d,1,0)):
        print(name,'D, wrong D, excess, wrong excess')
        print(ci(np.column_stack([t[:,:,0],t[:,:,0]-t[:,:,1]])).round(6))


if __name__=='__main__':
    if sys.argv[1]=='fixture':
        fixture()
    else:
        audit(int(sys.argv[2]),sys.argv[1]=='new')
