"""Exploratory natural gradient control. Frozen labels and stages unchanged."""
from functools import cache
import sys
import hashlib
import subprocess
import ctypes as ct
from sim import np, rng, ROOT, TMP, RATES, B, initial, load, save, rows, collect, supports, CONTRAST, digest
from analysis import side
from study import methods
from inference import means


@cache
def lib():
    source=ROOT/'halves.cpp'
    key=hashlib.sha256(b''.join(p.read_bytes() for p in [source,ROOT/'engine.cpp',ROOT/'gradient.h',ROOT/'polar.h'])).hexdigest()[:16]
    dest=TMP/f'live-{key}.so'
    if not dest.exists():
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math','-fopenmp-simd',
                        '-mprefer-vector-width=512','-fPIC','-shared',str(source),'-o',str(dest)],check=True)
    f=ct.CDLL(str(dest)).halves
    f.argtypes=[ct.c_int,ct.c_int]+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*5
    f.restype=None
    return f


def one(job,end):
    s,w=job
    f=lib()
    state=np.zeros((8,3,10))
    state[:,0]=w
    gen=rng(s,40)
    sign=rng(s,41).choice([-1.,1.],(1536,2))
    err=np.zeros(1)
    out=[]
    for t in range(0,end,512):
        x=gen.standard_normal((512,2,B))
        f(t,512,RATES,x,sign,state,err)
        if t+512 in [1536,4096,16384]: out.append(state[:,0].copy())
    assert err[0]<1.e-12 and np.isfinite(state).all()
    return dict(seed=s,w=np.stack(out),err=err[0])


def sample(end):
    h=load('predV')
    lib()
    z=collect(rows(zip(h['seed'],h['start']),lambda job:one(job,end)))
    save('live',z)


def report():
    z=load('live')
    f=load('predV')
    a=load('trainV')
    np.testing.assert_array_equal(z['seed'],f['seed'])
    print('EXPLORATORY live half gradients',len(z['seed']),digest(z),'max half-mean discrepancy',z['err'].max())
    end=16384 if z['w'].shape[1]>2 else 4096
    replay=one((f['seed'][0],f['start'][0]),end)
    for k,v in replay.items(): np.testing.assert_array_equal(v,z[k][0])
    print('bitwise repeated',replay['seed'])
    p=np.sign((side(f,methods('V','pred'),'V',4096)==3)@CONTRAST)
    for t,w in zip([1536,4096,16384],z['w'].transpose(1,0,2,3)):
        y=(supports(w)==3).reshape(len(w),2,4)@CONTRAST
        v=(side(a,methods('V','train'),'V',t)==3)@CONTRAST
        o=(side(a,methods('V','train'),'ownV',t)==3)@CONTRAST
        print('age',t,'Vlive and H counts following,zero,opposing',
              np.stack([((p[:,None]*y)>0).sum(0),(y==0).sum(0),((p[:,None]*y)<0).sum(0)]).T)
        means(net_Vlive=y[:,0],net_H=y[:,1],signed_Vlive=p*y[:,0],signed_H=p*y[:,1],
              signed_difference=p*(y[:,0]-y[:,1]),Vlive_minus_V=p*(y[:,0]-v),H_minus_ownV=p*(y[:,1]-o))


if __name__=='__main__':
    if sys.argv[1]=='check':
        w=initial([2139950])[0]
        z=one((2139950,w),4096)
        print('dev',z['err'],z['w'].shape)
    elif sys.argv[1]=='report': report()
    else: sample(int(sys.argv[1]))
