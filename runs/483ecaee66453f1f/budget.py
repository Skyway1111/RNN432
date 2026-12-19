"""Supplemental dose controls using the frozen forecast clocks and paired streams."""
import ctypes as ct
from functools import cache
import subprocess
import sys

import numpy as np

from model import A,ROOT,WORK,I,P,parallel,rng,variant,matched
from study import load,combine,save,digest
from trial import PAIR,POS,arm_record
from stats import row,decision,decisions,changed

NAMES=('min','mean','RMS','max','move','moveMemory','moveLocal')


@cache
def dll():
    path=WORK/'budget.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp-simd','-ffast-math',
                    '-mprefer-vector-width=512','-fPIC','-shared',ROOT/'budget.cpp','-o',path],check=True)
    func=ct.CDLL(str(path)).budget
    func.argtypes=[I,I,I,P,P,P,P]
    func.restype=None
    return func


def run(job):
    seed,p,s,info=job
    t,late,h=map(int,info[:3])
    times=t+np.array([h,0] if late else [0,h])
    out=[]
    for stage in (1,2):
        xy=rng(seed,stage).standard_normal((h,2,1024))
        onset=variant(s,t,xy)[0][times-t]
        xy=rng(seed,stage+5).standard_normal((512,2,1024))
        path=np.empty((2,513,3,8))
        path[:,0]=onset
        path[:,0,0,A]-=info[3]
        log=np.empty((128,2,4))
        group=[]
        for k,name in enumerate(NAMES):
            dll()(*map(int,times),k,xy.ctypes.data,path[0].ctypes.data,path[1].ctypes.data,log.ctypes.data)
            assert np.isfinite(path).all()
            if k==0:
                other=matched(onset,times,xy,info[3])[0]
                np.testing.assert_array_equal(path,other)
            raw=k<4
            proposed=log[:,:,0 if raw else 2]
            delivered=log[:,:,1 if raw else 3]
            if name!='moveLocal':
                np.testing.assert_allclose(abs(delivered[:,0]),abs(delivered[:,1]),rtol=0,atol=1e-14)
                norm=(np.min if k==0 else np.mean if k==1 else np.max if k==3 else None)
                mag=norm(abs(proposed),1) if norm else np.sqrt(np.mean(proposed**2,1))
                np.testing.assert_allclose(mag,abs(delivered[:,0]),rtol=0,atol=1e-14)
            group.append(dict(w=path[:,-1,0].copy(),record=np.array([arm_record(x,p) for x in path]),
                              sizes=np.linalg.norm(log,axis=0),zero=np.sum(proposed==0,axis=0),
                              cross=(proposed[:,0]*proposed[:,1]<0).sum()))
        out.append(combine(group))
    return dict(seed=seed,**combine(out))


def generate(root,n):
    s=load(root/'screen.npz')
    jobs=[(int(s['seed'][k]),int(s['p'][k]),s['z'][k],s['info'][k])
          for k in np.flatnonzero(s['take'])[:n]]
    dll()
    return combine(parallel(run,jobs))


def check_first(root):
    from check import torch_step
    s=load(root/'screen.npz')
    i=np.flatnonzero(s['take'])[0]
    info=s['info'][i]
    seed=int(s['seed'][i])
    t,late,h=map(int,info[:3])
    times=t+np.array([h,0] if late else [0,h])
    xy=rng(seed,1).standard_normal((h,2,1024))
    onset=variant(s['z'][i],t,xy)[0][times-t]
    xy=rng(seed,6).standard_normal((512,2,1024))
    path=np.empty((2,513,3,8))
    path[:,0]=onset
    path[:,0,0,A]-=info[3]
    log=np.empty((128,2,4))
    error=0.
    for k,name in enumerate(NAMES):
        dll()(*map(int,times),k,xy.ctypes.data,path[0].ctypes.data,path[1].ctypes.data,log.ctypes.data)
        for step in (0,9,127):
            state=path[:,step]
            ordinary=[torch_step(x,xy[step],clock+step) for x,clock in zip(state,times)]
            masked=[torch_step(x,xy[step],clock+step,1) for x,clock in zip(state,times)]
            part,coord=(1,A) if k<4 else (0,(0,A))
            target=np.array([v[part][coord]-u[part][coord] for v,u in zip(masked,ordinary)])
            size=np.sqrt(np.mean(target**2))
            if k in (0,1,3):
                size={0:np.min,1:np.mean,3:np.max}[k](abs(target))
            for j in (0,1):
                update=np.copysign(size,target[j] or target[1-j])
                if k<4:
                    y=torch_step(state[j],xy[step],times[j]+step,site=A,add=update)[0]
                else:
                    y=(masked if k==5 else ordinary)[j][0].copy()
                    y[0,A]=ordinary[j][0][0,A]+(target[j] if k==6 else update)
                error=max(error,np.max(abs(path[j,step+1]-y)))
    print('P8 Torch one-update max discrepancy',error)
    assert error<1e-10


def report(root):
    s=load(root/'screen.npz')
    trial=load(root/'trial.npz')
    v=load(root/'budget.npz')
    n=len(v['seed'])
    print('\nP8 single-site dose diagnostics',n,digest(v))
    check_first(root)
    replay=generate(root,2)
    for key in replay:
        np.testing.assert_array_equal(replay[key],v[key][:2])
    print('P8 replay exact',v['seed'][:2])
    np.testing.assert_array_equal(v['seed'],trial['seed'][:n])
    np.testing.assert_array_equal(v['w'][:,:,0],trial['pw'][:n,:,:,POS.index('matched')])
    np.testing.assert_array_equal(v['record'][:,:,0],trial['pair'][:n,:,:,PAIR.index('matched')])
    p=s['p'][s['take']][:n]
    z=decision(v['w'],p)
    np.testing.assert_array_equal(z[...,0],v['record'][...,9])
    print('Repeated minimum arm exact. R then O.')
    for j in (0,1):
        decisions(NAMES,z[:,:,:,j])
    g=z[:,:,:,0]-z[:,:,:,1]
    ref=trial['pair'][:n,:,:,PAIR.index('both'),9]
    row('P8 local gap−RMS raw gap',ref[:,:,0]-ref[:,:,1]-g[:,:,2,0],'>.20')
    row('P8 moveMemory gap−move gap',g[:,:,5,0]-g[:,:,4,0],'>.25')
    for i,name in enumerate(NAMES):
        print(name,'R,O L2 norm of local and delivered raw, local and delivered weight')
        print(v['sizes'][:,:,i].mean((0,1)))
        print('zeros R,O and opposite signs out of',256*n,v['zero'][:,:,i].sum((0,1)),v['cross'][:,:,i].sum())
        print('uninterrupted 64 and #entries R O',v['record'][:,:,i].mean((0,1))[:,[2,10]])
        row(name+' Y R−O',g[:,:,i,0])
        for j in (1,2):
            row(name+' accuracy R−O tie'+str(j-1),g[:,:,i,j])
        if i in (2,4,5):
            changed(v['w'][:,:,i,1],v['w'][:,:,i,0],p)
    print('Raw zeros in move arms denote no direct gradient correction to form the baseline proposal.')
    print('moveMemory then substitutes the local masked first and second moments. Other move arms keep native moments.')


if __name__=='__main__':
    root=WORK if '--pilot' in sys.argv else ROOT
    if sys.argv[1]=='report':
        report(root)
    else:
        save(root/'budget.npz',generate(root,int(sys.argv[1])))
