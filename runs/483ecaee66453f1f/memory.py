"""Can a rejected negative input carry forward a change in the weak readout?"""
import ctypes as ct
from functools import cache
import subprocess
import sys
import time

import numpy as np

from geometry import regions,support
from model import A,B,C,D,E,T0,WARM,ROOT,WORK,I,P,rng,parallel,table,variant
from study import combine,save,load,digest

NAMES=('N','offNeg','drop','double','undoD','prepay','other','equate','dropC','first')
END=32768


@cache
def dll():
    path=WORK/'memory.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp-simd','-ffast-math',
                    '-mprefer-vector-width=512','-fPIC','-shared',ROOT/'carry.cpp','-o',path],check=True)
    func=ct.CDLL(str(path)).carry
    func.argtypes=[I,I,I,I,P,P,P,P,P]
    func.restype=None
    return func


def carry(t,s,rows,index,field=False,trace=False):
    u=s.copy(order='C')
    log=np.zeros(10)
    path=None
    if trace:
        path=np.empty((len(rows),3,8))
    dll()(t,len(rows),index,field,rows.ctypes.data,table().ctypes.data,
          u.ctypes.data,log.ctypes.data,path.ctypes.data if trace else None)
    assert np.isfinite(log).all() and np.isfinite(u).all()
    return u[0],log,path


def run(job):
    seed,p,t,s,action=job
    n=END-t
    if action=='memorypred':
        x=np.empty((6,5,10))
        for rep in range(6):
            rows=rng(seed,130+rep).standard_normal((n,24))
            for j in range(5):
                x[rep,j]=carry(t,s,rows,j,True)[1]
        return dict(seed=seed,clock=x)
    check=action=='check'
    stages=(1,2)
    w=np.empty((len(stages),len(NAMES),2,8))
    times=np.empty((len(stages),len(NAMES),10))
    for i,stage in enumerate(stages):
        rows=np.empty((n,2,1024))
        rng(seed,stage).standard_normal(out=rows[:WARM-t])
        rng(seed,stage+7).standard_normal(out=rows[WARM-t:])
        for j in range(len(NAMES)):
            z,b,path=carry(t,s,rows,j,False,True)
            times[i,j]=b
            w[i,j]=path[[WARM-t-1,-1],0]
            if check:
                if j==0:
                    ordinary=variant(s,t,rows)[0][1:]
                    assert np.array_equal(path,ordinary)
                    leave=np.flatnonzero((path[:-1,0,A]<0)&(path[1:,0,A]>=0))+1
                elif j in (2,3,4,5,6,7,8,9) and len(leave) and t+leave[0]+1<times[i,0,3]:
                    k=leave[0]
                    entry=np.flatnonzero(ordinary[:k,0,A]>=0)
                    before=entry[-1]+1 if len(entry) else 0
                    if j in (2,5,9):
                        expected=ordinary[before,1,D]*.9**(k-before)
                        np.testing.assert_allclose(expected,path[k,1,D],atol=1e-14)
                    if j==5:
                        np.testing.assert_allclose(path[k,0,D]-ordinary[k,0,D],prepay(ordinary,before,k,t),atol=1e-13)
    return dict(seed=seed,clock=times,w=w)


def prepay(path,begin,k,t):
    from record import eta
    step=t+k+1
    j=np.arange(64)
    dm=path[k,1,D]-.9**(k-begin)*path[begin,1,D]
    rate=eta(step+j)
    den=np.sqrt(path[k,2,D]*.999**(j+1)/(1-.999**(step+j+1)))+1e-8
    decay=np.cumprod((1-.001*rate)[::-1])[::-1]
    return np.sum(-2*rate*.9**(j+1)*dm/den*np.r_[decay[1:],1.])


def execute(action,lo,end,root=ROOT):
    tic=time.process_time()
    dll()
    table()
    data=load(root/'screen.npz')
    keys=np.flatnonzero(data['take'])[lo:end]
    tasks=[(int(data['seed'][i]),int(data['p'][i]),int(data['stop'][i]),data['z'][i],action) for i in keys]
    out=[]
    for i in range(0,len(keys),8):
        out.extend(parallel(run,tasks[i:i+8]))
        if len(out)%32==0 or len(out)==len(keys):
            print(action,lo+len(out),'CPU',round(time.process_time()-tic,3),flush=True)
    return combine(out)


if __name__=='__main__':
    action,lo,end=sys.argv[1:4]
    pilot='--pilot' in sys.argv
    d=execute(action,int(lo),int(end),WORK if pilot else ROOT)
    save(WORK/(action+lo+'.npz'),d)
    if pilot:
        print(d['clock'].mean((0,1)).round(4))
        if 'w' in d:
            print('warm and late rates',((d['w'][...,A]<0)&(d['w'][...,D]>0)).mean((0,1)))
