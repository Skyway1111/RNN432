"""Acquire ordinary prefixes. Restore the identical PCG state on all three continuations."""
import sys, json, time
import numpy as np
from az import learner
from train import rng, WORK, STEP, END, R
from tick import call

CUT=16384
DEV=np.arange(500,524)
HELD=np.arange(144)

def acquire(i, stage, k=-1):
    g=rng(5671000+i)
    first=np.zeros(256,'i4')
    if stage=='prefix':
        t0,t1=0,CUT
        state=learner.initial(5670000+i)
    else:
        t0,t1=CUT,END
        with np.load(WORK/f'prefix{i:03d}.npz') as pre:
            g.bit_generator.state=json.loads(str(pre['pcg']))
            state=pre['h'][-1].copy()
            first[:]=pre['first']
    start=state.copy()
    h=[start]
    stats=[]
    floor2=state[2,16+k] if k>=0 else 0.
    for t in range(t0,t1,STEP):
        x=g.standard_normal((STEP,10,1024),dtype=np.float32)
        stats.append(call(state,t,x,first,k,floor2))
        h.append(state.copy())
    assert np.isfinite(h).all()
    np.savez(WORK/f'{stage}{i:03d}.npz',h=h,stats=stats,first=first,k=k,pcg=json.dumps(g.bit_generator.state))

def main(stage,start,stop):
    if stage=='branch':
        targets=np.load(WORK/'lock.npz')['selected']
    for j in range(start,stop):
        tic=time.process_time()
        if stage=='branch':
            i,k,m=map(int,targets[j])
            acquire(i,'floor',k)
            acquire(i,'sham',m)
        else:
            i=j
            acquire(i,stage)
        print(stage,j,i,'cpu %.4f'%(time.process_time()-tic))

if __name__=='__main__':
    main(sys.argv[1],*map(int,sys.argv[2:]))
