"""Independent suffix: fixed target and fixed floor throughout, early half, or late half."""
import sys,time
import numpy as np
from az import learner
from train import rng, WORK, STEP, END, R
from collect import CUT
from tick import call

MID=(CUT+END)//2
ARMS=('normal','floor','sham','early','late')

def repeat(i,k,m):
    with np.load(WORK/f'prefix{i:03d}.npz') as z:
        prefix=z['h'][-1]
    g=rng(5672000+i)
    normal,floor,sham=[prefix.copy() for _ in range(3)]
    unused=np.zeros(256,'i4')
    for t in range(CUT,END,STEP):
        if t==MID:
            mid=np.stack([normal,floor,sham])
            early,late=floor.copy(),normal.copy()
        x=g.standard_normal((STEP,10,1024),dtype=np.float32)
        learner.advance(normal,t,x)
        call(floor,t,x,unused,k,prefix[2,16+k])
        call(sham,t,x,unused,m,prefix[2,16+m])
        if t>=MID:
            learner.advance(early,t,x)
            call(late,t,x,unused,k,prefix[2,16+k])
    end=np.stack([normal,floor,sham,early,late])
    assert np.isfinite(end).all()
    np.savez(WORK/f'rep{i:03d}.npz',mid=mid,end=end,k=k,m=m)

if __name__=='__main__':
    start,stop=map(int,sys.argv[1:])
    targets=np.load(WORK/'lock.npz')['selected']
    for j in range(start,stop):
        tt=time.process_time()
        i,k,m=map(int,targets[j])
        repeat(i,k,m)
        print('independent',j,i,'cpu %.3f'%(time.process_time()-tt))
