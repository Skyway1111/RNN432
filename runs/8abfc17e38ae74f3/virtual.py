"""No target data. Simulate the task cheaply using 1/8 of the batch size from initialization."""
import sys, time
import numpy as np
from az import learner
from train import load, rng, R, STEP, END, WORK

def from_start(w0,i):
    g=rng(5674000+i)
    state=np.zeros((3,432),'f4')
    state[0]=w0
    out=[state.copy()]
    for t in range(0,END,STEP):
        learner.advance(state,t,g.standard_normal((STEP,10,128),dtype=np.float32))
        out.append(state.copy())
    return np.asarray(out)

def main(a,b):
    for i in range(a,b):
        tic=time.process_time()
        w=learner.initial(5670000+i)[0]
        h=from_start(w,i)
        assert np.isfinite(h).all()
        np.save(WORK/f'v{i:03d}.npy',h)
        print('B128',i,'cpu %.4f'%(time.process_time()-tic))
if __name__=='__main__':
    main(*map(int,sys.argv[1:]))
