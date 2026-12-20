import ctypes
import sys, time
import numpy as np
from az import learner
from az.native import F32, INT, I32, kernel
from train import name,load,rng,WORK,STEP,END,R

def call(state,t,x,first,k=-1,floor2=0.):
    assert x.shape[1:] == (10,1024) and state.shape == (3,432)
    advance=kernel(learner.__file__,"rnn432_advance",(F32,INT,INT,INT,F32),
                   "-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-strict-aliasing")
    fn=kernel(__file__,"trace",(ctypes.c_void_p,F32,INT,INT,F32,INT,I32,F32,INT,ctypes.c_float),
              "-march=native","-mprefer-vector-width=512","-fno-math-errno","-ffp-contract=off")
    data=np.zeros((7,256),np.float32)
    fn(advance,state,t,len(x),x,1024,first,data,k,floor2)
    return data

def smoke():
    g=rng(5671000+500)
    h=load(500)
    for t in (0,8192,16384,END-STEP):
        for _ in range((t-(0 if t==0 else prev))//STEP):
            g.standard_normal((STEP,10,1024),dtype=np.float32)
        x=g.standard_normal((STEP,10,1024),dtype=np.float32)
        prev=t+STEP
        q=h[t//STEP].copy()
        first=np.zeros(256,'i4')
        stats=call(q,t,x,first)
        diff=np.max(abs(q-h[prev//STEP]))
        print('held dev state delta',t,diff,first.max(),stats[:,67])
        np.testing.assert_array_equal(q,h[prev//STEP])
        q=h[t//STEP].copy()
        call(q,t,x,first,67,0.)
        np.testing.assert_array_equal(q,h[prev//STEP])
    print('zero floor and untreated identical')
    t=16384
    ref=h[t//STEP].copy()
    state=ref.copy()
    call(state,t,x,first,67,1.)
    for batch in x:
        old=float(ref[0,83])
        learner.advance(ref,t,batch[None])
        lr=np.float32(.01*.01**(2*t/1048576.))
        a=np.float32(1-.001*lr)
        eta=np.float32(lr/(1.-.9**(t+1)))
        scale=np.float32(1./np.sqrt(1.-.999**(t+1)))
        ref[0,83]=np.float32(a*np.float32(old)-eta*ref[1,83]/(scale+np.float32(1e-8)))
        t+=1
    print("floor delta",np.max(abs(ref-state)))
    np.testing.assert_array_equal(ref,state)
    print("smoke ok")

if __name__=='__main__':
    smoke()
