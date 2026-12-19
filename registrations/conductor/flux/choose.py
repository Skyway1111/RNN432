import numpy as np
from az.native import kernel,INT,F64,I32
def choose(w,x):
    assert x.shape[1]==10 and len(x)%32==0 and w.shape[-1]==432
    n=len(x)
    out=np.empty((*w.shape[:-1],n),np.int32)
    run=kernel(__file__,'choices',(INT,INT,F64,F64,I32),'-march=native','-fopenmp-simd','-mprefer-vector-width=512')
    run(w.size//432,n,np.ascontiguousarray(w,dtype=float),np.ascontiguousarray(x.T,dtype=float),out)
    return out
if __name__=='__main__':
    from trial import *
    w=np.stack([field.pack(model.load(k)) for k in model.NAMES]+[initial(865000,a)[0] for a in (1024,4096,16384)])
    x=np.random.default_rng(883523).normal(size=(8192,10))
    y=choose(w,x)
    for i,a in enumerate(w):
        np.testing.assert_array_equal(y[i],classify(field.unpack(a,16,10),x))
    tic=time.process_time()
    w=np.tile(w,(48,1))
    choose(w,x)
    print('all matched. CPU s',time.process_time()-tic)
