"""Ordinary FP32 training with the native #2095 implementation."""
import ctypes as C
import sys
from time import monotonic,process_time
from concurrent.futures import ThreadPoolExecutor
import torch
from az import zoo
from common import *

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
native=C.CDLL(str(CACHE/'trainer.so')).train
array=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
native.argtypes=[array,C.c_int,C.c_int,array,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
native.restype=None

def initial(i):
    s=np.zeros((3,432),dtype=np.float32)
    s[0]=zoo.flat(zoo.initialize(FIRST+i))
    return s

def step(s,t,x):
    assert s.shape==(3,432) and x.shape[1:]==(10,1024)
    native(s,t,len(x),x,0,0,None,None,None)

def check():
    net=zoo.initialize(5498000)
    state=zoo.training(net)
    s=initial(8000)
    np.testing.assert_array_equal(s[0],zoo.flat(net))
    x=rng(5498200).standard_normal((5,10,1024),dtype=np.float32)
    for t,b in enumerate(x):
        step(s,t,b[None])
        a=torch.from_numpy(b.T.copy())
        zoo.update(state,a,torch.argsort(a,dim=1,stable=True)[:,-2])
        error=np.max(abs(s-zoo.snapshot(state)),axis=1)
        print('native vs stock',t+1,error)
        assert max(error)<2.e-6

def acquire(i,s,stops):
    gen=rng(5490200+i)
    states=[]
    t=0
    for end in stops:
        while t<end:
            x=gen.standard_normal((min(end-t,256),10,1024),dtype=np.float32)
            step(s,t,x)
            t+=len(x)
        assert (s[2]>=0).all() and np.isfinite(s).all()
        states.append(s.copy())
    return np.stack(states)

def panel(first,n,stops,save=True):
    start,wall=process_time(),monotonic()
    work=[(i,initial(i),stops) for i in range(first,first+n)]
    out=[]
    with ThreadPoolExecutor(2) as pool:
        for arr in pool.map(lambda args:acquire(*args),work):
            out.append(arr)
            if len(out)%4==0 or len(out)==n:
                print('trained',first,len(out),'CPU wall s',round(process_time()-start,2),round(monotonic()-wall,2))
    if save: store(CACHE/f'start{first}.npz',states=np.stack(out))
    return np.stack(out)

if __name__=='__main__':
    if sys.argv[1]=='pilot':
        check()
        panel(8000,4,[1024],False)
    elif sys.argv[1]=='pack':
        n=int(sys.argv[2])
        blocks=[load(CACHE/f'start{i}.npz')['states'] for i in range(0,n,16)]
        s=np.concatenate(blocks)
        assert s.shape==(n,2,3,432) and len(np.unique(s[:,1,0],axis=0))==n
        store(HOME/'starts.npz',ids=FIRST+np.arange(n),ages=AGES,states=s)
    elif sys.argv[1]=='audit':
        z=load(HOME/'starts.npz')
        for i in [0,len(z['ids'])-1]:
            np.testing.assert_array_equal(acquire(i,initial(i),AGES),z['states'][i])
            print('bitwise FP32 training',z['ids'][i],AGES)
    else:
        for i in range(int(sys.argv[1]),int(sys.argv[2]),16): panel(i,16,AGES)
