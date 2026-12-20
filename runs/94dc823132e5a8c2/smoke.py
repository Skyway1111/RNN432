"""Independent developer-only checks before opening new learner trials."""
import sys
from time import process_time
from trial import *
from verify import cecheck,inequalities,derivative_check

def tiny():
    x=rng(5498300).standard_normal((256,9))
    w=np.stack([zoo.flat(zoo.initialize(5498310+i)) for i in range(4)])
    w[0]=0
    w[1,1:272]=0
    w[2,272:288]=w[2,288:304]
    y,p=scores(w,x)
    z=np.array([inequalities(v,x) for v in w])
    print('dead, one unit, tied, random independent inequality',np.max(abs(y[:,:3]-z),axis=0))
    np.testing.assert_allclose(y[:,:3],z,atol=1.e-11)
    print('derivative check',derivative_check(w[3],rng(5498330).standard_normal((1024,10))))

def timed():
    import ctypes as C
    native=C.CDLL(str(CACHE/'trainer.so')).train
    native.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
    native.restype=None
    s=np.zeros((3,432),dtype=np.float32)
    s[0]=zoo.flat(zoo.initialize(5498000))
    gen=rng(5498200)
    for t in range(0,32768,256):
        x=gen.standard_normal((256,10,1024),dtype=np.float32)
        native(s.ctypes.data,t,256,x.ctypes.data,0,0,None,None,None)
    store(CACHE/"developer.npz",s=s)
    s=s.astype(float)
    t=32768; i=7000
    tic=process_time()
    f=forecast(i,t,s,0)
    print('prior',process_time()-tic)
    print('derivative',derivative_check(s[0]+f['delta'],stream(i,t,1).standard_normal((2048,10))))
    seq=stream(i,t,3).standard_normal((65,1024,10),dtype=np.float32).astype(float)
    xc=stream(i,t,6).standard_normal((2048,10))
    tic=process_time()
    path,d=traces(i,s,t,seq,f,0)
    print('real steps',process_time()-tic)
    chk=cecheck(s,d['after'],d['grad'],d['allarms'],t,seq[0],xc,MATCHED)
    print('independent match',chk)
    assert max(chk)<1.e-9
    x=stream(i,t,4).standard_normal((4096,9))
    tic=process_time()
    a=np.stack([scores(w,x)[0] for w in path])
    print('score',process_time()-tic)
    tic=process_time()
    alt=np.stack([inequalities(w,x) for w in path[0]])
    print('alternative',process_time()-tic,abs(alt-a[0,:,:3]).max(0))
    np.testing.assert_allclose(alt,a[0,:,:3],atol=1.e-10)
    tic=process_time()
    full=measure(i,s,f,CONFIG['main'])
    np.testing.assert_array_equal(full['trajectory'],a)
    print('full including scoring',process_time()-tic)

if __name__=='__main__':
    tiny()
    if 'timed' in sys.argv: timed()
