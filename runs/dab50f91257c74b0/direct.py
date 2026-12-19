"""Reference, independent numerical audit and fast elapsed-time competitors."""
import ctypes as ct
from time import perf_counter, process_time

import numpy as np

from common import CACHE, STREAM, dev

lib = ct.CDLL(str(CACHE/"direct.so"))
P = ct.c_void_p
I = ct.c_int
lib.speed.argtypes = [P,P,I,P,I,I]
lib.audit.argtypes = [P,P,I,P]
lib.gaussian.argtypes = [P,P,I]
lib.gaussian.restype = None


def classify(flat, x, out=None):
    n = x.shape[1]
    assert x.shape == (10,n) and n % 8 == 0 and x.dtype == np.float64 and x.flags.c_contiguous
    assert flat.shape == (432,) and flat.dtype == np.float64 and flat.flags.c_contiguous
    if out is None:
        out = np.empty((4,n),np.int32)
    assert out.shape == (4,n) and out.dtype == np.int32 and out.flags.c_contiguous
    lib.audit(flat.ctypes.data, x.ctypes.data, n, out.ctypes.data)
    return out


def state(rng):
    return rng.bit_generator.random_raw((4,8))


def fast(flat, x, n, s, k=8):
    assert n%16==0 and flat.shape==(432,) and s.shape==(4,8) and s.dtype==np.uint64
    assert flat.dtype in (np.float64,np.float32) and flat.flags.c_contiguous and s.flags.c_contiguous
    if x is not None:
        assert x.dtype==flat.dtype and x.flags.c_contiguous and x.size>=10*n
    return lib.speed(flat.ctypes.data, None if x is None else x.ctypes.data, n, s.ctypes.data,
                     int(flat.dtype==np.float32),k)


def independent(w, x):
    h = np.zeros((16,x.shape[1]))
    cost = np.full(x.shape[1],160)
    for t, v in enumerate(x):
        h = np.maximum(0., w.Wh@h + w.Wi[:,None]*v)
        if t:
            cost += (16 if t<9 else 10)*np.count_nonzero(h,axis=0)
    p = (w.Wo@h).argmax(axis=0)
    a,b,c = x.argsort(axis=0)[-3:]
    return np.stack([p,b,c*100+b*10+a,cost])


def gaussian(s, n):
    x = np.empty((10,n))
    lib.gaussian(s.ctypes.data, x.ctypes.data,n)
    return x


def scalar_rng(s):
    mask=(1<<64)-1
    rot=lambda x,k: ((x<<k)|(x>>(64-k)))&mask
    def next_u():
        vals=[]
        for j in range(8):
            a,b,c,d=map(int,s[:,j])
            y=(rot((a+d)&mask,23)+a)&mask
            vals.append(((y>>12)+.5)*2**-52)
            c^=a
            d^=b
            s[:,j]=[a^d, b^c, c^((b<<17)&mask), rot(d,45)]
        return np.array(vals)
    answer=[]
    for _ in range(160):
        r = np.sqrt(-2*np.log(next_u()))
        a = next_u()*2*np.pi
        answer.extend((r*np.cos(a),r*np.sin(a)))
    return np.array(answer).reshape(10,256)


def verify():
    rng=STREAM(2250002)
    s=state(rng)
    t=s.copy()
    x=gaussian(s,256)
    y=scalar_rng(t)
    np.testing.assert_array_equal(s,t)
    np.testing.assert_allclose(x,y,atol=2e-15,rtol=2e-15)
    print("scalar xoshiro256++/Box–Muller max error",abs(x-y).max())
    x=gaussian(s,2**19)
    print("Gaussian pooled mean SD kurtosis, max off-diagonal correlation",
          x.mean(),x.std(),np.mean(x**4),abs(np.corrcoef(x)-np.eye(10)).max())
    assert abs(x.mean())<.004 and abs(x.std()-1)<.004 and abs(np.mean(x**4)-3)<.03
    for i in range(6):
        w=dev(i)
        flat=w.flat()
        x=rng.standard_normal((10,32768))
        z=classify(flat,x)
        np.testing.assert_array_equal(z,independent(w,x))
        for k in (1,4,8,16):
            hits=fast(flat,x,32768,s,k)
            assert hits==np.count_nonzero(z[0]==z[1])
            t=s.copy()
            h=fast(flat,None,1024,t,k)
            y=gaussian(s,1024)
            np.testing.assert_array_equal(s,t)
            assert h==fast(flat,y,1024,s,k)
        print(i,"matched",x.shape[1],"sparse raw",z[3].mean(),z[3].std(),"f32 delta hits",
              fast(flat.astype("f"),x.astype("f"),32768,s)-hits)
    start=process_time()
    for _ in range(32):
        z=classify(flat,rng.standard_normal((10,32768)))
    print("reference seconds per 2^20 incl active counts",process_time()-start)
    print("microseconds per input speed sweep (dev only), K=1,4,8,16")
    for prec in ('d','f'):
        for fresh in [0,1]:
            for n in (512,16384,131072):
                bank=None if fresh else rng.standard_normal((10,n)).astype(prec)
                flat=w.flat().astype(prec)
                t=np.empty((7,4))
                for rep in range(len(t)):
                    for j in rng.permutation(4):
                        k=(1,4,8,16)[j]
                        loops=max(1,65536//n)
                        start=perf_counter()
                        for _ in range(loops):
                            fast(flat,bank,n,s,k)
                        t[rep,j]=(perf_counter()-start)*1e6/n/loops
                print(prec,"fresh" if fresh else "bank",n,np.median(t,0).round(4))
    print("CPU",process_time())


if __name__=="__main__":
    verify()
