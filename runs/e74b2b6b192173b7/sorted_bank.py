"""A bank may be sorted and prelabelled without consulting W. Price both."""
from cases import *
from price import read
from audit import pin,make_bank,params,sampled,infer,exact,write_raw
import time
import sys

ordered = ct.CDLL(str(TMP/"sorted.so")).ordered
ordered.argtypes = P,P,I,I,P,P
ordered.restype = ct.c_long


def arrange(a):
    den = np.abs(a[0].astype(float))
    ratio = np.divide(a[1],den,out=np.copysign(np.full(len(den),np.inf),a[1]),where=den>0)
    return np.ascontiguousarray(a[:,np.lexsort((ratio,a[0]>0))])


def packed(w,a,k,record=None):
    counts = np.empty(3,np.int32)
    ns = ordered(w.ctypes.data,a.ctypes.data,a.shape[1],k,None if record is None else record.ctypes.data,counts.ctypes.data)
    return ns,counts


def run(quick=False,rep=False):
    avoid = -1
    if rep:
        with read("sorted0.npz") as z: avoid=int(z["core"])
    core,_ = pin(avoid)
    params()
    g = rng(5419668 if quick else 5419669+int(rep))
    s = g.bit_generator.random_raw(32)
    ws = models()
    a = make_bank(4096 if quick else 32768,ws[0],s)
    z = arrange(a)
    np.testing.assert_array_equal(np.sort(z.view("u4"),axis=1),np.sort(a.view("u4"),axis=1))
    bad = np.zeros(3,int)
    for w in ws:
        y = np.empty(z.shape[1],"f")
        _,c = packed(w,z,4,y)
        assert int(np.sum(y==z[10]))==c[0] and c[1]<=33
        old = infer(w,z)[0]
        ref = exact(w,z)
        bad += [(y!=ref).sum(),(old!=ref).sum(),(y!=old).sum()]
    print("ordered-FP64 native-FP64 ordered-native drift",bad,"out of",len(ws)*z.shape[1])
    assert bad.max()<len(ws)*z.shape[1]*.0001
    sizes = [256,4096,65536] if quick else [256,320,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576]
    data = []
    for n in sizes:
        x = make_bank(n,ws[0],s)
        sorting = []
        for _ in range(3 if quick else 7):
            start = time.perf_counter_ns()
            z = arrange(x)
            sorting.append(time.perf_counter_ns()-start)
        direct = sampled(x,n,"bank")
        def stage(weights):
            out = np.empty((len(weights),5))
            for i,w in enumerate(weights):
                for j in g.permutation(3):
                    if j:
                        out[i,j],counts = packed(w,z,4*j)
                        out[i,3:] = counts[1:]
                    else: out[i,j] = direct.run(w,s)[0]
            return out
        pilot = stage(g.normal(size=(11,432))*.2)
        k = 1+np.argmin(np.median(pilot[:,1:3],axis=0))
        t = stage(ws[g.permutation(36)[:6 if quick else 36]])
        med = np.median(t,axis=0)
        excess = np.median(sorting)/(med[0]-med[k]) if med[0]>med[k] else -1
        data.append((pilot,t,k,sorting))
        print(n,"tile",k*4,"ns/row",(med[:3]/n).round(3),"direct/ordered",round(med[0]/med[k],4),
              "sort models",round(excess,2),"fallback updates",med[3:],flush=True)
    if not quick:
        p,t,k,sort = zip(*data)
        write_raw(D/f"sorted{int(rep)}.npz",pilot=p,t=t,pick=k,sort=sort,core=core,sizes=sizes,bad=bad)


if __name__=="__main__":
    run("--quick" in sys.argv,"--repeat" in sys.argv)
