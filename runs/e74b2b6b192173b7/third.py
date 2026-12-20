"""Price a third-step gate table as an independent FP32 baseline challenge."""
import sys
from cases import *
from audit import pin,params,sampled,make_bank,write_raw,infer,exact

fold = ct.CDLL(str(TMP/"third.so")).folded
fold.argtypes = P,P,I,I,P,P,P
fold.restype = ct.c_long


def invoke(w,a,n,tile,s,record=None):
    count = ct.c_int()
    t = fold(w.ctypes.data,None if a is None else a.ctypes.data,n,tile,s.ctypes.data,
             None if record is None else record.ctypes.data,ct.byref(count))
    return t,count.value


def challenge(quick=False):
    core,_ = pin()
    params()
    g = rng(5419601 if quick else 5419602)
    s = g.bit_generator.random_raw(32)
    ws = models()
    n = 512 if quick else 8192
    zz = ws[:1].copy()
    zz[0,:6] = 0
    before = s.copy()
    z = make_bank(n,ws[0],s)
    y = np.empty(n,"f")
    bad = np.zeros(3,int)
    for w in np.vstack([ws,zz,np.zeros(432)]):
        for k in [4,8]:
            _,count = invoke(w,z,n,k,s,y)
            assert (y==z[10]).sum()==count
            if n<=512:
                cp = before.copy()
                assert invoke(w,None,n,k,cp)[1]==count and np.array_equal(cp,s)
        a = infer(w,z)[0]
        ref = exact(w,z)
        bad += [(y!=ref).sum(),(a!=ref).sum(),(y!=a).sum()]
    print("fold-FP64 original-FP64 fold-original decisions changed",bad,"of",n*(len(ws)+2))
    assert bad.max()<n*(len(ws)+2)*.0001
    sizes = ([256,4096,65536] if quick else [256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288])
    ratios = []
    for n in sizes:
        x = make_bank(n,ws[0],s)
        direct = [sampled(x,n,j) for j in ["bank","fresh"]]
        def stage(weights,reps):
            out = np.empty((reps,2,3))
            for i,w in enumerate(weights[:reps]):
                for j in g.permutation(6):
                    f,k = divmod(j,3)
                    out[i,f,k] = (invoke(w,None if f else x,n,k*4,s)[0] if k else direct[f].run(w,s)[0])
            return out
        pilot = stage(g.normal(size=(9,432))*.2,9)
        pick = np.argmin(np.median(pilot[:,:,1:],0),1)+1
        record = stage(ws[g.permutation(len(ws))],6 if quick else 36)
        med = np.median(record,0)
        score = med[:,0]/med[np.arange(2),pick]
        ratios.append(score)
        print("third",n,"ns/row",np.round(med/n,3).tolist(),"tile",pick*4,"speedup",score.round(4),flush=True)
        if not quick:
            write_raw(D/f"fold{n}.npz",core=core,pilot=pilot,pick=pick,t=record)
    print("fold speedup range bank,fresh",np.min(ratios,axis=0),np.max(ratios,axis=0))


if __name__=="__main__":
    challenge("--quick" in sys.argv)
