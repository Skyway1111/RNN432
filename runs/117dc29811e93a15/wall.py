"""Observed warm arithmetic throughput versus the exact denominator threshold."""
import time
import sys
import numpy as np
from panel import D,P4,hits,solve
from claims import cohort

def run():
    rng=np.random.default_rng(5589500)
    x=rng.standard_normal((4,2**18))
    b=np.load(D/'bounds.npy').reshape(40,2,-1)
    assert (b[:32,:,0]==4).all()
    out=[]
    for d,i,j,w in cohort():
        if d!=4: continue
        methods=[lambda:solve(w,4,P4,16),lambda:solve(w,4,P4,22),lambda:hits(w,x)]
        for f in methods:f()
        times=np.empty((11,3))
        for k in range(len(times)):
            for r in rng.permutation(3):
                t=time.perf_counter()
                methods[r]()
                times[k,r]=time.perf_counter()-t
        out.append(times)
    out=np.asarray(out)
    np.save(D/'.tmp'/'wall.npy',out)
    report(out)

def report(out=None):
    if out is None:out=np.load(D/'wall.npy')
    b=np.load(D/'bounds.npy').reshape(40,2,-1)[:32]
    t=np.median(out,axis=1)
    print('warm 32 fresh d4, seconds median of per-model medians, K16, K22, 262144 prepaid hits',np.median(t,axis=0))
    print('allowance from solver median over bank median, or slowest solver over fastest bank among 11 rounds')
    for s,k in enumerate((16,22)):
        a=np.ceil((2**18)*t[:,s]/t[:,2])
        u=np.ceil((2**18)*out[:,:,s].max(1)/out[:,:,2].min(1))
        m=b[:,s,9]
        print(k,'strict at median-ratio price',int((a<=m).sum()),'median N',np.median(a),
              'threshold margin min/median',np.min(m/a),np.median(m/a),
              'stress strict',int((u<=m).sum()),'stress max N',np.max(u))

if __name__=='__main__':
    if len(sys.argv)>1: report()
    else:run()
