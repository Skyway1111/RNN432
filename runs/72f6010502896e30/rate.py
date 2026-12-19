"""Independent FP64 references and actual fresh Monte Carlo competitors."""
from time import process_time
import sys
import observe
from study import *

NREF=1<<22
RERATE=1<<21
REPEAT=32

def inputs(g,dev):
    a=load(OUT/f'forecast{g}.npz')
    w=panel(g,dev)[:len(a['W'])]
    np.testing.assert_array_equal(a['W'],[sha(v) for v in w])
    return w,a

def rate(g,dev):
    t=process_time()
    w,a=inputs(g,dev)
    n=(1<<16) if dev else NREF
    root=2400450 if dev else 2413000
    result=np.array([observe.truth(v,[root,g,i],n) for i,v in enumerate(w)])
    assert result.shape==(len(w),2)
    print('reference',g,n,sha(result),round(process_time()-t,2),flush=True)
    save(OUT/f'obs{g}.npz',hits=result,n=n,W=a['W'])

def repeat(g,dev):
    t=process_time()
    w,a=inputs(g,dev)
    z=load(OUT/f'time{g}.npz')
    n=(1<<16) if dev else RERATE
    root=2400460 if dev else 2414000
    check=np.array([observe.truth(v,[root,g,i],n,True) for i,v in enumerate(w[:REPEAT])])
    # Empirical samples at the measured warm sweep budget and at full dense price.
    rows=z['matched'][:,:,0,:]
    empirical=np.empty((len(w),9,3),np.int64)
    active=np.empty(len(w))
    for i,v in enumerate(w):
        empirical[i,:,:2]=observe.empirical(v,[root+1,g,i],rows[i],)
        state=rng(root+2,g,i).bit_generator.random_raw((4,8))
        for k,b in enumerate(CAPS):
            draws=int(b)//2880
            u=16*((draws+15)//16)
            empirical[i,k,2]=speed(v.ctypes.data,None,u,state.ctypes.data,0,8)
        xx=rng(root+3,g,i).standard_normal((10,32768))
        active[i]=classify(v,xx)[3].mean()
    out=dict(recheck=check,n=n,empirical=empirical,active=active)
    save(OUT/f'rep{g}.npz',**out)
    print('replication',g,n,digest(**out),round(process_time()-t,2),flush=True)

if __name__=='__main__':
    for g in map(int,sys.argv[3:]):
        (rate if sys.argv[2]=='rate' else repeat)(g,sys.argv[1]=='dev')
