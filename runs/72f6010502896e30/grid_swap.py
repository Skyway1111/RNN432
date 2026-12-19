"""Attribute differences to placement, completion and kernel on the same rank law."""
from time import process_time,perf_counter_ns
import sys
from rate import inputs
import closure
import refine
from sweep import sweep
from study import *

LEVELS=(0,3,8)
ARMS=('old_capped','old_complete','chosen_complete')

def packed(old):
    x,idx,w,size,weights,upper=old
    from scipy.special import ndtr
    z=x[np.arange(len(x)),idx[:,2]]
    scale=1./(ndtr(-z)-ndtr(-upper))
    return np.column_stack([x,idx,np.full(len(x),upper),scale,weights,size]).astype('f')

def test(g,dev):
    start=process_time()
    w,a=inputs(g,dev)
    result=np.empty((len(w),len(LEVELS),len(ARMS),3))
    audit=np.empty((min(16,len(w)),len(LEVELS),3))
    for j,k in enumerate(LEVELS):
        B=int(CAPS[k])
        grid=closure.geometry(k)
        old=refine.grid(1<<k)
        x,idx,_,_,weights,upper=old
        earlier=packed(old)
        n=len(grid)
        assert len(earlier)==n and upper<8
        sweep(unpack(w[0]),x[:1],idx[:1],upper)
        for i,v in enumerate(w):
            h0=perf_counter_ns()
            s,c,_=closure.solve(v,earlier,closure.FULL)
            h1=perf_counter_ns()
            assert c[1]==n
            result[i,j,1]=s,c[0],c[1]
            if i<len(audit):
                begin=perf_counter_ns()
                ref=sweep(unpack(v),x,idx,upper)
                gold=np.sum(weights*ref[:,:3])
                elapsed=perf_counter_ns()-begin
                audit[i,j]=gold,h1-h0,elapsed
                assert (ref[:,3]>0).all()
                if a['rank'][i,k,0]==n:
                    np.testing.assert_allclose(gold,a['model'][i,k,3,0],atol=1.e-13,rtol=0)
                assert abs(s-gold)<.001,(s,gold)
            s,c,_=closure.solve(v,earlier,B)
            result[i,j,0]=s,c[0],c[1]
            assert c[0]<=B
            y,d,_=closure.solve(v,grid,closure.FULL)
            assert d[1]==n
            result[i,j,2]=y,d[0],d[1]
            if a['sweep'][i,k,1]==n:
                assert y==a['model'][i,k,0,0]
    save(OUT/f'swap{g}.npz',results=result,audit=audit)
    print('swap',g,len(w),sha(result),'worst old layout replay',np.abs(audit[:,:,0]-result[:len(audit),:,1,0]).max(),
          round(process_time()-start,2),flush=True)

if __name__=='__main__':
    for g in map(int,sys.argv[2:]):test(g,sys.argv[1]=='dev')
