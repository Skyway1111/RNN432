"""Independent correction panel. Reversing the original cycle yielded another shift."""
import sys
from common import H, ORDERS, ROOT, np, pool, process_time, reps, run, select, start
from design import LATIN, ROW, digest

DOZEN=np.array(sorted(set(LATIN)|{ROW[tuple(-p%6)] for p in ORDERS[LATIN]}))
assert len(DOZEN)==12 and len(set(LATIN))==6 and len(set(DOZEN))==12


def tiny(forecast,first=5591500,n=128):
    order=ORDERS[DOZEN]
    rows=[]
    clocks=[]
    for seed in range(first,first+n):
        state=start(seed)
        tic=process_time()
        x=reps(pairs=4) if forecast else pool(seed)
        out,_,_,_,work,cpu=run(state,x,order,mode=int(forecast),stride=32)
        choice=select(out[:,1])
        clocks.append([process_time()-tic,work,cpu])
        rows.append(out[:,1])
    z=np.array(rows)
    print('tiny',first,n,forecast,digest(z),'min slack',z[...,5].min(),flush=True)
    np.savez_compressed(ROOT/'tmp'/f'dozen{first}-{forecast}.npz',obs=z,clocks=clocks)


if __name__=='__main__':
    import median
    median.ORD=ORDERS[DOZEN]
    if sys.argv[1]=='smoke':
        print('distinct orders',median.ORD.tolist())
        tiny(True,5590000,2)
        tiny(False,5590000,2)
        median.smoke()
    else:
        predict=sys.argv[1]=='plan'
        tiny(predict)
        median.collect(5592400,64,predict)
