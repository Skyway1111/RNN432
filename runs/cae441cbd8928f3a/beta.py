"""Cross the designed data orders with the actual optimizer's time constants."""
import sys
from common import (B, H, L, ORDERS, ROOT, SPAN, Y, F, I, c, np, pool, process_time, reps,
                    run, select, start)
from design import digest

FIRST=5591300
N=192
lib=c.CDLL(str(ROOT/'beta.so'))
lib.exchange.argtypes=[c.c_int]*5+[c.c_double,F,F,I,F]
lib.exchange.restype=None


def propose(first=FIRST,n=N):
    tic=process_time()
    picks=[]
    for seed in range(first,first+n):
        state=start(seed)
        picks.append([select(run(state,reps(),mode=m)[0][:,1])[:2] for m in (1,4,5)])
    picks=np.array(picks,np.int16)
    print('beta lock',picks.shape,digest(picks),'CPU',process_time()-tic,flush=True)
    np.save(ROOT/'tmp'/f'beta-picks{first}.npy',picks)


def measure(first=FIRST,n=N):
    picks=np.load(ROOT/'tmp'/f'beta-picks{first}.npy')
    print('read beta picks',digest(picks),flush=True)
    scores=[]
    for i in range(n):
        seed=first+i
        state,x=start(seed),pool(seed)
        orders=ORDERS[picks[i].ravel()]
        out=np.empty((5,6,12))
        lib.exchange(L,H,B,6,SPAN,Y,x,state,orders,out)
        native=run(state,x,orders)[0][:,1]
        np.testing.assert_array_equal(native,out[0])
        scores.append(out.reshape(5,3,2,12))
        if (i+1)%32==0:
            print('beta completed',i+1,'CPU',process_time(),flush=True)
    scores=np.array(scores)
    print('min slack',scores[...,5].min(), 'slow-fast',np.diff(scores[...,1],axis=3).mean(0).squeeze())
    np.savez_compressed(ROOT/'tmp'/f'beta{first}.npz',picks=picks,obs=scores)


if __name__=='__main__':
    {'plan':propose,'truth':measure}[sys.argv[1]](*map(int,sys.argv[2:]))
