"""Finish censored orders at the full ARC schedule length without changing the batches."""
import sys
from common import H, K, L, ORDERS, ROOT, np, order_string, pool, process_time, run, start
from design import FIRST

FULL=2**20


def full(seed, horizon=FULL, limit=720):
    tic=process_time()
    early=np.load(ROOT/'tmp'/f'proof{FIRST}_{H}.npz')
    first=early['counts'][seed-FIRST,:,:2].astype(np.int32)
    need=np.flatnonzero(first[:,1]>H)[:limit]
    s=start(seed)
    x=pool(seed,horizon=horizon)
    np.testing.assert_array_equal(x[:H],pool(seed))
    stages=[]
    workdir=ROOT/'tmp'/f'stages{seed}_{horizon}'
    workdir.mkdir(exist_ok=True)
    for j in range(0,len(need),48):
        ix=need[j:j+48]
        path=workdir/f'{j}.npz'
        if not path.exists():
            obs,_,_,_,work,elapsed=run(s,x,ORDERS[ix],horizon=horizon)
            out=obs[:,1]
            guard=out[:,5].min()
            if guard<=0:
                from guard import resolve
                records,worst=resolve(s,x,ORDERS[ix],out,horizon)
                guard=min(worst,np.min(out[out[:,5]>0,5],initial=1.))
                np.savez_compressed(ROOT/'tmp'/f'guardFull{seed}_{j}.npz',records=records)
            np.savez(path,indices=ix,times=out[:,:2],stats=[len(ix),work,elapsed,guard])
        with np.load(path) as part:
            np.testing.assert_array_equal(part['indices'],ix)
            first[ix]=part['times'].astype(np.int32)
            stages.append(part['stats'])
        out=first[ix]
        print('full',seed,j+len(ix),'CPU',round(process_time()-tic,3),'min slack',stages[-1][-1],flush=True)
    if limit<720:
        return
    successful=np.flatnonzero(first[:,1]<=horizon)
    if len(successful):
        j=successful[first[successful,1].argmax()]
        print('latest finite',seed,'order',order_string(j),'T',first[j,1])
        # Re-evaluate this single witness beginning at t=0.
        val=run(s,x,ORDERS[[j]],horizon=horizon)[0]
        np.testing.assert_array_equal(val[0,1,:2],first[j])
    print('complete',seed,len(successful),'of 720, extra hits',len(successful)+len(need)-720,
          'CPU',process_time()-tic,flush=True)
    np.savez_compressed(ROOT/'tmp'/f'full{seed}.npz',times=first,info=stages)


if __name__=='__main__':
    full(*map(int,sys.argv[1:]))
