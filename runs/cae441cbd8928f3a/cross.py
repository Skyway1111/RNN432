"""Separate the data seed from the initial weights in the two most contrasting witnesses."""
from common import H,ORDERS,ROOT,np,pool,run,start
from design import ROW
from full import FULL


def main():
    seeds=[5591000,5591062]
    names=['502341','453102','150342','043125']
    indices=np.array([ROW[tuple(map(int,j))] for j in names])
    rows=[]
    for poolseed in seeds:
        x=pool(poolseed,horizon=FULL)
        for init in seeds:
            state=start(init)
            runout=run(state,x,ORDERS[indices],horizon=FULL)[0][:,1]
            assert runout[:,5].min()>0
            print('pool',poolseed,'init',init,'orders',*names,'T',runout[:,1].astype(int),flush=True)
            rows.append(runout)
            if init==poolseed:
                times=np.load(ROOT/'tmp'/f'full{init}.npz')['times']
                np.testing.assert_array_equal(runout[:,:2],times[indices])
                if init==seeds[0]:
                    missed=np.flatnonzero(times[:,1]>FULL)
                    misses=run(state,x,ORDERS[missed],horizon=FULL)[0][:,1]
                    np.testing.assert_array_equal(misses[:,:2],times[missed])
                    assert misses[:,5].min()>0
        del x
    print('miss counts',len(misses),'peak range',misses[:,2].min(),misses[:,2].max(),
          'sign barrier at end',sum(misses[:,9]==FULL))
    np.savez_compressed(ROOT/'tmp'/'cross.npz',rows=rows,misses=misses,indices=indices)


if __name__=='__main__':
    main()
