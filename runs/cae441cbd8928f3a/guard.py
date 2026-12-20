"""Resolve any inconclusive floating bound by a complete scan of that order."""
import sys
from common import H, K, ORDERS, ROOT, SPAN, Y, np, run, score, start


def resolve(state, x, routes, obs, horizon):
    from az.tiny import unpack
    from experiments.tiny_sectors import measure
    worst = np.inf
    records=[]
    for j in np.flatnonzero(obs[:,5]<=0):
        replay,_,_,trace,*_=run(state,x,routes[j:j+1],horizon=horizon,trace=True)
        np.testing.assert_array_equal(replay[0,1],obs[j])
        passed = trace[:,10]>=Y
        for i in range(0,len(trace),16384):
            batch=trace[i:i+16384]
            bound=score(batch[:,:10])
            np.testing.assert_array_equal(bound[:,0],batch[:,10])
            slack=abs(bound[:,0]-Y)-bound[:,1]
            for k in np.flatnonzero(slack<=0):
                w=batch[k,:10]
                exact=measure(unpack(w))[1]
                slack[k]=abs(exact-Y)-1.e-10
                assert slack[k]>0
                passed[i+k]=exact>=Y
                records.append([j,i+k,bound[k,0],bound[k,1],exact,*w])
            worst=min(worst,slack.min())
        end=np.lib.stride_tricks.sliding_window_view(passed,SPAN).all(-1)
        certified=(passed.argmax() if passed.any() else horizon+1,
                   end.argmax()+SPAN-1 if end.any() else horizon+1)
        np.testing.assert_array_equal(obs[j,:2],certified)
    print('resolved',len(records),'comparisons in',sum(obs[:,5]<=0),'orders, slack',worst,flush=True)
    return np.array(records), worst


def catalog_check(kind, index):
    from catalog import CASES,catalog,grid
    first,_,blocks=CASES[kind]
    seed=first+index
    w=start(seed)
    x=catalog(seed,blocks,False)
    routes,inverse=grid(kind)
    all_obs=run(w,x,routes)[0][:,1]
    obs=all_obs[inverse]
    records,worst=resolve(w,x,routes,all_obs,H)
    assert len(records)
    new=min(worst,obs[obs[:,5]>0,5].min())
    print('rerun catalog seed',seed,'guarded minimum',new,flush=True)
    np.savez_compressed(ROOT/'tmp'/f'guard{seed}.npz',records=records,minimum=new,times=obs[:,1].astype(np.int16))


if __name__=='__main__':
    catalog_check(sys.argv[1],int(sys.argv[2]))
