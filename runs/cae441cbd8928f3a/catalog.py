"""Separate changing the set of examples from changing their order."""
import itertools
import sys

from common import B, H, K, L, ORDERS, ROOT, np, pool, process_time, reps, run, start
from design import digest, features

CASES = {'matched':(5593000,12,12), 'choose':(5593100,4,8)}


def sets(kind):
    if kind=='matched':
        masks=np.array(list(itertools.product((0,K),repeat=K)))
        return (np.arange(K)+masks).astype(np.int32)
    return np.array(list(itertools.combinations(range(8),K)),np.int32)


def mirror(x, blocks):
    half=blocks//2
    data=x.reshape(blocks,-1,2)
    data[half:] = -data[:half,:,::-1]
    assert np.array_equal(data[half:,:,0]-data[half:,:,1],data[:half,:,0]-data[:half,:,1])


def catalog(seed, blocks, forecast):
    if forecast:
        x=reps(blocks)
        mirror(x[:-1],blocks)
    else:
        x=pool(seed,k=blocks,horizon=H+(blocks-K)*L)
        mirror(x[:blocks*L],blocks)
    return x


def grid(kind):
    q=sets(kind)
    # One lexicographic sweep even for orders shared across different sets.
    routes=q[:,ORDERS].reshape(-1,K)
    index=np.lexsort(routes[:,::-1].T)
    return routes[index], np.argsort(index)


def collect(kind, forecast=True, development=False):
    first,n,blocks=CASES[kind]
    if development:
        first,n=5590000,1
    path=ROOT/'tmp'/f'{kind}{first}'
    routes,inverse=grid(kind)
    proposals, timings, details=[],[],[]
    if not forecast:
        ref=np.load(str(path)+'-design.npz')['times']
        print('read catalog lock',kind, digest(ref),flush=True)
    for i in range(n):
        state=start(first+i)
        t=process_time()
        x=catalog(first+i,blocks,forecast)
        if forecast:
            gap,loss,_=features(state[0],x[:-1])
            ctl=np.stack([z[sets(kind)].mean(1) for z in (gap,loss)])
        else:
            ctl=np.zeros((2,len(sets(kind))))
        out, _, _, _, work, cpu = run(state,x,routes,mode=int(forecast))
        elapsed=process_time()-t
        scores=out[inverse,1]
        times=scores[:,1].reshape(-1,len(ORDERS)).astype(np.int16)
        check=scores[:,5].argmin()
        # Verify a direct run and an explicit six-block copy against catalog traversal.
        if not forecast:
            j=times.argmin()
            order=routes[inverse[j]]
            check_data=np.concatenate([x[:blocks*L].reshape(blocks,L,B,2)[order].reshape(-1,B,2),
                                       x[blocks*L:]])
            one=run(state,check_data,ORDERS[:1])[0]
            np.testing.assert_array_equal(scores[j],one[0,1])
        proposals.append(times)
        timings.append([work,cpu,elapsed,scores[check,5],check,scores[check,6]])
        details.append(ctl)
        print(kind,'design' if forecast else 'actual',i+1,'CPU',round(cpu,3), 'slack',scores[check,5], flush=True)
    result=np.array(proposals)
    print(kind,'forecast' if forecast else 'truth',result.shape,digest(result),flush=True)
    file=str(path)+('-design' if forecast else '-truth')+'.npz'
    np.savez_compressed(file,times=result,info=timings,controls=details)


def smoke():
    for kind in CASES:
        first,_,blocks=CASES[kind]
        x=catalog(5590000,blocks,False)
        state=start(5590000)
        routes,inv=grid(kind)
        test=routes[::max(1,len(routes)//32)]
        result=run(state,x,test)[0]
        assert (result[:,1,5]>0).all()
        for r,order in zip(result,test):
            z=np.concatenate([x[:blocks*L].reshape(blocks,L,B,2)[order].reshape(-1,B,2),x[blocks*L:]])
            a=run(state,z,ORDERS[:1])[0]
            np.testing.assert_array_equal(a[0],r)
        print(kind,len(routes), 'unique',len(set(map(tuple,routes))), 'explicit copies',len(test))
        collect(kind,True,True)


if __name__=='__main__':
    if sys.argv[1]=='smoke':
        smoke()
    else:
        for kind in sys.argv[2:]:
            collect(kind,sys.argv[1]=='propose')
