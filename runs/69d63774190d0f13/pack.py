"""Summaries per start, retaining unaveraged failures and weights for decisive verification."""
import sys
from arms import NAMES,SPECIAL,CORE
from measure import METRICS
from spec import *

def combine(stage,age,rep,key=None):
    data=[read(f'{stage}{i}_{age}_{rep}') for i in range(N//GROUP)]
    if key:
        return np.concatenate([x[key] for x in data])
    return {k:np.concatenate([x[k] for x in data]) for k in data[0]}

def parts(w,j):
    w=w.astype(float)
    a,_,o=split(w)
    b=o[...,:9,:].mean(-2)
    l=o[...,9,:]
    def sel(x):
        return np.take_along_axis(x,j.reshape((len(w),)+(1,)*(x.ndim-1)),-1)[...,0]
    at,old,last=map(sel,(a,b,l))
    k,s=address(w)
    return dict(a=at,old=old,last=last,s=at*(old-last),peak=s,index=k.astype('i1'))

def integrate(age,rep,save_weights=True):
    arms=NAMES if rep==0 else CORE
    data=combine('main',age,rep)
    w=data.pop('w')
    start=w[:,0,0]
    j,s=address(start.astype(float))
    z=parts(w,j)
    assert np.array_equal(z['peak'][:,0,0],s)
    assert np.array_equal(w[:,0],np.repeat(start[:,None],len(arms),1))
    z.update(arms=arms,metrics=METRICS,ids=START+np.arange(N),j=j,high=s>=100,
             val=combine('metricmain',age,rep,'val'),**data)
    if age==131072:
        bad=combine('bad',age,rep)
        np.testing.assert_array_equal(bad['w'][:,0,0],start)
        common=[(1,2),(2,4)]
        for t,u in common:
            np.testing.assert_array_equal(w[:,t,0],bad['w'][:,u,0])
            np.testing.assert_array_equal(z['probe'][:,t],bad['probe'][:,u])
        z.update(bad=combine('metricbad',age,rep,'val'),b_arms=SPECIAL,b_err=bad['err'][:,-1],
                 b_zeros=bad['zeros'][:,-1],b_dist=np.linalg.norm(
                 (bad['w']-bad['w'][:,:,:1]).astype(float),axis=-1))
    if rep==0:
        z.update(read(f'forecast{age}'))
        z['state']=np.concatenate([read(f'base{i}_{age}')['s'] for i in range(N//GROUP)])
        np.testing.assert_array_equal(z['state'][:,0],start)
    if save_weights:
        z['end']=w[:,-1,:5].copy()
    for name,t in z.items():
        if isinstance(t,np.ndarray) and not np.isfinite(t).all():
            print('NONFINITE',name,np.argwhere(~np.isfinite(t))[:20])
    dst=HERE/f'panel{age}_{rep}.npz'
    if dst.exists():
        with np.load(dst) as prev:
            assert set(prev.files)==set(z)
            for k,val in z.items():
                np.testing.assert_array_equal(prev[k],val,err_msg=k)
    else:
        np.savez_compressed(dst,**z)
    print('verified',dst.name,digest(*z.values()),dst.stat().st_size)

if __name__=='__main__':
    integrate(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[1])==131072)
