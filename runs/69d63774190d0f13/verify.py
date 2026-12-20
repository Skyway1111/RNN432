"""CPU replay of retained endpoint choices, counterfactual coordinates and forecast arithmetic."""
from time import monotonic
from predict import forecast
from measure import panel,evaluate,METRICS
from recount import direct,logits,gauge
from report import load
from spec import *

def arrays(name):
    with np.load(HERE/f'{name}.npz') as z:
        return dict(z)

def check(z,keys,which,t,names=None):
    tic=monotonic()
    names=list(z['arms']) if names is None else names
    assert list(z['metrics'])==list(METRICS)
    ix=[names.index(k) for k in which]
    assert len(keys)==len(z['ids'])==len(z['end'])
    score=z['val'] if t is None else z['val'][:,t]
    q=score[:,ix]
    assert q.shape[:2]==z['end'].shape[:2]
    relative=0
    for i,(w,key) in enumerate(zip(z['end'],keys)):
        x=panel(key)
        got=evaluate(w,x,8192)
        np.testing.assert_allclose(got,q[i],rtol=1e-8,atol=1e-8)
        if i%16==0:
            base=logits(w[0],x).argmax(1)[:8192]
            for k,row in enumerate(w):
                a=logits(row,x)
                ref=direct(x,a,8192,base,row)
                np.testing.assert_allclose(ref,q[i,k],rtol=1e-8,atol=1e-8)
                relative=max(relative,np.max(abs(ref-q[i,k])/(1+abs(ref))))
    print('endpoint replay',which,'n',len(keys),'max scaled independent discrepancy',relative,'elapsed',monotonic()-tic)

def main():
    p=load(131072,0)
    for rep in range(2):
        a=load(131072,rep)
        np.testing.assert_array_equal(a['ids'],START+np.arange(N))
        np.testing.assert_array_equal(a['s'][:,0,0],p['s'][:,0,0])
        np.testing.assert_array_equal(a['high'],a['peak'][:,0,0]>=100)
        check(a,START+3000+1000*rep+np.arange(N),['N','K','P','B','F'],-1)
        z=arrays(f'failure{rep}')
        assert np.isfinite(z['val']).all()
        np.testing.assert_array_equal(z['val'][:,:,0],z['val'][:,:,list(z['names']).index('zero')])
    for age in (65536,131072):
        a=load(age,0)
        np.testing.assert_allclose(a['pred'],forecast(a['x'],age),rtol=1e-11,atol=1e-11)
        np.testing.assert_array_equal(address(a['state'][:,0].astype(float))[0],a['j'])
        assert a['zeros'].sum()==0 and a['err'][...,:2].max()<1e-6
        if age==131072:
            assert digest(a['stats'],a['x'],a['pred'])=='405e00c0060b84047771a108ed59747cc23b50cf2ad8464aa29e14049fa7f1b2'
    z=arrays('transition0')
    h=z['response'][:,0]
    actual=np.divide(z['d'],h,out=np.zeros_like(h),where=h>0).clip(0,.35)
    np.testing.assert_array_equal(actual.astype('f'),z['dose'][:,3])
    check(z,5475600+np.arange(len(h)),['N','H10','root','rotate'],0)
    x=arrays('coupling0')
    u=np.divide(.1*x['d'],x['gap'],out=np.full_like(x['d'],.1),where=x['gap']>1).clip(0,.3)
    np.testing.assert_array_equal(u.astype('f'),x['dose'][:,12])
    w=x['end']
    diff=w[:,2]-w[:,0]
    diff[np.arange(N),416+x['j']]=0
    assert np.count_nonzero(diff)==0
    check(x,[[5477760,i] for i in range(N)],['N','H10','scalar','hidden','adaptive'],None)
    if (HERE/'late.npz').exists():
        z=arrays('late')
        check(z,[[5477779,i] for i in range(len(z['ids']))],['N','K'],None)
    print('all retained endpoint and forecast checks passed')

if __name__=='__main__':main()
