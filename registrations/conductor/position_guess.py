from position_batch import *
modes={
    'native':dict(noise=1.,order=2),
    'soft':dict(noise=1.,order=2,matched=True),
    'linear':dict(noise=1.,order=2,matched=True,signal='linear'),
    'fixed':dict(noise=1.,order=2,matched=True,stop=True),
    'simple':dict(noise=1.,order=1,matched=True,diag=True),
    'noiseless':dict(noise=0.,order=2),
}
def forecast(seeds,keys=modes):
    init=np.stack([zoo.flat(zoo.initialize(s)) for s in seeds])
    return {'init':init,**{k:predictions(seeds,modes[k]) for k in keys}}
def demo():
    start=process_time()
    seeds=range(5,7)
    f=forecast(seeds,['native','soft'])
    for k,v in f.items(): print(k,v.shape,np.max(abs(v)),process_time()-start)
    np.testing.assert_allclose(f['native'][:,0],f['soft'][:,0],atol=2e-13)
    # check covariance identity on identity map and rank-one pair
    a=t.from_numpy(f['init'])
    kw=[]
    state(a,16,10,history=kw)
    n=covariance(a,16,10,kw)
    eye=t.eye(10,dtype=a.dtype)[None]
    np.testing.assert_allclose(n,covariance(a,16,10,kw,eye),atol=1e-16)
    np.testing.assert_allclose(n/9,covariance(a,16,10,kw,eye/3+1/15),atol=1e-16)
    print('scaled covariance ok')
def run(group):
    tic=process_time()
    mult=4
    for i in range(0,len(group),mult):
        seeds=group[i:i+mult]
        path=folder/f'predict_{seeds[0]}.npz'
        if not path.exists():
            f=forecast(seeds)
            output(path,**f)
        print(*seeds,'cpu',process_time()-tic,flush=True)
    for k in ['init',*modes]:
        a=np.concatenate([np.load(folder/f'predict_{s}.npz')[k] for s in group[::4]])
        print(k,a.shape,sha256(a.tobytes()).hexdigest())
if __name__=='__main__':
    if sys.argv[1]=='smoke':demo()
    else:run(dict(dev=dev,held=held)[sys.argv[1]])
