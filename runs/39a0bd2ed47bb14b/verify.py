"""CPU-only verification from committed weights, with no acquisition cache or CUDA."""
import os
import sys
from audit import legacy,test,dev
from pack import *
from score import measure,panels
from risk import forecasts,sites_only
from near import opportunity,TRIAL
from freeze import deploy


def check(actual,expected):
    np.testing.assert_array_equal(actual,expected)


def forecasts_check(full):
    c = load(HERE/'calibration.npz')
    prior = load(HERE/'prefix.npz',['early','w','mom'])
    d = load(HERE/'pred.npz')
    obs = np.concatenate([prior['w'],prior['mom']],1)
    assert digest(obs,prior['early'])=='a2ba3f70e929a665ec63b6e0d041ad4018e76fe21da774d6c65e02ac281ecefc'
    pred = {k:v for k,v in d.items() if k not in ('opportunity','immediate')}
    assert digest(*pred.values())=='882b03237bd57b18d2882e0f4604d6f96390c9817d83c3e9c8f9412394ade498'
    assert digest(d['opportunity'],d['immediate'])=='3cab5f5a95d25d742911f7409f804e1c9f0197c02df6534c92f9e45d0ad071cc'
    for name,data in deploy(d,c).items():
        check(data,d[name])
    take = np.arange(TOTAL) if full else np.arange(0,TOTAL,64)
    raw = forecasts(obs[take],prior['early'][take])
    for k in raw:
        check(d[k][take],raw[k])
    for i in take:
        p,q = opportunity(obs[i],d['sites'][i],*TRIAL)
        check(p,d['opportunity'][i])
        check(q,d['immediate'][i])
    print('Reproduced all forecasts from features, state and forecast SHA256 checks, regenerated raw direct forecasts and sites for',len(take),'starts')
    return d['sites']


def endpoint(z,arms,combo,indices,sites):
    others,all_v = [z['score'][:,:,:,list(z['fields']).index(k)] for k in ('otherV','allV')]
    absent = z['meta'][:,:,list(z['names']).index('positive')]==0
    assert np.all(others<=all_v) and np.all((others==all_v)|~absent[:,None,:])
    f = z['w'][indices]
    u = f if f.ndim==3 else f[:,:,-1]
    metrics = measure(u,sites[indices],panels(),arms,combo)
    for k,v in metrics.items():
        check(v,z[k] if k in FIXED else z[k][indices])
    print('Identical two-panel decisions, gates, paired switches and paths',arms,len(indices),'starts',digest(*metrics.values()))


def native(z,arms,indices,sites):
    W = z['w']
    if W.ndim>3:
        W = W[:,:,-1]
    return [(W[k,i],sites[k]) for i in range(len(arms)) for k in indices]


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    legacy()
    test(dev())
    sites = forecasts_check('full' in sys.argv)
    if 'check' in sys.argv:
        return
    ids = np.arange(0,TOTAL,160)
    for stage,arms,combo in [('prefix','N',()),('active',ARMS,PAIRS),('release',AFTER+'X',EXTRA)]:
        d = load(HERE/(stage+'.npz'))
        endpoint(d,arms,combo,ids,sites)
        test(native(d,arms,ids,sites))
        if stage=='active':
            import landmark
            l = load(HERE/'landmark.npz')
            check(landmark.regression(l['devx'],l['devy'],l['obs']),l['pred'])
            early = load(HERE/'prefix.npz',['w'])['w'][:,0]
            check(l['obs'][ids],np.array([landmark.signal(d['w'][i,0],early[i],landmark.P) for i in ids]))
            print('Landmark observed inputs and outputs',digest(l['obs'],l['pred']))
            import graft
            a = load(HERE/'graft.npz')['results']
            cells = [ARMS.index(c) for c in 'SR']
            for i in ids:
                check(a[i],np.stack([graft.substitutions(d['w'][i,cells],sites[i],q) for q,x in panels()]))
            print('Acute donor substitutions identical',len(ids))
            import reopen
            f = load(HERE/'reopen.npz')
            w = d['w'][ids][:,[ARMS.index(a) for a in AFTER]]
            preds = reopen.compute(w.reshape(-1,432),f['mom'][ids].reshape(-1,2,3),np.repeat(sites[ids],len(AFTER),axis=0))
            check(preds.reshape(len(w),len(AFTER),-1,3),f['pred'][ids])
            print('Recovered frozen release predictions',digest(f['pred'],f['mom']))

        del d
    import early as et
    d = load(HERE/'early.npz')
    src = load(HERE/'earlycut.npz')
    ii = np.arange(0,len(d['w']),80)
    w = src['state'][ii,0]
    check(src['sites'][ii],sites_only(w,w))
    endpoint(d,et.BRANCH,et.CMP,ii,src['sites'])
    test(native(d,et.BRANCH,ii,src['sites']))
    import cap
    d = load(HERE/'cap.npz')
    ii = np.arange(0,len(d['w']),80)
    endpoint(d,cap.BRANCH,cap.PAIRED,ii,sites)
    test(native(d,cap.BRANCH,ii,sites))
    check(d['w'][:,0],load(HERE/'active.npz',['w'])['w'][:len(d['w']),0])
    import aperture
    saved = load(HERE/'aperture.npz')['data']
    w,ix = aperture.inputs()
    for i in ids:
        check(saved[i],np.stack([aperture.metrics(t,ix[i]) for t in w[i]]))
    import reset,signed
    d = load(HERE/'reset.npz')
    ii = np.arange(0,len(d['w']),64)
    endpoint(d,reset.BRANCH,reset.CMP,ii,sites)
    test(native(d,reset.BRANCH,ii,sites))
    w,ix = signed.inputs()
    data = load(HERE/'signed.npz')['data']
    for i in ids:
        check(data[i],np.stack([signed.one(t,ix[i],signed.P) for t in w[i]]))
    import exact
    from tempfile import TemporaryDirectory
    w,ix = exact.inputs()
    obs = load(HERE/'exact.npz')
    panel = exact.panel(2048,1711070)
    check(panel[0].mass,obs['mass'])
    CACHE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        exact.CACHE = Path(tmp)
        fn = exact.kernel()
        for i in range(0,len(w),32):
            check(obs['data'][i],np.stack([exact.exact(fn,x,ix[i],panel) for x in w[i]]).astype('f'))
    print('Conditional integration audit and native verification complete')


def streams():
    a,b = [],[]
    for i in range(F,F+TOTAL,64):
        def part(tag):
            return load(CACHE/f'{tag}_{i}.npz',['x'])['x']
        a.append(np.concatenate((part('active'),part('release')),1))
        b.append(part('repeat'))
    x,y = np.concatenate(a),np.concatenate(b)
    assert x.shape==y.shape==(TOTAL,14,3,10)
    assert ((x!=y).any(-1)).all()
    print('Fresh vs repeated suffix samples, no equal aligned 10-tuples',x.shape,digest(x,y))
    print('Sample means, sds, correlation',x.mean(),y.mean(),x.std(),y.std(),np.corrcoef(x.ravel(),y.ravel())[0,1])


if __name__=='__main__':
    streams() if 'streams' in sys.argv else main()
