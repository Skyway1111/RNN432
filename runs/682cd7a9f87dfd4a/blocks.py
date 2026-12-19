"""Inputs and counts for the CPU audit. Blocks are small enough to fit alongside training."""
import sys
from time import monotonic
from spec import *
from score import Panel,evaluate,FID,PAIR,SHIFTS

BLOCK = 32
SUPPLEMENT = ('U_m','U_v','V_m','V_v','CEh_m','CEh_v','Upeer','Vpeer')
MAP = {'active':ARMS,'late':LATE,'repeat':REPEAT}


def path(stage,i):
    return CACHE/f'{stage}{i:04}.npz'


def read(stage,i):
    with np.load(path(stage,i)) as z:
        return dict(z)


def cat(stage,n):
    values = [read(stage,i) for i in range(0,n,BLOCK)]
    return {k:np.concatenate([v[k] for v in values]) for k in values[0]}


def subset(x,arms,kept):
    return x[:,[arms.index(a) for a in kept]]


def diagonal(weights,sites):
    return -np.take_along_axis(weights,(16+17*sites[:,0])[:,None,None,None],axis=-1)[...,0]


def compact(stage,i,arms):
    data = read(stage,i)
    sites = read('forecast',i)['sites']
    w = data['w']
    np.testing.assert_array_equal(w[:,:,-1],data['state'][:,:,0])
    kw = dict(w=w[:,:,-1],history=diagonal(w,sites),probes=data['x'])
    if 'log' in data:
        kw['log'] = data['log'][:,:,-1]
        kw['Nlog'] = data['log'][:,0]
        if stage=='active':
            kw['control'] = subset(data['log'],arms,('U','V','A','CEh','C','sign','other'))
    return kw,sites


def block(stage,i,P):
    arms = MAP[stage]
    tic = monotonic()
    inputs,sites = compact(stage,i,arms)
    scores,graft = evaluate(inputs['w'],sites,P,arms,stage=='active')
    assert np.isfinite(scores).all() and np.isfinite(graft).all()
    np.testing.assert_array_equal(inputs['history'][:,:,-1],scores[:,:,FID.index('beta')])
    out = dict(**inputs,scores=scores)
    if stage=='active':
        out['graft'] = graft
    if stage=='repeat':
        z = read('moments',i)
        augmented = np.concatenate((inputs['w'][:,:1],z['w']),axis=1)
        extra,_ = evaluate(augmented,sites,P,('N',)+SUPPLEMENT)
        np.testing.assert_array_equal(extra[:,0],scores[:,0])
        z['scores'] = extra[:,1:]
        assert np.isfinite(z['scores']).all()
        np.savez(path('scoremoments',i),**z)
        print('moments',i,digest(*z.values()))
    file = path('score'+stage,i)
    assert not file.exists()
    temp = path('staging'+stage,i)
    np.savez(temp,**out)
    temp.rename(file)
    print('score',stage,i,digest(*out.values()),'seconds',round(monotonic()-tic,2))


def package(count,extra,primary=False):
    pre = cat('pre',count)
    pred = cat('forecast',count)
    print('forecasts and prefix',digest(*pred.values()),digest(*pre.values()))
    np.savez_compressed(HERE/'cut.npz',**pre,**pred)
    for stage in (("active",) if primary else MAP):
        n = count if stage!='repeat' else extra
        if not n:
            continue
        z = cat('score'+stage,n)
        print('package',stage,n,digest(*z.values()))
        np.savez_compressed(HERE/f'{stage}.npz',**z)
    if extra:
        z = cat('scoremoments',extra)
        print('package moments',extra,digest(*z.values()))
        np.savez_compressed(HERE/'moments.npz',**z)
    for p in sorted(HERE.glob('*.npz')):
        print(p.name,p.stat().st_size,sha256(p.read_bytes()).hexdigest())


if __name__=='__main__':
    stage = sys.argv[1]
    start,count = map(int,sys.argv[2:4])
    if stage in ('package','primary'):
        package(start,count,stage=='primary')
    else:
        assert start%BLOCK==count%BLOCK==0
        P = Panel()
        for i in range(start,start+count,BLOCK):
            block(stage,i,P)
