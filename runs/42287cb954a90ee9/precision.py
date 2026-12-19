"""Independent future for precision diagnostics. It never changes the registered score."""
import argparse

import numpy as np

from acquire import digest, history, lockcheck, run, step
from common import AGE, ARMS, CACHE, HERE, NAMES, canon, width
from score import Tests

ARMS2=['N','F','L','Q','H','M','P','D','Db','W','FW','LW','Whalf','C0','C2','Ds','Dt']


def trial(job):
    s,state,bias=job
    cfg=np.array([ARMS[k] for k in ARMS2])
    h=history(len(cfg),AGE)
    x=np.repeat(state[None],len(cfg),axis=0)
    rng=np.random.default_rng([s,3])
    bins=[]
    stats=np.zeros((len(cfg),24))
    for t in range(0,4096,64):
        X=rng.standard_normal((64,2,1024))
        window,_=step(x,cfg,AGE+t,h,X,X,schedule=bias)
        if t>=2048:
            stats+=window
            bins.append(window[7:9,2:4]/64)
    return x[:,0],stats,np.array(bins)


def collect(folder):
    cut=np.load(folder/'cut.npz')
    pred=np.load(folder/'forecast.npz')
    jobs=zip(pred['seeds'],cut['state'][cut['ok']],pred['bias'])
    W,sums,blocks=map(np.array,zip(*run(jobs,trial)))
    out=folder/'replicate.npz'
    np.savez_compressed(out,seeds=pred['seeds'],names=ARMS2,W=W,sums=sums,blocks=blocks)
    print('second stream SHA256',digest(out))


def score(folder):
    f=np.load(folder/'future.npz')
    p=np.load(folder/'forecast.npz')
    b=np.load(folder/'replicate.npz')
    np.testing.assert_array_equal(f['seeds'],b['seeds'])
    assert list(b['names'])==ARMS2
    w1=f['state'][:,-1,:,0]
    w2=b['W']
    pred=p['full_weights'][:,:,-1]
    T=Tests(len(w1))
    for names,ref in [(['F','L','Q','H'],'N'),(['F'],'N'),(['L'],'N'),(['Q'],'N'),(['H'],'N'),(['P'],'M')]:
        def diff(arr,keys):
            return arr[:,[keys.index(n) for n in names]]-arr[:,keys.index(ref)][:,None]
        for key,fn in [('W',lambda w:w),('width',lambda w:width(canon(w)))]:
            y1,y2,h=diff(fn(w1),NAMES),diff(fn(w2),ARMS2),diff(fn(pred),NAMES)
            label=''.join(names)+'-'+ref+' '+key
            T.add('independent MSE '+label,(h-y2)**2,y2*y2)
            T.add('conditional MSE '+label,(h-y1)*(h-y2),y1*y2)
            T.add('stochastic share '+label,.5*(y1-y2)**2,.5*(y1*y1+y2*y2))
    print('Second stream diagnostic. Signed cross-products estimate error of mean forecasts given cut.')
    print('The denominator can be noisy. No clipping, no substitution in P1..P6.')
    err1=f['sums'][:,-1,:,0]/2048
    err2=b['sums'][:,:,0]/2048
    for j,n in enumerate(ARMS2):
        i=NAMES.index(n)
        x,y=err1[:,i],err2[:,j]
        print('conditional error cross-run correlation',n,np.corrcoef(x,y)[0,1],'means',x.mean(),y.mean())
        T.add('stream2 N/'+n,err2[:,0],y)
    for j,n in enumerate(['D','Db']):
        block1,block2=f['blocks'][:,:,j],b['blocks'][:,:,j]
        a=block1-block1.mean(1,keepdims=True)
        q=block2-block2.mean(1,keepdims=True)
        def var(e):
            return e[:,4:6]-e[:,2:4]**2
        scale=.5*(var(f['sums'][:,-1,NAMES.index(n)]/2048)+var(b['sums'][:,ARMS2.index(n)]/2048))
        T.add('conditional drift share '+n,(a*q).mean(1),scale)
        pm=p['full_model'][:,NAMES.index(n),-1]
        T.add('predicted drift share '+n,pm[:,3:5]-pm[:,12:],pm[:,3:5])
    T.report(folder==HERE)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['post','score'])
    p.add_argument('--held',action='store_true')
    a=p.parse_args()
    folder=HERE if a.held else CACHE
    if a.phase=='post':
        if a.held:
            lockcheck(folder)
            if (folder/'replicate.npz').exists(): raise FileExistsError('already recorded')
        collect(folder)
    else:
        score(folder)
