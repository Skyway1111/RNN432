"""P8. Exchange the second moment and retain everything else at +256."""
import argparse

import numpy as np

from acquire import digest, history, prefix, run, step
from common import AGE, ARMS, CACHE, HERE, canon, eligible, geometry, width
from forecast import forecast
from memory import initialize, pulse, train
from score import Tests, corr, loss

NAMES=['LD','L']
CFG=np.array([ARMS[n] for n in NAMES])
ORIG=[0,2,4,6]
RECIPIENT=np.array([0,0,1,1,0,1])
DONOR=np.array([0,1,0,1,1,0])
SEAL=['p8.txt','transfer.py','transfer-cut.npz']


def conditions(cut):
    return np.ascontiguousarray(initialize(cut)[:,ORIG])


def predict(folder,held):
    from az.tiny import initial
    seeds=np.arange(2265000,2265096) if held else np.arange(2279400,2279404)
    initial_w=np.array([initial(int(s)) for s in seeds])
    cut=np.array(run(zip(seeds,initial_w),prefix))
    ok=eligible(canon(cut[:,0]))
    inp=conditions(cut[ok]).reshape(-1,3,10)
    cfg=np.tile(CFG.repeat(2,axis=0),(sum(ok),1))
    preload=pulse(inp,cfg[:,1:2])[1]
    pred=forecast(preload,cfg)
    h=pred['weights'].reshape(sum(ok),2,2,-1,10)
    displacement=h[:,:,:,-1]-h[:,:,:,1]
    effect=displacement[:,:,0]-displacement[:,:,1]
    out=folder/'transfer-cut.npz'
    np.savez_compressed(out,seeds=seeds,initial=initial_w,cut=cut,ok=ok,
                        prediction=effect,failed=pred['failed'])
    print('P8 sealed',sum(ok),'of',len(seeds),'forecast flags',pred['failed'].sum(),digest(out))


def cross(states):
    a=states.reshape(2,2,3,10)
    b=np.ascontiguousarray(a[:,RECIPIENT])
    v=a[:,:,2]
    b[:,:4,2]=v[:,DONOR[:4]]
    change=np.log(v[:,::-1]/v).mean(-1,keepdims=True)
    b[:,4:,2]*=np.exp(change)
    np.testing.assert_array_equal(b[:,:,:2],a[:,RECIPIENT,:2])
    np.testing.assert_array_equal(b[:,[0,3]],a)
    np.testing.assert_allclose(np.log(b[:,:,2]).mean(-1),np.log(v[:,DONOR]).mean(-1),atol=1e-13)
    return b.reshape(12,3,10)


def trial(job):
    seed,state=job
    rng=np.random.default_rng([seed,1])
    h=history(4,AGE)
    X=rng.standard_normal((256,2,1024))
    early,_=step(state,CFG.repeat(2,axis=0),AGE,h,X,X)
    a=cross(state)
    pre=a.copy()
    h=np.ascontiguousarray(h.reshape(2,2,6)[:,RECIPIENT]).reshape(12,6)
    cfg=CFG.repeat(6,axis=0)
    allsteps=early.reshape(2,2,24)[:,RECIPIENT].reshape(12,24).copy()
    late=np.zeros_like(allsteps)
    for t in range(256,4096,256):
        X=rng.standard_normal((256,2,1024))
        r,_=step(a,cfg,AGE+t,h,X,X)
        allsteps+=r
        if t>=2048: late+=r
    return pre,a,allsteps,late


def post(folder):
    p=np.load(folder/'transfer-cut.npz')
    s=p['seeds'][p['ok']]
    data=run(zip(s,conditions(p['cut'][p['ok']])),trial)
    pre,state,sums,late=map(np.array,zip(*data))
    path=folder/'transfer-post.npz'
    np.savez_compressed(path,seeds=s,pre=pre,state=state,sums=sums,late=late)
    print('P8 post',len(s),digest(path))


def contrasts(y):
    a,b,c,d,e,f=np.moveaxis(y,2,0)
    return a-d,(a-b+c-d)*.5,(a-e+f-d)*.5


def score(folder):
    p=np.load(folder/'transfer-cut.npz')
    q=np.load(folder/'transfer-post.npz')
    s=q['seeds']
    np.testing.assert_array_equal(p['seeds'][p['ok']],s)
    c=p['cut'][p['ok']]
    y=q['state'].reshape(len(s),2,6,3,10)[:,:,:,0]
    pre=q['pre'].reshape(len(s),2,6,3,10)
    for i in range(min(len(s),2)):
        _,end,_=train((s[i],initialize(c[i:i+1])[0]))
        np.testing.assert_array_equal(end[ORIG],q['state'][i,[0,3,6,9]])
        np.testing.assert_array_equal(cross(pre[i][:,[0,3]]),q['pre'][i])
    assert np.all(q['late'][:,:,17]==2048)
    print('P8',p['seeds'][[0,-1]],len(s),'of',len(p['seeds']),
          'replayed unswapped paths and transfers for first two. Flags orientation, missed gates, disabled',
          q['sums'][:,:,14:17].sum((0,1)),'forecast',p['failed'].sum())
    T=Tests(len(s))
    S=geometry(canon(y))[0][...,0]
    t,h,_=contrasts(S)
    T.add('P8 LD H/T S',h[:,0],t[:,0],lo=.5,hi=1.15)
    T.add('P8 LD H S',h[:,0],lo=3.)
    T.add('P8 L H S',h[:,1],lo=0.)
    pred=p['prediction']
    _,H,K=contrasts(y)
    T.mse('P8 LD H ten-W MSE',pred[:,0]-H[:,0],H[:,0],.45)
    for i,n in enumerate(NAMES):
        for label,item in [('S',S),('width',width(canon(y))),
                           ('error',q['late'][:,:,0].reshape(len(s),2,6)/2048)]:
            a,b,d=contrasts(item)
            T.add(n+' total '+label,a[:,i])
            T.add(n+' transferred '+label,b[:,i])
            T.add(n+' scalar '+label,d[:,i])
        for key,est in [('pulse',pred),('scalar',K)]:
            err=est[:,i]-H[:,i]
            T.add(n+' '+key+' ten-W MSE',err**2,H[:,i]**2)
            print(n,key,'corr, sign fraction',corr(est[:,i],H[:,i]),(est[:,i]*H[:,i]>0).mean())
        print(n,'mean W H, pulse, scalar',H[:,i].mean(0),pred[:,i].mean(0),K[:,i].mean(0))
        print(n,'S columns 00,02,20,22,0scalar,2scalar',S[:,i].mean(0))
    T.report(folder==HERE)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['pre','post','score'])
    p.add_argument('--held',action='store_true')
    a=p.parse_args()
    folder=HERE if a.held else CACHE
    if a.phase=='pre':
        if a.held and (folder/'transfer-cut.npz').exists(): raise FileExistsError('locked cut')
        predict(folder,a.held)
        if a.held:
            (folder/'transfer-seal.txt').write_text(''.join(f'{digest(folder/f)}  {f}\n' for f in SEAL))
    elif a.phase=='post':
        if a.held:
            if (folder/'transfer-post.npz').exists(): raise FileExistsError('post already exists')
            for line in (folder/'transfer-seal.txt').read_text().splitlines():
                expected,name=line.split()
                assert digest(folder/name)==expected
        post(folder)
    else:
        score(folder)
