"""Fresh P6 holdout. Exchange a narrow angular set, preserving labels and radii across targets."""
import argparse
import ctypes as ct
from functools import lru_cache

import numpy as np
from scipy.special import expit, ndtr

from acquire import batch, digest, history, prefix, run
from common import (AGE, ARMS, CACHE, F64, HERE, canon, eligible, geometry, legendre,
                    library, width)
from forecast import forecast
from score import Tests

DIV=np.array([2048,1024,512,256,128,64])
TAU=np.tan(np.pi/DIV)
NEAR=6
KEYS=['M','P',*('k%d'%i for i in DIV),'Mstar','Far']


def share(S,tau):
    v,w=legendre(80,0.,32.)
    z=v/(np.sqrt(2.)*S)
    base=w*expit(-v)**2*np.exp(-z*z/2)
    def integral(a):
        return (base[:,None,:]*(a*np.exp(-a*a/2)/np.sqrt(2*np.pi)+ndtr(-a))).sum(-1)
    return integral(z[:,None,:]/tau[:,None])/integral(z[:,None,:])


def predict(folder,seeds):
    from az.tiny import initial
    W=np.array([initial(int(s)) for s in seeds])
    cut=np.array(run(zip(seeds,W),prefix))
    ok=eligible(canon(cut[:,0]))
    S=geometry(canon(cut[ok,0]))[0]
    cfg=np.tile([ARMS['M'],ARMS['P']],(ok.sum(),1))
    est=forecast(np.repeat(cut[ok],2,axis=0),cfg)
    yp=est['weights'][:,-1].reshape(-1,2,10)
    R=share(S,TAU)
    far=1-share(S,np.tan(np.pi/4-np.pi/128)*np.ones(1))
    adjusted=np.column_stack([np.zeros(len(R)),np.ones(len(R)),R,np.zeros(len(R)),far])
    wp=yp[:,0:1]+adjusted[:,:,None]*(yp[:,1:]-yp[:,0:1])
    roots=width(canon(yp))
    hp=roots[:,0:1]+adjusted[:,:,None]*(roots[:,1:]-roots[:,0:1])
    out=folder/'wedge-cut.npz'
    np.savez_compressed(out,seeds=seeds,W=W,cut=cut,ok=ok,S=S,R=adjusted,wp=wp,hp=hp,failed=est['failed'])
    print('wedge pre',len(seeds),ok.sum(),'failures',est['failed'].sum(),'SHA256',digest(out))


@lru_cache(None)
def kernel():
    f=library('wedge').wedge
    f.argtypes=[ct.c_int,ct.c_int,F64,F64,ct.c_double,F64,F64,F64,F64]
    f.restype=None
    return f


def trial(job,steps=4096):
    s,st,S=job
    x=np.repeat(st[None],len(KEYS),0)
    rng=np.random.default_rng([s,1])
    metrics=np.zeros(21)
    stats=np.zeros((len(x),24))
    h=history(len(x),AGE)
    for t in range(0,steps,512):
        data=rng.standard_normal((min(steps-t,512),2,1024))
        kernel()(AGE+t,len(data),data,TAU,float(S),x,h,stats,metrics)
    assert np.isfinite(x).all()
    return x,stats,metrics


def jobs(c):
    ok=c['ok']
    return zip(c['seeds'][ok],c['cut'][ok],c['S'][:,0])


def post(folder):
    cp=np.load(folder/'wedge-cut.npz')
    states,stats,metrics=map(np.array,zip(*run(jobs(cp),trial)))
    out=folder/'wedge-post.npz'
    np.savez_compressed(out,seeds=cp['seeds'][cp['ok']],state=states,sums=stats,metrics=metrics)
    print('wedge post',len(states),'SHA256',digest(out))


def test(folder):
    from check_training import manual
    import torch
    torch.set_num_threads(1)
    cp=np.load(folder/'wedge-cut.npz')
    errors=[]
    for j,job in enumerate(jobs(cp)):
        if j>=3: break
        s,st,S=job
        output,_,_=trial(job,1)
        data=batch(s,1,1)[0]
        u,y=abs(data[0,:512]),data[1,:512]
        angle=np.arctan2(y,u)
        for i in range(len(KEYS)):
            z=angle.copy()
            delta=abs(z-np.pi/4)
            ns=delta<np.pi/128
            if i>=8:
                inside=ns|((z>0)&(delta>np.pi/4-np.pi/128))
                z[inside]=np.where(z[inside]<np.pi/4,np.pi/4-z[inside],3*np.pi/4-z[inside])
            r=np.hypot(u,y)
            p=r*np.cos(z)
            q=r*np.sin(z)
            mask=np.zeros_like(ns)
            if i==1: mask=y>0
            if 2<=i<8: mask=delta<np.pi/DIV[i-2]
            if i==9: mask=ns
            paired=np.stack([np.r_[p,-np.where(mask,q,p)],np.r_[q,-np.where(mask,p,q)]])
            g=manual(st[0],paired,paired,0)[0]
            recovered=(output[i,1]-.9*st[1])/.1
            errors.append(abs(recovered-g).max())
    print('wedge independent trigonometric assignment and Torch gradient max',max(errors))
    assert max(errors)<1e-10


def score(folder):
    p=np.load(folder/'wedge-cut.npz')
    v=np.load(folder/'wedge-post.npz')
    np.testing.assert_array_equal(p['seeds'][p['ok']],v['seeds'])
    W=v['state'][:, :,0]
    S=geometry(canon(W))[0][...,0]
    h=width(canon(W))
    sums=v['sums']
    m=v['metrics']
    assert np.all(sums[:,:,17]==2048)
    a=sums/2048
    cross=(a[:,:,6]-a[:,:,2:4].prod(-1))/np.sqrt((a[:,:,4:6]-a[:,:,2:4]**2).prod(-1))
    print('P6 seeds',p['seeds'][[0,-1]],'eligible',len(W),'of',len(p['ok']),'failures',p['failed'].sum())
    print('P6 orientation or gate misses',sums[:,:,14:16].sum((0,1)),
          'pairs, edits, label mismatch, mask mismatch',m[:,[0,2,20,6]].sum(0),
          'max squared-radius diff',m[:,5].max(),'RMS input shift far/near',np.sqrt(m[:,4].sum()/m[:,3].sum()))
    assert m[:,5].max()<1.e-10 and not np.any(m[:,[6,20]])
    T=Tests(len(W))
    T.add('P6 near-M S',S[:,NEAR]-S[:,0],hi=-8)
    T.add('P6 near-M width',h[:,NEAR]-h[:,0],hi=-.07)
    T.add('P6 Far-Mstar S',S[:,9]-S[:,8],lo=-.3,hi=.3)
    T.add('P6 Far-Mstar width',h[:,9]-h[:,8],lo=-.005,hi=.005)
    T.add('P6 width fraction',(h[:,NEAR]-h[:,0]),h[:,1]-h[:,0],.8,1.15)
    T.add('P6 near sign correlation',cross[:,NEAR],lo=.85)
    T.add('P6 Far sign correlation',cross[:,9],hi=-.55)
    for label,obs,pred in [('W',W,p['wp']),('width',h,p['hp'])]:
        did=lambda q:q[:,NEAR]-q[:,0]-q[:,9]+q[:,8]
        actual=did(obs)
        T.mse('P6 matched DiD '+label,did(pred)-actual,actual,.15 if label=='W' else .25)
        y=obs[:,2:8]-obs[:,:1]
        yp=pred[:,2:8]-pred[:,:1]
        full=pred[:,1:2]-pred[:,:1]
        small=full*(4/DIV)[None,:,None]
        T.mse('P6 narrow '+label,yp-y,y,.22 if label=='W' else .28)
        T.mse('P6 vs full '+label,yp-y,full-y,.5)
        T.mse('P6 vs fraction '+label,yp-y,small-y,.5)
        print('P6 matched',label,'RMS and signs',np.sqrt((actual**2).mean()),
              np.mean(np.sign(did(pred))==np.sign(actual)))
        if label=='W':
            delta=did(canon(obs))
            delta_hat=did(canon(pred))
            print('P6 matched mean canonical W observed and predicted',delta.mean(0),delta_hat.mean(0))
    T.add('observed near S ratio',S[:,NEAR]-S[:,0],S[:,1]-S[:,0])
    T.add('observed near error/M',a[:,NEAR,0],a[:,0,0])
    T.add('observed near row fraction',m[:,2],m[:,0]*2)
    T.report(folder==HERE)
    print('arm fraction of rows edited/empirical anchor covariance share/R predicted/cross/mean error/ΔS vs M/Δwidth vs M')
    for k,n in enumerate(KEYS):
        u=m[:,14+k-2].sum()/m[:,0].sum()/2 if 2<=k<8 else np.nan
        share=m[:,8+k-2].sum()/m[:,1].sum() if 2<=k<8 else m[:,7].sum()/m[:,1].sum() if k==9 else np.nan
        print(n,u,share,p['R'][:,k].mean(),cross[:,k].mean(),a[:,k,0].mean(),
              (S[:,k]-S[:,0]).mean(),(h[:,k]-h[:,0]).mean())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['pre','post','score','test'])
    p.add_argument('--held',action='store_true')
    p.add_argument('--n',type=int,default=12)
    a=p.parse_args()
    folder=HERE if a.held else CACHE
    if a.phase=='pre':
        predict(folder,np.arange(2262000,2262256) if a.held else np.arange(2279200,2279200+a.n))
    elif a.phase=='post':
        if a.held:
            from acquire import lockcheck
            lockcheck(folder)
            if (folder/'wedge-post.npz').exists(): raise FileExistsError('already recorded')
        post(folder)
    elif a.phase=='score':
        score(folder)
    else:
        test(folder)
