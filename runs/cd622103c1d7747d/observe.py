"""Generate independent reference halves. Only run after prediction and analysis lock."""
import sys
from time import process_time
import numpy as np
from common import CAPS, I, P, OUT, STREAM, classify, digest, fn, group, load, save, sha, speed

REPS=4
REFERENCE=1<<22
BATCH=32768
repeat=fn('repeat','repeat',[I,P,P,P])


def truth(w,seed,n=REFERENCE,rerate=False):
    hits=np.zeros(2,np.int64)
    check=np.empty(BATCH,np.int32)
    assert n%(2*BATCH)==0
    for h in range(2):
        rng=STREAM([*seed,h])
        for _ in range(n//(2*BATCH)):
            x=rng.standard_normal((10,BATCH))
            if rerate:
                repeat(BATCH,w.ctypes.data,x.ctypes.data,check.ctypes.data)
                hits[h]+=int(check.sum())
            else:
                hits[h]+=speed(w.ctypes.data,x.ctypes.data,BATCH,None,0,8)
    return hits


def sampling(w,seed,rep=REPS):
    pilot=STREAM([*seed,0]).standard_normal((10,BATCH))
    unit=classify(w,pilot)[3].mean()
    n=(CAPS-272)//unit
    fixed=CAPS//2880
    trials=np.zeros((rep,len(CAPS),5),np.int64)
    for a in range(rep):
        rng=STREAM([*seed,a+1])
        count=int(np.ceil(n[-1]*1.04/8192))*8192
        obs=[]
        while True:
            z=classify(w,rng.standard_normal((10,count)))
            obs.append(z)
            if sum(int(t[3].sum()) for t in obs)+272>=CAPS[-1]:
                break
            count=8192
        p,q,_,cost=np.concatenate(obs,axis=1)
        hit=np.r_[0,(p==q).cumsum()]
        work=272+np.r_[0,cost.cumsum()]
        stopped=work.searchsorted(CAPS,side='right')-1
        assert np.all(work[stopped]<=CAPS)
        trials[a]=np.stack([hit[fixed],hit[stopped],stopped,work[stopped],hit[n.astype(int)]],1)
    return unit,trials


def empirical(w,seed,requests):
    # A fresh iid estimate for the observed primary counts at each cap.
    y=np.empty(requests.shape,np.int64)
    f32=w.astype('f')
    state=STREAM(seed).bit_generator.random_raw((4,8))
    for ix in np.ndindex(requests.shape):
        f=ix[-1]
        n=int(requests[ix])
        assert n%16==0 and n>0
        y[ix]=speed((f32 if f else w).ctypes.data,None,n,state.ctypes.data,int(f),8)
    return y


def observe(g,rerate=False,dev=False):
    pred=load(OUT/f'pred{g}.npz')
    w=group(g,dev)[:len(pred['pred'])]
    t0=process_time()
    root=2340800 if dev else 2351000
    hit=[];pilot=[];sample=[];clock=[]
    if not rerate:
        req=load(OUT/f'time{g}.npz')['matched'][:,:,:2]
    for i,a in enumerate(w):
        assert pred['model'][i]==sha(a)
        hit.append(truth(a,[root+7000*int(rerate),g,i],REFERENCE,rerate))
        if not rerate:
            v,x=sampling(a,[2340801 if dev else 2354000,g,i])
            pilot.append(v)
            sample.append(x)
            clock.append(empirical(a,[2340802 if dev else 2354001,g,i],req[i]))
        if i%32==31:
            print('rerate' if rerate else 'reference',g,i+1,round(process_time()-t0,2),flush=True)
    return dict(n=REFERENCE,hit=np.array(hit),pilot=np.array(pilot),sample=np.array(sample),clock=np.array(clock))


if __name__=='__main__':
    dev=sys.argv[1]=='dev'
    for g in ([1] if dev else map(int,sys.argv[2:])):
        for again in ([False,True] if dev else [sys.argv[1]=='repeat']):
            a=observe(g,again,dev)
            save(OUT/f'{"rep" if again else "obs"}{g}.npz',**a)
            print('rating',g,again,digest(**a),flush=True)
