"""Predict the swapped-gradient error distribution before opening futures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import time

import numpy as np

from common import ARMS, CACHE, F64, HERE, SIG, decode, geometry, library
from forecast import forecast

ARMS_D=['D','FD','LD']
ARMS_W=['W','FW','LW','Whalf','C0','C2','Cneg','C50','Clin']


def predict(folder,n=4,rep=4,controls=3,window=18.,seed0=2261001,checkpoints=None):
    pre=np.load(folder/'cut.npz')
    seeds=pre['seeds'][pre['ok']][:n]
    state=pre['state'][pre['ok']][:n]
    x,m,v,*_=decode(state)
    S,c,*_=geometry(x)
    start=np.column_stack([S*(c-SIG),m,v])
    path=[]
    t=time.perf_counter()
    result=forecast(np.repeat(state,3,axis=0),np.tile([ARMS[a] for a in ARMS_D],(len(state),1)),path=path)
    if result['failed'].any():
        raise ArithmeticError('baseline D path unavailable')
    path=np.ascontiguousarray(np.stack(path,1).reshape(len(seeds),3,-1,41))
    print('slow paths',path.shape,'elapsed',round(time.perf_counter()-t,3),flush=True)
    fn=library('bursts').simulate
    fn.argtypes=[ct.c_int,ct.c_uint64,ct.c_int,F64,F64,ct.c_double,ct.c_int,ct.c_int,ct.c_int,ct.c_double,F64]
    fn.restype=None
    if checkpoints is not None:
        checkpoints.mkdir(exist_ok=True)
    def one(i):
        if checkpoints is not None:
            file=checkpoints/f'{seeds[i]}.{seed0}.{rep}.{controls}.{window}.npy'
            if file.exists():
                return np.load(file)
        trials=np.zeros((len(ARMS_W),rep,controls,11))
        for a,name in enumerate(ARMS_W):
            key=int(np.random.default_rng([seed0,int(seeds[i]),a]).bit_generator.random_raw())
            q=path[i,a if a<3 else 0]
            number=controls if a<4 else 1
            block=np.zeros((rep,number,11))
            fn(rep,key,len(q),q,start[i],ARMS[name][1],512 if a==3 else 1024,number,ARMS[name][0],window,block)
            trials[a,:,:number]=block
        if checkpoints is not None:
            tmp=file.with_suffix('.part.npy')
            np.save(tmp,trials)
            tmp.replace(file)
        return trials
    outputs=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,r in enumerate(pool.map(one,range(len(seeds)))):
            outputs.append(r)
            if i==0 or (i+1)%32==0:
                print('burst rows',i+1,'elapsed',round(time.perf_counter()-t,3),flush=True)
    paths=np.array(outputs)/2048.
    bad=~np.isfinite(paths).all(-1)
    if bad.any():
        print('nonfinite by arm and control',bad.sum((0,2)),flush=True)
    for i,a,j,k in np.argwhere(bad):
        e=c[i]-SIG
        b=np.abs(e)
        large=b>.001
        wide=b*S[i,0]>.25
        err=np.sum(np.abs(np.arctan(c[i])-np.arctan(SIG)))/(2*np.pi)
        paths[i,a,j,k]=[err,*e,*(e*e),large.sum(),b[large].sum(),b.sum(),(b**4).sum(),
                          wide.sum(),b[wide].sum()]
    paths[...,3:5]-=paths[...,1:3]**2
    stats=paths.mean(2)
    mc=paths.std(2,ddof=1)/np.sqrt(rep)
    ok=np.where(bad,0.,paths[...,0])
    return dict(seeds=seeds,arms=ARMS_W,rep=rep,window=window,stats=stats,mc=mc,
                nonfinite=np.argwhere(bad),valid_error=ok.sum(2),valid_count=(~bad).sum(2),controls=np.array([controls]*4+[1]*5))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    p.add_argument('--count',type=int)
    p.add_argument('--rep',type=int,default=4)
    p.add_argument('--controls',type=int,default=3,choices=[1,2,3])
    p.add_argument('--window',type=float,default=18.)
    p.add_argument('--file',default='bursts.npz')
    a=p.parse_args()
    folder=HERE if a.held else CACHE
    output=folder/a.file
    if a.held and (output.exists() or (folder/'future.npz').exists()):
        raise FileExistsError(output)
    kwargs=predict(folder,a.count,a.rep,a.controls,a.window,2261001 if a.held else 2279500,
                   CACHE/"tiepaths" if a.held else None)
    np.savez_compressed(output,**kwargs)
    if not a.held:
        from common import NAMES
        data=np.load(CACHE/'future.npz')['sums'][:a.count,-1]/2048
        for i,arm in enumerate(ARMS_W):
            f=data[:,NAMES.index(arm)]
            v=f[:,4:6]-f[:,2:4]**2
            measured=np.array([f[:,0].mean(),v.mean(),f[:,18].mean()/2,f[:,19].sum()/f[:,20].sum()])
            stats=kwargs['stats'][:,i,:kwargs['controls'][i]].mean(0)
            model=np.column_stack([stats[:,0],stats[:,3:5].mean(-1),stats[:,5]/2,stats[:,6]/stats[:,7]])
            print(arm,'actual error,var,tail rate,tail share',measured,'predicted / actual',np.divide(model,measured,out=np.full_like(model,np.nan),where=measured>0))
