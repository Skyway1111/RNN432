"""Free-run sensitivity to the alternate reduction order in az.tiny, plus same-state checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from az import tiny
from acquire import history, post, step
from common import AGE, ARMS, CACHE, HERE, NAMES, canon, eligible

CFG=np.array([ARMS['N']])
RELEASE=np.zeros((1,2),np.int32)


@lru_cache(None)
def stock():
    return tiny._kernel()


def alternate(job):
    seed,initial=job
    rng=np.random.default_rng([seed,0])
    state=np.zeros((1,3,10))
    state[0,0]=initial
    path=np.empty((512,1,10))
    for t in range(0,AGE,512):
        X=rng.standard_normal((512,2,1024))
        stock()(t,len(X),1,X,state,path,RELEASE)
    return state[0]


def preactivation(w,X):
    a=w[:2]
    h=np.maximum(0.,X[0,:,None]*a)
    return h@w[2:6].reshape(2,2).T+X[1,:,None]*a


def diagnose(seed,initial,expected):
    rng=np.random.default_rng([seed,0])
    a=np.zeros((1,3,10))
    a[0,0]=initial
    b=a.copy()
    path=np.empty((1,1,10))
    h=history(1,0)
    local=np.zeros(3)
    full=0.
    changes=[]
    transitions={}
    first=None
    worst=(0,0)
    for t0 in range(0,AGE,512):
        X=rng.standard_normal((512,2,1024))
        for j in range(512):
            t=t0+j
            old=a.copy()
            alt=b.copy()
            local_b=a.copy()
            stock()(t,1,1,X[j:j+1],local_b,path,RELEASE)
            stock()(t,1,1,X[j:j+1],b,path,RELEASE)
            step(a,CFG,t,h,X[j:j+1])
            local=np.maximum(local,np.max(abs(a-local_b),axis=(0,2)))
            err=np.max(abs(a[0,0]-b[0,0]))
            for tol in (1e-12,1e-10,1e-8,1e-6,1e-4):
                if tol not in transitions and err>tol:
                    transitions[tol]=t+1
            if err>full:
                full=err
                worst=(t+1,err)
            p=preactivation(old[0,0],X[j])
            q=preactivation(alt[0,0],X[j])
            changed=np.argwhere((p>0)!=(q>0))
            if len(changed):
                if first is None:
                    i,k=changed[0]
                    first=(t+1,int(i),int(k),p[i,k],q[i,k],np.max(abs(old-alt)),err)
                changes.append((t+1,len(changed)))
    print('sensitive',seed,'first W delta crossings',transitions,'peak',worst,flush=True)
    print('gate disagreements steps',len(changes),'count',sum(k for _,k in changes),
          'first (step,row,gate,pre1,pre2,pre-state gap,post-W gap)',first)
    print('same-state W,m,v maximum all 8192',local,'raw replay of archived prefix',abs(a[0]-expected).max(),flush=True)
    assert local.max()<1e-11
    np.testing.assert_array_equal(a[0],expected)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--held',action='store_true')
    parser.add_argument('--n',type=int)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    stock()
    folder=HERE if args.held else CACHE
    for key,source,wk,sk in [('primary','cut.npz','initial','state'),('P6','wedge-cut.npz','W','cut'),
                             ('P7','memory-cut.npz','initial','cut'),
                             ('P8','transfer-cut.npz','initial','cut')]:
        c=np.load(folder/source)
        seeds,w,ref,ok=(c[name][:args.n] for name in ['seeds',wk,sk,'ok'])
        with ThreadPoolExecutor(max_workers=2) as pool:
            alt=np.array(list(pool.map(alternate,zip(seeds,w))))
        masks=eligible(canon(alt[:,0]))
        err=abs(alt[:,0]-ref[:,0]).max(1)
        flags=np.where(err>1e-7)[0]
        print(key,'prefixes',len(seeds),'quantiles[.5,.95,.99,max]',np.quantile(err,[.5,.95,.99,1.]))
        print('free az.tiny >1e-7',len(flags),seeds[flags],err[flags],'eligibility differences',seeds[ok!=masks],flush=True)
        for i in flags[:20]:
            diagnose(int(seeds[i]),w[i],ref[i])
        if key=='primary' and len(flags):
            names=['N','M','P','D','Db','Da']
            pf=np.load(folder/'forecast.npz')
            ft=np.load(folder/'future.npz')
            orig=ft['sums'][:,-1,[NAMES.index(k) for k in names],0]/2048
            repl=orig.copy()
            for i in flags[ok[flags]&masks[flags]]:
                j=ok[:i].sum()
                state,sums,_=post((seeds[i],alt[i],pf['bias'][j]),names)
                repl[j]=sums[-1,:,0]/2048
                print('alternative eligible cut',seeds[i],'late error N,M,P,D,Db,Da archived',orig[j],
                      'alternate',repl[j])
            print('sensitivity replacing all >1e-7 eligible cuts, N/D and N/Db original vs alternative',
                  orig[:,0].mean()/orig[:,3:5].mean(0),repl[:,0].mean()/repl[:,3:5].mean(0))
        assert np.array_equal(ok,masks)


if __name__=='__main__':
    main()
