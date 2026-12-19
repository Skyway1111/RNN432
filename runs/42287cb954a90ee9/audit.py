"""Independent native-coordinate score, cut check and numerical replays."""
import argparse

import numpy as np

from acquire import post
from bursts import predict
from check_training import oracle
from common import ARMS, CACHE, CORE, HERE, NAMES
from forecast import forecast


def direct(w):
    a=w[...,:2]
    d=w[...,8:]-w[...,6:8]
    signs=np.array([1.,-1.])
    R=w[...,2:6].reshape(w.shape[:-1]+(2,2))
    prev=np.maximum(signs[:,None]*a[...,None,:],0.)
    drive=prev@R.swapaxes(-2,-1)
    gates=drive+signs[:,None]*a[...,None,:]
    mask=(a.prod(-1)<0)&np.all(d*a<0,axis=-1)&np.all(gates>0,axis=(-1,-2))
    widths=(drive/abs(a[...,None,:])).sum(-1).clip(-32,32)
    return mask,np.where(((a.prod(-1)<0)&np.all(d*a<0,axis=-1))[...,None],widths,-32.)


def cut_check(w,ok):
    mask=direct(w)[0]
    np.testing.assert_array_equal(mask,ok)
    stats=np.array([oracle(q) for q in w])
    for m in [mask,~mask]:
        print('cut direct',len(w),'eligible',np.all(mask[m]),m.sum(),
              'mean error, tie mass',stats[m].mean(0),'tie-free',sum(stats[m,1]<1.e-13))


def memory_check(folder):
    import torch
    from memory import initialize
    from common import AGE
    worst=0.
    for name in ['memory','transfer']:
        p=np.load(folder/(name+'-cut.npz'))
        cut_check(p['cut'][:,0],p['ok'])
        c=p['cut'][p['ok']]
        revised=initialize(c)
        for cut,variants in zip(c,revised):
            w=torch.tensor(cut[0],requires_grad=True)
            a=w[:2]
            u=torch.tensor([[1.],[-1.]])
            z=torch.relu(torch.relu(u*a)@w[2:6].reshape(2,2).T+u*a)@(w[8:]-w[6:8])
            J=np.stack([torch.autograd.grad(t,w,retain_graph=True)[0].numpy() for t in z])
            JD=J/(np.sqrt(cut[2]/(1-.999**AGE))+1.e-8)
            component=J.T@np.linalg.solve(JD@J.T,JD@cut[1])
            delta=variants[:4,1]-cut[1]
            expected=np.array([-1,0,1,-2])[:,None]*component
            worst=max(worst,abs(delta-expected).max())
    print('P7 and P8 full ten-weight autograd of logit gaps at both ties, maximum momentum edit error',worst)
    assert worst<1.e-13


def independent(folder):
    memory_check(folder)
    cp=np.load(folder/'cut.npz')
    pf=np.load(folder/'forecast.npz')
    postdata=np.load(folder/'future.npz')
    cut_check(cp['state'][:,0],cp['ok'])
    wedge=np.load(folder/'wedge-cut.npz')
    cut_check(wedge['cut'][:,0],wedge['ok'])
    a=postdata['state'][:,-1,:,0]
    f=pf['full_weights'][:,:,-1]
    late=postdata['sums'][:,-1]
    print("late orientation-loss steps",late[:,:,14].sum())
    wa,wf=direct(a)[1],direct(f)[1]
    # Split output weights orthogonally into common and contrast rows for an independent metric.
    def norm(z):
        out=z[...,:6]**2
        mu=z[...,6:8]+z[...,8:]
        diff=z[...,6:8]-z[...,8:]
        return out.sum(-1)+(.5*(mu*mu+diff*diff)).sum(-1)
    items={}
    for name in ['D','Db','W','C0']:
        items['N/'+name]=late[:,0,0],late[:,NAMES.index(name),0]
    for label,ids,base in [('P-M',['P'],'M'),('beta',['F','L','Q','H'],'N')]:
        i=[NAMES.index(k) for k in ids]
        j=NAMES.index(base)
        diff=lambda z:z[:,i]-z[:,j:j+1]
        items[label+' ten-W']=norm(diff(f)-diff(a)).sum(1),norm(diff(a)).sum(1)
        items[label+' width']=((diff(wf)-diff(wa))**2).sum((1,2)),(diff(wa)**2).sum((1,2))
    k=2261000 if folder==HERE else 2279600
    rng=np.random.default_rng(k)
    data=np.array(list(items.values())).transpose(2,0,1)
    boot=[]
    for j in range(100):
        idx=rng.integers(len(a),size=(200,len(a)))
        z=data[idx].sum(1)
        boot.append(z[:,:,0]/z[:,:,1])
    for i,(k,(num,den)) in enumerate(items.items()):
        print('independent bootstrap',k,num.sum()/den.sum(),*np.percentile(np.concatenate(boot)[:,i],[2.5,97.5]))
    for j in range(min(3,len(a))):
        job=(int(pf['seeds'][j]),cp['state'][cp['ok']][j],pf['bias'][j])
        st,agg,blocks=post(job,list(reversed(NAMES)))
        np.testing.assert_array_equal(st[:,::-1],postdata['state'][j])
        np.testing.assert_array_equal(agg[:,::-1],postdata['sums'][j])
        np.testing.assert_array_equal(blocks,postdata['blocks'][j])
    print('Reordered all 33 branches, exact W,m,v, accumulated moments and bins on first three.')
    c=cp['state'][cp['ok']][:3]
    raw=forecast(np.repeat(c,len(CORE),0),np.tile([ARMS[k] for k in CORE],(len(c),1)))
    for key in ('weights','v','model'):
        check=raw[key].reshape((len(c),len(CORE))+raw[key].shape[1:])
        diff=abs(check-pf['full_'+key][:len(c),:len(CORE)]).max()
        print('forecast replay',key,diff)
        assert diff<1.e-9
    burst=np.load(folder/'bursts.npz')
    t=predict(folder,2,int(burst['rep']),window=float(burst['window']),
              seed0=2261001 if folder==HERE else 2279500)
    delta=abs(t['stats']-burst['stats'][:2])
    print('Subset batching versus original slow forecasts, max absolute stat difference',delta.max(),
          'max error-rate difference by arm and control',delta[...,0].max(0))
    # Keep the original slow-field batch and rerun only the first two stochastic continuations.
    import ctypes as ct
    from bursts import ARMS_D, ARMS_W
    from common import F64, SIG, decode, geometry, library
    cut=cp['state'][cp['ok']]
    x,m,v,*_=decode(cut)
    S,c,*_=geometry(x)
    init=np.column_stack([S*(c-SIG),m,v])
    trace=[]
    forecast(np.repeat(cut,3,axis=0),np.tile([ARMS[a] for a in ARMS_D],(len(cut),1)),path=trace)
    paths=np.ascontiguousarray(np.stack(trace,1).reshape(len(x),3,-1,41))
    fn=library('bursts').simulate
    fn.argtypes=[ct.c_int,ct.c_uint64,ct.c_int,F64,F64,ct.c_double,ct.c_int,ct.c_int,ct.c_int,ct.c_double,F64]
    fn.restype=None
    reps=int(burst['rep'])
    target=burst['stats'][:2]
    verify=np.zeros_like(target)
    for i,seed in enumerate(burst['seeds'][:2]):
        for j,name in enumerate(ARMS_W):
            k,b,_=ARMS[name]
            n=int(burst['controls'][j])
            q=paths[i,j if j<3 else 0]
            raw=np.zeros((reps,n,11))
            key=int(np.random.default_rng([2261001 if folder==HERE else 2279500,int(seed),j]).bit_generator.random_raw())
            fn(reps,key,len(q),q,init[i],b,512 if j==3 else 1024,n,k,float(burst['window']),raw)
            raw/=2048
            raw[...,3:5]-=raw[...,1:3]**2
            verify[i,j,:n]=raw.mean(0)
    print('Original slow-field batching, max absolute replay difference',abs(verify-target).max())
    np.testing.assert_array_equal(verify,target)
    print('Tie-process prediction exactly reproduced on two starts using full slow-field batch.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    a=p.parse_args()
    independent(HERE if a.held else CACHE)
