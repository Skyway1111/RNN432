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


def independent(folder):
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
    np.testing.assert_array_equal(t['stats'],burst['stats'][:2])
    print('Tie-process prediction exactly reproduced on two starts.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    a=p.parse_args()
    independent(HERE if a.held else CACHE)
