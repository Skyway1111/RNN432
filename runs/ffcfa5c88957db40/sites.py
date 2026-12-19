"""Secondary diagnostics on the locked non-input edge and signed forecasts."""
from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np

from engine import pairs
from experiment import ARMS,PAIRS
from report import Stats,agree,sign,D,U,V,JUMP
from run import SPLITS,block,starts


def transfer(i,left,right):
    a,b=PAIRS[int(i)%3]
    changed=np.broadcast_to(left,(28,32)).copy()
    changed[np.arange(28),np.arange(4,32)]=right[4:]
    table=pairs(left,changed).sum((1,2))
    return table[:,b,a]-table[:,a,b]


def measure(iw):
    i,w=iw
    return np.stack([transfer(i,left,right) for left,right in w[:,:,1]])


def load(name):
    data=[]
    with ThreadPoolExecutor(2) as pool:
        for j in starts(name):
            p=block(name,'forecast',j)
            o=block(name,'observe',j)
            effects=np.stack(list(pool.map(measure,zip(p['idx'],o['weights']))))
            np.testing.assert_allclose(np.take_along_axis(effects,p['edges'][:,:,:1]-4,axis=2)[:,:,0],
                                       o['edge'][:,:,0,2],atol=1.e-13)
            data.append(dict(truth=effects,delta=p['delta'][:,:,4:],w=p['w'][:,4:],g=p['current'][:,4:],
                             t=p['target'][:,4:],idx=p['edges'][:,:,0]-4,
                             actual=(o['weights'][:,:,1,1]-o['weights'][:,:,0,1])[:,:,4:],
                             D=o['paired'][:,:,1,D],atom=o['paired'][:,:,1,JUMP],
                             f=p['forecast'][:,:,0],prog=p['armD'][:,0],arms=o['allpost'][:,:,D],
                             arc=p['mass'][:,0,1,:],pair=p['idx']%3,paired=o['paired'][:,:,1,:]))
    return {k:np.concatenate([d[k] for d in data]) for k in data[0]}


def report(name,draws=20000):
    t,_,n=SPLITS[name]
    p=load(name)
    s=Stats(n,t,draws)
    truth=p['truth']
    y=p['D']
    sensitivity=p['t'][:,None]
    predicted=p['delta']*sensitivity
    actual=p['actual']
    oracle=abs(truth).max(2)
    nonzero=oracle>1.e-12
    z=np.abs(truth)
    print('Exploratory all 28 transfers',name,'pairs with any measurable direct effect',
          int(nonzero.sum()),'of',nonzero.size)
    s.section('Which non-input coordinate changes the most target decisions on its own?')
    for label,score in [('e',predicted),('predicted Δw',p['delta']),('largest |forecast weight|',p['w'][:,None]),
                        ('current G',p['g'][:,None]),('terminal G',sensitivity),
                        ('actual Δw',actual),('actual Δw × predicted terminal G',actual*sensitivity)]:
        idx=np.broadcast_to(abs(score).argmax(2),y.shape)
        if label=='e':
            np.testing.assert_array_equal(idx,p['idx'])
        v=np.take_along_axis(z,idx[:,:,None],axis=2)[:,:,0]
        rank=1+(z>v[:,:,None]+1.e-12).sum(2)
        s.add(label+' top (any within 1e−12, no-effect misses)',(rank==1)&nonzero)
        s.add(label+' top three',(rank<=3)&nonzero)
        s.add(label+' pooled |D| / oracle',v,oracle)
    s.add('e mean |D| / random site average',np.take_along_axis(z,p['idx'][:,:,None],axis=2),z)
    s.add('all direct |D| sum / joint |D|',z.sum(2),abs(y))
    s.add('all direct signed sum MAE / joint |D|',abs(truth.sum(2)-y),abs(y))
    s.add('all sites sign agreement vs predicted transfer',agree(truth,predicted))
    s.add('all sites sign weighted by actual |D|',z*agree(truth,predicted),z)
    s.section('Same first-panel coin path. Project all signed changes on the A forecast sign.')
    d=p['arms']*sign(p['f'][:,:1])
    for j,k in enumerate(ARMS):
        s.add(f'{k} projection',d[:,j])
        if j!=1:
            s.add(f'A−{k} projection',d[:,1]-d[:,j])
    pair=p['pair']
    u=p['arc'][np.arange(n),pair]
    v=p['arc'].sum(1)-u
    s.add('arc covariance forecast U / observed A',u,p['paired'][:,:,U])
    s.add('arc covariance forecast V / observed A',v,p['paired'][:,:,V])
    s.show()


if __name__=='__main__':
    report(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 20000)
