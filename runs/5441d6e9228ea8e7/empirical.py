"""Direct losses of the optimized iid competitors and the effect of sharing a bank."""
from time import process_time
import sys

import numpy as np
from controls import iid, bank
from fast import CAPS, DIR
from measure import tile
from study import weights, N


def acquire(quick):
    ws=weights().reshape(-1,432)
    if quick: ws=ws[:4]
    hits=np.empty((len(ws),4,10),np.int32)
    ns=[]
    for j,cap in enumerate(CAPS):
        with np.load(DIR/f'clock0_{j}.npz') as z: nf,nb,no=z['grant'][0]
        assert no>=nb
        ns.append([nf]+[no]*9)
        state=lambda k:np.random.default_rng(5469700+10*j+k).bit_generator.random_raw(32)
        sf,sb=state(0),state(1)
        banks=[bank(ws[0],no,state(k))[1] for k in range(2,10)]
        for i,w in enumerate(ws):
            hits[i,j,0]=iid(5,w,nf,sf,tile=tile(nf,0))[1]
            hits[i,j,1]=iid(6,w,no,sb,bank(w,no,sb)[1],tile(no,2))[1]
            for k,buf in enumerate(banks,2):
                hits[i,j,k]=iid(6,w,no,sb,buf,tile(no,2))[1]
        assert ((hits[:,j]>=0)&(hits[:,j]<=ns[-1])).all()
        print(cap,nf,no,"cpu",process_time(),flush=True)
    if not quick: np.savez_compressed(DIR/'iid.npz',hits=hits,n=ns)


def score():
    with np.load(DIR/'truth.npz') as z: p=z['hits'].sum(-1)/N
    with np.load(DIR/'forecast.npz') as z: h=z['est'][:,1,...,0]
    with np.load(DIR/'iid.npz') as z: y=z['hits']/z['n']; n=z['n']
    v=p*(1-p)*N/(N-1)
    risk=((y.reshape(len(p),2,4,10)-p[:,:,None,None])**2-v[:,:,None,None]/N).mean(0)
    theory=v.mean(0)[:,None,None]/n
    h_loss=((h-p[:,None,:])**2-v[:,None,:]/N).mean(0).T
    print('realized over expected iid loss, fresh/independent sorted/8 fixed sorted banks',
          np.round((risk/theory).mean((0,1)),5))
    print("H over measured iid loss",np.round((h_loss[...,None]/risk).mean((0,1)),5))
    print("H over measured fresh and independently sorted by scale then cap",
          np.round(h_loss[...,None]/risk[:,:,:2],5))


if __name__=='__main__':
    if 'score' in sys.argv: score()
    else: acquire('quick' in sys.argv)
