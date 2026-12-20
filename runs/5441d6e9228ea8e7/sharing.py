"""Conditional on 384 known development copies, how much does the shared layout matter?"""
import sys
from time import process_time

import numpy as np
from fast import h, CAPS, DIR, pack, all_points, run
from measure import med
from study import weights,D,N
from report import write

IX=(np.arange(6)[:,None]*D+np.arange(32)).ravel()


def predict(quick):
    ws=weights()[IX]
    ix=IX
    if quick: ws,ix=ws[:2],ix[:2]
    with np.load(DIR/'forecast.npz') as z: fixed=z['est'][ix,0,:,:,:2]
    n=1 if quick else 32
    values=np.empty((1+n,len(ws),4,2,2))
    for m,seed in enumerate([5462000,*range(5469800,5469800+n)]):
        for j,cap in enumerate(CAPS):
            e,l=map(pack,h.layout(cap,seed))
            p=pack(all_points(cap,seed))
            for i,pair in enumerate(ws):
                for s,w in enumerate(pair):
                    values[m,i,j,s]=h.combine(*run(w,e,l)[1])[0],run(w,p)[1][0,0]
        if m==0: np.testing.assert_array_equal(values[0],fixed)
        if m%4==0: print("grid index",m,"cpu",process_time(),flush=True)
    if not quick: np.savez_compressed(DIR/'sharing.npz',values=values)


def score():
    with np.load(DIR/'truth.npz') as z: p=z['hits'][IX].sum(-1)/N
    with np.load(DIR/'sharing.npz') as z: a=z['values']
    n=[]
    t=[]
    for j in range(4):
        with np.load(DIR/f'clock0_{j}.npz') as z:
            grant=z['grant'][:2]
            n.append(np.stack((grant[:,0],grant[:,1:].max(1)),1))
            t.append(med(z['t'][...,0])[:2])
    n=np.stack(n)
    t=np.stack(t)
    v=p*(1-p)*N/(N-1)
    e=a-p[:,None,:,None]
    risk=(e**2-v[:,None,:,None]/N).mean(1)
    unit=risk/v.mean(0)[:,None]
    ratio=(unit[...,None]*n[:,None]).mean((1,2)).reshape(len(a),4)
    prod=(risk[...,0]/risk[...,1]*(t[:,0]/t[:,1])[:,None]).mean((1,2))
    offset=(e.mean(1)**2/v.mean(0)[:,None]*(CAPS//2880)[:,None,None]).mean((1,2))
    table=np.column_stack([ratio,prod,offset])
    print('H/fresh, H/bank, P/fresh, P/bank, H/P time product, squared common offsets in nominal units')
    print('original layout',table[0])
    print('new mean',table[1:].mean(0),'p10/50/90',np.quantile(table[1:],[.1,.5,.9],0))
    print('new below 1',np.sum(table[1:,:5]<1,axis=0))
    write('sharing.tsv','seed H_fresh H_bank P_fresh P_bank HP_product H_offset P_offset',
          [[seed,*row] for seed,row in zip([5462000,*range(5469800,5469832)],table)])


if __name__=='__main__':
    if 'score' in sys.argv: score()
    else: predict('quick' in sys.argv)
