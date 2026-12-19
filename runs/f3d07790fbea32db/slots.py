"""Swap two lower values or redraw one while keeping the same three leaders."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri
from data import END, choices, digest, weights
from fit import ARCHIVE, predict
from challenge import signs
from stats import Est, ratio


def views(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,10))
    order = x.argsort(1)
    leaders = order[:,7:]
    i,j = rng.permuted(order[:,:7],axis=1)[:,:2].T
    r = np.arange(n)
    swap = x.copy()
    swap[r,i],swap[r,j] = x[r,j],x[r,i]
    redraw = x.copy()
    redraw[r,i] = ndtri(rng.random(n)*ndtr(x[r,leaders[:,0]]))
    assert np.array_equal(np.sort(x,1),np.sort(swap,1))
    for v,k in ((swap,2),(redraw,1)):
        assert np.array_equal(v.argsort(1)[:,7:],leaders)
        assert np.all((x!=v).sum(1)==k)
    crosses = ((leaders-i[:,None])*(leaders-j[:,None])<0).any(1)
    return np.stack([x,swap,redraw]),abs(i-j),crosses


def by_distance(name, p, lag, cross):
    changed = p[:,0]!=p[:,1]
    delta = []
    for d in (2,3,4):
        across = ratio(changed,w=(lag==d)&cross)
        within = ratio(changed,w=(lag==d)&~cross)
        delta.append(across-within)
        print('distance',name,d,'across',across.show(),'within',within.show())
    result = Est(np.mean([v.v for v in delta]), np.mean([v.influence for v in delta],0))
    print('lag-adjusted crossing difference',name,result.show())


def run(dev):
    seeds,n = ((1779994,),4096) if dev else ((1769300,1769301),65536)
    parts = list(zip(*(views(s,n) for s in seeds)))
    x,lag,cross = np.concatenate(parts[0],1),np.concatenate(parts[1]),np.concatenate(parts[2])
    print('PCG64',seeds,'rows per seed',n,'sha16',digest(x),'lag x crossing counts',
          np.bincount(2*lag+cross).reshape(-1,2))
    v = x.reshape(-1,10)
    names = ('s0',) if dev else ARCHIVE
    pred = {}
    if not dev:
        for key in ('P','T','S','Wide','U'):
            pred[key] = np.stack([predict('main',m,END,key,v).argmax(1).reshape(x.shape[:2])
                                  for m in names])
        donor = predict('main','s0',END,'P',v).argmax(1).reshape(x.shape[:2])
        pred['donor'] = np.broadcast_to(donor,pred['P'].shape)
    y = np.stack([choices(weights(m),v).reshape(x.shape[:2]) for m in names])
    if dev:
        pred = {'P':y, 'T':y[:,[0,2,1]]}
    for k,label in enumerate(('swap','one'),1):
        net = y[:,[0,k]]
        print(label,'teacher changes',np.count_nonzero(net[:,0]!=net[:,1]),
              'of',net[:,0].size,ratio(net[:,0]!=net[:,1]).show())
        if k==1:
            by_distance('teacher',net,lag,cross)
        rates = {}
        for name,p in pred.items():
            q = p[:,[0,k]]
            rates[name] = signs(net,q)
            if dev and name=='P':
                assert rates[name]['G'].v==rates[name]['exact'].v==1
            print(label,name,'changes',ratio(q[:,0]!=q[:,1]).show())
            for key,e in rates[name].items():
                print(label,name,key,e.show())
            if name!='P':
                for key in ('G','gap'):
                    print(label,name+'-P',key,(rates[name][key]-rates['P'][key]).show())
            if k==1:
                by_distance(name,q,lag,cross)


if __name__=='__main__':
    start = process_time()
    run(sys.argv[1]=='dev')
    print('slots CPU',round(process_time()-start,3))
