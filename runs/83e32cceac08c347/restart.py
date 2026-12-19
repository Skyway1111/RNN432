"""Exploratory independent check of the accuracy increase after single-layer swaps."""
import audit
from leaders import challenge,leader
from primary import Table
import numpy as np
import sys


def read(k,v):
    with np.load(audit.ROOT/(k+'.npz')) as z:
        return z[v]


def evaluate(n,rows):
    base = slice(312,312+n)
    z = read('swapped','w')[:n,:,-1]
    a,b = (read('weights',k)[base][:,[1,3,0]] for k in ('a','b'))
    w = np.concatenate([z,a,b],1)
    x = np.random.default_rng(1896700).standard_normal((rows,10))
    m,y,h = x.argsort(1)[:,[-1,-2,-3]].T
    high = (m>=8)&(y<8)
    low = (m<8)&(y<8)
    idx = np.arange(rows)
    gap = np.minimum(x[idx,m]-x[idx,y],x[idx,y]-x[idx,h])
    near = gap<=np.median(gap)
    trial = challenge(1896701,128)
    data = []
    for i in range(0,n,8):
        v = w[i:i+8]
        _,c = audit.check(v,(x[:2048].copy(),x,np.zeros((len(x),16))))
        np.testing.assert_array_equal(c[...,0],c[...,1])
        np.testing.assert_array_equal(c[...,0],c[...,2])
        q = c[...,0]
        ok = q==y
        old = q==m
        third = q==h
        lower = ~(old|ok|third)
        leaders = np.array([[leader(s,trial)[[0,1,2,3,4]].mean(-1) for s in r] for r in v])
        correct = [ok.mean(-1)]+[ok[:,:,l].mean(-1) for l in [low,high,y>=8,near,~near]]
        errors = [p.mean(-1) for p in (old,third,lower)]
        data.append(np.concatenate((np.stack(correct+errors,-1),leaders),2))
    return np.concatenate(data)


def emit(raw):
    t = Table()
    v = [raw[:,j:j+2].mean(1) for j in (0,2,4,6,9)]
    p,q,r,a,b = v
    untreated = (raw[:,8]+raw[:,11])/2
    pool = .5*(a+b)
    print('Means on same 72 starts, order by branch')
    print('Accuracy, old-old, high, new target, near, far, max error, third error, lower error, six, LL, high, choose max LL, choose old second high')
    for k,x in zip(('intact','crossR','crossO','E_A','E_B','N_AB'),v+[untreated]):
        print(k,x.mean(0).round(6))
    print('Intact fresh suffix minus independent E continuations')
    t('accuracy',p[:,0]-pool[:,0])
    for k,x in zip(('crossR','crossO'),(q,r)):
        print(k,'minus intact matched correction')
        delta = x-p
        for name,u in zip(('accuracy','old-old','old-high','recent','near','far','max','third','lower','six','LL','high','LL-alt','high-alt'),delta.T):
            t(name,u)
        print('quantiles and number with improvement',np.quantile(delta[:,0],[0,.25,.5,.75,1]),(delta[:,0]>0).sum())
        t('accuracy vs E in A/B',x[:,0]-pool[:,0])
        t('accuracy vs N in A/B',x[:,0]-untreated[:,0])
    t('O minus R accuracy',r[:,0]-q[:,0])


if __name__=='__main__':
    if sys.argv[1]=='test':
        data = evaluate(8,2048)
        assert data.shape==(8,12,14)
        print('Pilot',data.shape)
    else:
        assert sys.argv[1]=='all'
        emit(evaluate(72,65536))
