"""Descriptive pooling of four opened Gaussian tests. The first remains primary."""
from time import process_time
import numpy as np
from data import CACHE, END, choices, normal, weights
from fit import ARCHIVE, predict, read
from learn import scores
from stats import counts, header, row
from trades import strict


def examples(x, y, pred):
    j = ARCHIVE.index('example')
    a = x.argsort(1)[:,-2]
    t = y[j]
    p,q,s = (pred[key][j] for key in ('P','T','S'))
    print('ARC example, PCG64 1767000. First row per event. Zero-based row, task, net, P, T, S.')
    for event,mask in (
        ('exact wrong',(t!=a)&(t==p)),
        ('different wrong',(t!=a)&(p!=a)&(t!=p)),
        ('missed error',(t!=a)&(p==a)),
        ('false alarm',(t==a)&(p!=a)),
        ('T alone vs P',(t!=a)&(p!=t)&(t==q)),
        ('P alone vs T',(t!=a)&(p==t)&(t!=q)),
    ):
        k = np.flatnonzero(mask)[0]
        assert t[k]==strict(weights('example'),x[k:k+1])[0]
        print('sample', event, k,a[k],t[k],p[k],q[k],s[k],x[k].tolist())


def pool():
    header()
    seeds = (1767000,1767001,1769000,1769001,1769100,1769101,1769200,1769201)
    print('descriptive only PCG64',seeds,'each n=65536')
    x = np.vstack([normal(seed,65536) for seed in seeds])
    a = x.argsort(1)[:,-2]
    base = 131072
    keys = ('P','T','S')
    with np.load(CACHE/f'test-{END}.npz') as old:
        pred = {key:old[key] for key in keys}
        y = old['y']
        np.testing.assert_array_equal(a[:base],old['answer'])
    examples(x[:65536],y[:,:65536],{k:p[:,:65536] for k,p in pred.items()})
    rest = x[base:]
    y = np.hstack([y,np.stack([choices(weights(m),rest) for m in ARCHIVE])])
    for k in keys:
        z = np.stack([predict('main',m,END,k,rest).argmax(1) for m in ARCHIVE])
        pred[k] = np.hstack([pred[k],z])
    u = np.sort(x,1)[:,-3:]
    near = np.diff(u,axis=1).min(1)<.1
    multi = u[:,1]>0
    for k in keys:
        for i,m in enumerate(ARCHIVE):
            c,w = read('main',m,END,k)
            b = scores(x[~multi],'B',c,w[:2000]).argmax(1)
            np.testing.assert_array_equal(b,pred[k][i,~multi])
    print('0/1 positive restricted to B coefficients reproduces every P/T/S decision')
    for tag,mask in (('all',np.ones(len(x),bool)),('0-1 positive',~multi),
                     ('2+ positive near',multi&near),('2+ positive far',multi&~near)):
        r = {}
        for k,p in pred.items():
            counts(tag+' '+k,y[:,mask],a[mask],p[:,mask])
            r[k] = row(tag+' '+k,y,a,p,mask,True)
        for k in keys[1:]:
            for q in ('A','R','Q'):
                print('combined',tag,k+'-P',q,(r[k][q]-r['P'][q]).show())


if __name__=='__main__':
    start = process_time()
    pool()
    print('pool CPU',round(process_time()-start,3))
