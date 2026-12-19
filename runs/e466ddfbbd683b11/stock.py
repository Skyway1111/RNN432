"""Check numerical sensitivity to an independent optimizer and autograd implementation."""
import sys
import time
import numpy as np

from engine import CACHE,ROOT
from verify import stock
from study import CORE,load,key,digest
from report import Boot,line,avg,div
from score import cases,Record,agreement

N=32


def collect(start,stop):
    pre=load('prefix')
    for i in range(start,stop):
        t=time.process_time()
        table={key(d):stock(d,pre,i) for d in CORE}
        np.savez(CACHE/f'stock{i}.npz',**table)
        print('stock',i,time.process_time()-t,digest(table),flush=True)


def merge():
    out={key(d):[] for d in CORE}
    for i in range(N):
        with np.load(CACHE/f'stock{i}.npz') as f:
            for k in f.files:
                out[k].append(f[k])
    np.savez_compressed(ROOT/'stock.npz',**{k:np.stack(v) for k,v in out.items()})


def report():
    pre,main,truth=[load(k) for k in ('prefix','primary','stock')]
    b=Boot(N,1791050)
    c=cases('P')
    print('Stock Torch autograd from initialization, primary data and original H masks unchanged.')
    print('Same seeds and batches. Sensitivity test only.',digest(truth))
    overall=[]
    for d in CORE:
        table=[]
        q=key(d)
        for i in range(N):
            native=[pre[q+'state'][i,0],main[q+'base'][i,4],main[q+'H+'][i,2],main[q+'H-'][i,2]]
            forecast=[pre[q+'state'][i,0],pre[q+'pred'][i,4],pre[q+'H+'][i],pre[q+'H-'][i]]
            rows=[]
            for a,p,w in zip(native,forecast,truth[q][i]):
                na,pr,tr=(Record(c,r) for r in (a,p,w))
                ns,ps,ts=(r.stats[0] for r in (na,pr,tr))
                ag=agreement(pr,tr)
                rows.append([np.linalg.norm(a-w)/np.linalg.norm(w),(na.y==tr.y).mean(),
                           ns,ps,ts,tr.hit.mean(),(pr.y==tr.y).mean(),ag[4],ag[7]])
            table.append(rows)
        mat=np.array(table)
        print('d',d,'W relL2, agreement native vs stock, S native pred stock, stock acc, forecast agreement, same wrong, errors')
        for arm,v in zip(('fork','plain','H+','H-'),mat.mean(0)):
            print(arm,*np.round(v,7))
        b.report(f'd{d} S gap native vs stock abs',abs(mat[:,1,2]-mat[:,1,4]))
        b.report(f'd{d} native choice agreement vs stock',mat[:,1,1])
        b.report(f'd{d} forecast vs stock choice agreement',mat[:,1,6])
        overall.append(mat)
    s=np.stack(overall)
    native,pred,actual=(s[:,:,1,j] for j in (2,3,4))
    base=avg([b.loo(np.zeros(N),v) for v in actual])
    line('forecast S MSE reduction vs LOO width mean, stock outcomes',
         1-div(b.mean(avg((pred-actual)**2)),base))
    b.ratio('stock actual error recovered by forecast',avg(s[:,:,1,7]),avg(s[:,:,1,8]))
    delta=s[:,:,2]-s[:,:,3]
    for j,t in ((2,'native'),(3,'predicted'),(4,'stock')):
        b.report(t+' H+ minus H- S',avg(delta[:,:,j]))
    b.report('stock H+ minus H- accuracy',avg(delta[:,:,5]))
    b.report('signed effect of H stock vs native',avg(.5+.5*np.sign(delta[:,:,2]*delta[:,:,4])))
    b.report('signed effect of H stock vs forecast',avg(.5+.5*np.sign(delta[:,:,3]*delta[:,:,4])))


if __name__=='__main__':
    if sys.argv[1]=='merge':
        merge()
    elif sys.argv[1]=='report':
        report()
    else:
        collect(*map(int,sys.argv[1:]))

