"""Post hoc. Replay panels 0 and 1 to compare independent learners after longer restoration."""
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import numpy as np

from engine import CACHE,draw,evolve,pairs
from experiment import H,N,stream,table
from report import U,V,RAY,Stats,select
from run import SPLITS,block,rows,starts,digest

STOPS=(H,256,1024)


def one(args):
    name,p,o=args
    dev=name=='dev'
    t=SPLITS[name][0]
    i=int(p['idx'])
    est=[]
    for r in range(2):
        if r==0:
            w=o['allstates'][:,:2]
        else:
            code=p['coins'][r,:,None]*p['rules'][:2]
            x=draw(stream(2226000,i,t,r,0,dev),N,2)
            w=evolve(p['state'],t,x,np.stack([-code,code]))
        rng=stream(2226000,i,t,r,1,dev)
        x=draw(rng,H)
        if r:
            w=evolve(w,t+N,x)
        np.testing.assert_array_equal(w[:,:,0],o['weights'][r,:,:2])
        panel=[]
        prev=H
        for stop in STOPS:
            while prev<stop:
                n=min(128,stop-prev)
                w=evolve(w,t+N+prev,draw(rng,n))
                prev+=n
            panel.append(w[:,:,0])
        est.append(np.stack(panel))
    a,b=est
    paired=table(pairs(np.stack([a[:,0],b[:,0]]),np.stack([a[:,1],b[:,1]])),i%3)
    np.testing.assert_allclose(paired[:,1],o['later'][:2,:2],atol=1.e-12)
    np.testing.assert_allclose(paired[0,2],o['last'],atol=1.e-12)
    indep=table(pairs(a[:,:,None],b[:,None,:]),i%3).mean((1,2))
    return np.stack([paired.mean(0),indep])


def run(name,limit):
    start=time.process_time()
    records=[]
    with ThreadPoolExecutor(2) as pool:
        for j in starts(name):
            if len(records)>=limit:
                break
            p,o=(rows(block(name,s,j)) for s in ('forecast','observe'))
            records.extend(pool.map(one,[(name,a,b) for a,b in zip(p,o)]))
            print('starts',len(records),'CPU',round(time.process_time()-start,3),flush=True)
    data=np.stack(records)
    out=dict(restore=data)
    print('Restoration seal',digest(out))
    np.savez(CACHE/f'{name}-restore.npz',**out)
    s=Stats(len(data),0,20000 if name=='primary' else 500)
    s.seed=2229400
    for k,kind in enumerate(('complementary','independent')):
        s.section(kind+' first two panels, starts '+str(len(data)))
        for j,stop in enumerate(STOPS):
            n,a=data[:,k,j].transpose(1,0,2)
            s.add(f'+{stop} N U',n[:,U])
            s.add(f'+{stop} A U',a[:,U])
            s.add(f'+{stop} A/N U',a[:,U],n[:,U])
            s.add(f'+{stop} A minus N U',a[:,U]-n[:,U])
            s.add(f'+{stop} A/N U outside rays',a[:,U]-a[:,RAY],n[:,U]-n[:,RAY])
            s.add(f'+{stop} A/N V',a[:,V],n[:,V])
            s.add(f'+{stop} A/N selectivity',a[:,U],a[:,V],n[:,U],n[:,V],fn=select)
    s.show()


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
