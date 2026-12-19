"""Separate conditional forecast error from irreducible future-batch variation."""
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import numpy as np

from engine import CACHE,draw,evolve,pairs
from experiment import N,H,RIVALS,table
from run import SPLITS,starts,block,rows,digest
from report import Stats,agree,score


def repeat(p,t,n,dev):
    i=int(p['idx'])
    code=p['rules'][1]*p['coins'][0,:,None]
    repeated=np.stack([-code,code])
    out=[]
    for r in range(n):
        def data(j):
            return np.random.default_rng([2229300+10000*dev,i,r,j])
        branches=evolve(p['state'],t,draw(data(0),N,2),repeated)
        state=evolve(branches,t+N,draw(data(1),H))
        out.append(table(pairs(*state[:,0]),i%3))
    return np.stack(out)


def report(name):
    t,_,_=SPLITS[name]
    dev=name=='dev'
    n=4 if dev else 16
    cases=[]
    for j in starts(name):
        cases.extend(rows(block(name,'forecast',j)))
    groups=[cases[:64],sorted(cases,key=lambda p:-p['cond'][0,1])[:64]]
    unique={int(p['idx']):p for group in groups for p in group}
    tick=time.process_time()
    with ThreadPoolExecutor(2) as pool:
        outcomes={i:x for i,x in zip(unique,pool.map(lambda p:repeat(p,t,n,dev),unique.values()))}
    raw=dict(idx=np.array(list(outcomes)),data=np.stack(list(outcomes.values())))
    np.savez(CACHE/f'{name}-conditional.npz',**raw)
    print('Fixed coins future redraws',len(unique),n,'seal',digest(raw),'CPU',time.process_time()-tick)
    for j,group in enumerate(groups):
        a=np.stack([outcomes[int(p['idx'])] for p in group])
        f=np.stack([p['forecast'][0] for p in group])
        d=a[:,:,0]
        v=d.var(1,ddof=1)
        power=(d**2).mean(1)
        signal=power-v
        y=d.mean(1)
        s=Stats(len(group),j,500 if dev else 20000)
        s.seed=2229301
        s.section(['First 64','Top 64 by forecast U'][j])
        s.add('mean D²',power)
        s.add('conditional signal fraction',signal,power)
        s.add('future variance / raw MSE',v,(f[:,0,None]-d)**2)
        s.add('mean forecast conditional squared bias',(f[:,0]-y)**2-v/n)
        for k,label in enumerate(RIVALS):
            z=f[:,k]
            s.add(label+' sign of mean over redraws',agree(z,y))
            s.add(label+' raw R²',(z[:,None]-d)**2,power,fn=score)
            s.add(label+' conditional R² estimate',(z-y)**2-v/n,signal,fn=score)
        s.show()
        print('i   signed forecast   mean D   experimental SD   mean U   mean U_ray')
        for p,fc,z,sd,stat in zip(group,f[:,0],y,np.sqrt(v),a.mean(1)):
            print(int(p['idx']),*['%.8f'%x for x in (fc,z,sd,stat[1],stat[4])])


if __name__=='__main__':
    report(sys.argv[1])
