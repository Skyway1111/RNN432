"""Exploratory matched choice control on the existing width 12 replication starts."""
import sys
import time
import numpy as np

from engine import CACHE,ROOT,iid
from study import FORK,digest,load
from paired import FIRST,ARMS,FIELDS,SIZES,scenario
from paired_report import design,pick
from report import Boot,line,div

N=SIZES[12]


def compute(i,x):
    repeat=iid(FIRST+i+2000,FORK,'P')
    v=scenario(x['state'][i],12,x['mask'][i],repeat=repeat)
    return {k:v[k] for k in ('pred','predscore','choose')}


def run(lo,hi):
    x=design(load('predict'),12)
    for i in range(lo,hi):
        t=time.process_time()
        v=compute(i,x)
        np.savez(CACHE/f'rival{i}.npz',**v)
        print('rival',i,'cpu',time.process_time()-t,digest(v)[:16],flush=True)


def merge():
    rows={}
    for i in range(N):
        with np.load(CACHE/f'rival{i}.npz') as v:
            for k,u in v.items():
                rows.setdefault(k,[]).append(u)
    a={k:np.stack(v) for k,v in rows.items()}
    np.savez_compressed(ROOT/'rival.npz',**a)
    print('rival',digest(a))


def report():
    b=Boot(N,1791015)
    x=design(load('predict'),12)
    z=design(load('test'),12)['observed'].mean(1)
    y=load('rival')
    print('Exploratory d12 iid competitor, same 128 tasks and H masks, PCG64 independent suffix +2000.')
    print('Candidates',*ARMS)
    print('rival digest',digest(y))
    for j,target in enumerate(('S','S16','acc')):
        u=FIELDS.index(target)
        actual=z[:,:,u]
        values=[]
        losses=[]
        for tag,a in (('field',x),('iid',y)):
            forecast=a['predscore'][:,:,u]
            idx=a['choose'][:,j]
            np.testing.assert_array_equal(idx,1+forecast[:,1:].argmax(1))
            print(tag,target,'choice counts',np.bincount(idx,minlength=len(ARMS)))
            values.append(pick(z,idx))
            residual=actual-forecast
            losses.append(((residual[:,1:]-residual[:,0,None])**2).mean(1))
            b.report(tag+' '+target+' selected vs plain',values[-1][:,u]-actual[:,0])
            b.report(tag+' '+target+' selected vs D+',values[-1][:,u]-actual[:,ARMS.index('D+')])
            line(tag+' '+target+' edit effects RMSE',np.sqrt(b.mean(losses[-1])))
        b.report(target+' same selection',(x['choose'][:,j]==y['choose'][:,j]).astype(float))
        line(target+' field over iid edit effect MSE reduction',1-div(b.mean(losses[0]),b.mean(losses[1])))
        for name in ('S','S16','acc','CE'):
            b.report(target+' choice field minus iid '+name,(values[0]-values[1])[:,FIELDS.index(name)])


if __name__=='__main__':
    if sys.argv[1]=='merge':
        merge()
    elif sys.argv[1]=='report':
        report()
    elif sys.argv[1]=='replay':
        v=compute(0,design(load('predict'),12))
        a=load('rival')
        for k in v:
            np.testing.assert_array_equal(a[k][0],v[k])
        print('rival 0 exact',digest(v))
    else:
        run(*map(int,sys.argv[1:]))
