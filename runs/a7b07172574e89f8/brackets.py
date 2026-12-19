"""One held continuation from a natural near-repeller entrance per eligible start."""
import sys
import time
from forks import *
from theory import DOSE

ARMS=('N','L+','L-','C+','C-','mL+','mL-','mD+','mD-','star+','star-','zero+','zero-')
FOCUS=(1,2,9,10,11,12)
NMAX=128

def bracket(s,t):
    z=edits(s,t)
    h=np.stack([z[NAMES.index(a)] if a in NAMES else s for a in ARMS])
    h[-4:,0,L]=np.array([STAR+DOSE,STAR-DOSE,DOSE,-DOSE])
    return h

def tasks(base,z):
    # Choose the earlier numbered source stream without comparing their future clocks.
    jobs=[]
    for n,seed in enumerate(z['seed']):
        for j,stage in enumerate(REAL):
            h=int(z['land'][n,j,2])
            if h<=H:
                pos=np.searchsorted(base['seed'],seed)
                jobs.append((n,int(seed),stage,int(base['t'][pos])+h,z['cut'][n,j,2]))
                break
    return jobs[:NMAX]

def future(job):
    n,seed,stage,t,s=job
    starts=bracket(s,t)
    gen=np.random.default_rng([seed,50,stage])
    path,_=branch(starts,t,gen,H)
    data=np.stack([clock(v,True) for v in path])
    return dict(i=np.array([n,seed,stage,t]),c=data,w=path[:,[0,1,64,512,4096,8192,H],0].copy(),
                g1=(path[:,1,1]-.9*path[:,0,1])/.1)

def forecast(job):
    n,seed,stage,t,s=job
    starts=bracket(s,t)
    gen=np.random.default_rng([seed,150,stage])
    rows=[]
    for r in range(4):
        noise=gen.standard_normal((H,26))
        z=[]
        for k in FOCUS:
            v=sim(starts[k],t,H,noise,4)
            z.append(np.r_[clock(v),v[-1,0,L]])
        rows.append(np.stack(z))
    return dict(i=np.array([n,seed,stage,t]),q=np.stack(rows))

def collect(jobs,action):
    out=[]
    table()
    start=time.process_time()
    for k in range(0,len(jobs),4):
        out.extend(parallel(action,jobs[k:k+4]))
        if len(out)%16==0 or len(out)==len(jobs):
            print(action.__name__,len(out),'of',len(jobs),'CPU',round(time.process_time()-start,3),flush=True)
    return stack(out)

if __name__=='__main__':
    jobs=tasks(*datasets())
    a=sys.argv[1]
    if sys.argv[2]=='join':
        result=cat([load(CACHE/f'{a}{n}.npz') for n in sys.argv[3:]])
        np.testing.assert_array_equal(result['i'],[v[:4] for v in jobs][:len(result['i'])])
        save(ROOT/f'{a}.npz',result)
    else:
        lo,end=map(int,sys.argv[2:4])
        save(CACHE/f'{a}{lo}.npz',collect(jobs[lo:end],forecast if a=='bracketpred' else future))
