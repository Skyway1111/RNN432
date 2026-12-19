"""Restartable first-entrance forecasts and independent paired native continuations."""
import sys
import time
from paths import *
from screen import UNSELECTED,END

PRIMARY=4
MODES=('polar','mean','noL','noD','Q','noOwn','noCross','zeroRoot','eraseM','staleV')
DRAWS=(8,1,5,5,20,4,4,8,5,5)
REAL=(10,11)

def forecast(job):
    seed,t,p,s=job
    draws=[]
    gen=rng(seed,100)
    for j in range(max(DRAWS)):
        z=gen.standard_normal((H,26))
        for mode,k in enumerate(DRAWS):
            if j<k:
                draws.append(clock(sim(s,t,H,z,mode)))
    return dict(seed=seed,c=np.stack(draws))

def columns(mode):
    return np.array([m for j in range(max(DRAWS)) for m,k in enumerate(DRAWS) if j<k])==mode

def observe(job):
    seed,t,p,s=job
    rows=[]
    rec=[]
    for stage in REAL:
        d,h=real_path(s,t,p,seed,stage)
        rows.append(d)
        rec.append(np.column_stack((np.full(len(h),seed),np.full(len(h),stage),h)))
    return dict(seed=seed,**stack(rows)),np.concatenate(rec)

def blind(job):
    seed,t,p,s=job
    # U uses the identical stage-1 stream up to t for aligned starts.
    path=native(s,START,WARM,rng(seed,1),True)
    a,b,c,k,l,j,d,e=path[:,0].T
    hit=int(first(a<0))
    aligned=a[0]>0 and d[0]<0 and e[0]<0
    if aligned and hit<len(a):
        # Independent stage 10 after first entry, including ineligible cuts.
        path[hit:]=native(path[hit],START+hit,WARM,rng(seed,10),True)
    u,v=episodes(path[:,0,A]<0)
    u=u[u!=0]
    info=np.array([len(u),hit,first(path[:,0,L]>1),first(path[:,0,D]>0),sustained(path[:,0,A]<0)[0]])
    return dict(seed=seed,w=path[-1,0].copy(),terminal=path[-1].copy(),cuts=info,seen=critical(path[:,0]),
                at=path[min(hit,len(a)-1),0].copy(),interval=critical(path[u,0]))

def inputs(base,action):
    keys=base['u'] if action=='blind' else base['take']
    return [(int(base['seed'][i]),int(base['t'][i]),int(base['p'][i]),
             base['base' if action=='blind' else 'z'][i]) for i in np.flatnonzero(keys)]

def collect(base,action,lo,end):
    start=time.process_time()
    table()
    jobs=inputs(base,action)
    selected=jobs[lo:end]
    rows=[]
    for k in range(0,len(selected),4):
        rows.extend(parallel(globals()[action],selected[k:k+4]))
        if len(rows)%16==0 or len(rows)==len(selected):
            print(action,lo+len(rows),'of',len(jobs),'cpu',round(time.process_time()-start,3),flush=True)
    if action=='observe':
        return dict(**stack([r[0] for r in rows]),entry=np.concatenate([r[1] for r in rows]))
    return stack(rows)

def combine(action,base,parts):
    z=cat([load(CACHE/f'{action}{i}.npz') for i in parts])
    if action=='screen':
        assert z['seed'][0]==LOW and np.array_equal(z['seed'][z['u']],np.arange(LOW,LOW+UNSELECTED))
        assert (np.diff(z['seed'])>0).all() and z['seed'][-1]<END
    else:
        assert np.array_equal(z['seed'],base['seed'][base['u'] if action=='blind' else base['take']])
    return z

def dev():
    return cat([load(CACHE/f'screen{i}.npz') for i in (DEV,DEV+16)])

if __name__=='__main__':
    action=sys.argv[1]
    pilot='dev' in sys.argv
    base=dev() if pilot else None if action=='screen' else load(ROOT/'screen.npz')
    if sys.argv[2]=='join':
        save(ROOT/(action+'.npz'),combine(action,base,sys.argv[3:]))
    else:
        lo,end=map(int,sys.argv[2:4])
        out=PILOT if pilot else CACHE
        out.mkdir(exist_ok=True)
        save(out/f'{action}{lo}.npz',collect(base,action,lo,end))
