"""Fresh post-landmark interventions with common random numbers by start and source stage."""
import sys
import time
from base import *
from paths import LAND,H,support,clock,episodes,crossing,sustained,long_signs
from theory import NAMES,edits,impulses,DOSE,SQ2,zero_pressure
from jobs import REAL

TIMING=('N','own8','late8','cross8','tapeLate','reverse','tapeL','tapeK','tapeC')
ALL=TIMING+NAMES[1:]
CROSS=('N','C0','reverse','tapeE','tapeL','tapeC','mean','reverseOrder')
FRESH=(20,21)

def fork_info(path):
    a,b,c,k,l,j,d,e=path[:,0].T
    u,v=episodes(a<0)
    t,h=first(l>1),first(d>0)
    return np.array([crossing(min(65,t),min(65,h),65),t,h,min(v[0],64)==64,
                     support(path[64,0]),a[1]<0,len(u),first((d>0)&(a<0)),
                     first(a>=0),sustained(a<0)[0],crossing(t,h,len(a))])

def raw(states,t,gen):
    modes=list(range(9))+[0]*(len(states)-1)
    starts=np.concatenate([np.repeat(states[:1],8,axis=0),states])
    path,dose=branch(starts,t,gen,512,modes,8)
    return path,dose[:,:9]

def swap(job):
    i,seed,stage,t,p,s=job
    arms=edits(s,t)
    rows=[]
    for j in FRESH:
        path,dose=raw(arms,t,np.random.default_rng([seed,j,stage]))
        rows.append(dict(g1=(path[:,1,1]-.9*path[:,0,1])/.1,
                         w=path[:,[0,1,8,64,512],0].copy(),c=np.stack([fork_info(h) for h in path]),dose=dose))
    return dict(i=i,**stack(rows))

def predict(job):
    i,seed,stage,t,p,s=job
    arms=edits(s,t)
    first,future=impulses(arms,t)
    gen=np.random.default_rng([seed,110,stage])
    trials=[]
    for r in range(20):
        z=gen.standard_normal((64,26))
        paths=[sim(s,t,64,z,k) for k in (4,10,11,12)]
        paths.extend(sim(x,t,64,z,4) for x in arms[1:])
        trials.append(np.stack([fork_info(h) for h in paths]))
    return dict(i=i,w=arms[:,0],m=arms[:,1],one=first,future=future,q=np.stack(trials).astype(np.int16))

def timing(job):
    i,seed,stage,t,p,s=job
    rows=[]
    for j in FRESH:
        path,dose=raw(s[None],t,np.random.default_rng([seed,j,stage]))
        rows.append(dict(g1=(path[:,1,1]-.9*path[:,0,1])/.1,
                         w=path[:,[0,1,8,64,512],0].copy(),c=np.stack([fork_info(h) for h in path]),dose=dose))
    return dict(i=i,**stack(rows))

def pressure(job):
    i,seed,stage,t,p,s=job
    gen=np.random.default_rng([seed,120,stage])
    forecast=[]
    for j in range(24):
        z=gen.standard_normal((1024,26))
        forecast.append(long_signs(sim(s,t,1024,z,0)))
    return dict(i=i,q=np.stack(forecast))

def clockD(path):
    a,b,c,k,l,j,d,e=path[:,0].T
    u,v=episodes(d>0)
    return [first(d>0),sustained(d>0)[0],len(u),(d[:96]>0).sum(),(a[:96]<0).sum(),
            first(-a*c/b>1),first((a<0)&(d>0)),first(l<1)]

def test_pressure(s,t,seed,stage,j):
    modes=(0,9,10,11,12,13)
    gen=lambda:np.random.default_rng([seed,j,stage])
    path,dose=branch(np.repeat(s[None],6,axis=0),t,gen(),1024,modes,96)
    tape=dose[1,:96]
    controls=np.stack([np.full(96,tape.mean()),tape[::-1]])
    comp,dc=branch(np.repeat(s[None],2,axis=0),t,gen(),1024,[14,14],96,controls)
    path=np.concatenate([path,comp])
    return dict(w=path[:,[0,16,64,96,192,512,1024],0].copy(),c=np.stack([clockD(v) for v in path]),
                dose=np.concatenate([dose,dc])[:,:96])

def release(job):
    i,seed,stage,t,p,s=job
    return dict(i=i,**stack([test_pressure(s,t,seed,stage,j) for j in (30,31)]))

def design(base,z,action):
    ind=np.where(base['take'])[0]
    np.testing.assert_array_equal(base['seed'][ind],z['seed'])
    which={'swap':range(5),'predict':range(5),'timing':[5],'pressure':[6],'release':[7]}[action]
    tasks=[]
    for n,i in enumerate(ind):
        seed=int(z['seed'][n])
        for j,stage in enumerate(REAL):
            done=set()
            for k in which:
                lag=int(z['land'][n,j,k])
                if lag>H or lag in done:
                    continue
                done.add(lag)
                key=[n,j,k,lag,seed,stage]
                tasks.append((key,seed,stage,int(base['t'][i])+lag,int(base['p'][i]),z['cut'][n,j,k]))
    return tasks

def collect_forks(base,z,action,lo,end):
    start=time.process_time()
    table()
    tasks=design(base,z,action)
    rows=[]
    selected=tasks[lo:end]
    for i in range(0,len(selected),8):
        rows.extend(parallel(globals()[action],selected[i:i+8]))
        if len(rows)%64==0 or len(rows)==len(selected):
            print(action,lo+len(rows),'of',len(tasks),'cpu',round(time.process_time()-start,3),flush=True)
    if not rows:
        return dict(i=np.empty((0,6),dtype=int))
    return stack(rows)

def datasets(pilot=False):
    if pilot:
        from jobs import dev
        return dev(),cat([load(CACHE/f'observe{i}.npz') for i in (0,2)])
    return load(ROOT/'screen.npz'),load(ROOT/'observe.npz')

if __name__=='__main__':
    action=sys.argv[1]
    pilot='dev' in sys.argv
    base,z=datasets(pilot)
    if sys.argv[2]=='join':
        data=cat([load(CACHE/f'{action}{i}.npz') for i in sys.argv[3:]])
        np.testing.assert_array_equal(data['i'],[t[0] for t in design(base,z,action)])
        save(ROOT/(action+'.npz'),data)
    else:
        lo,end=map(int,sys.argv[2:4])
        dest=CACHE/f'{action}{lo}.npz'
        save(dest,collect_forks(base,z,action,lo,end))
