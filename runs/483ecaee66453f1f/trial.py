"""Held innovations never enter the window selector or the forecast."""
import numpy as np

from model import (A,B,C,K,L,J,D,E,WARM,matched,native,pulse,rng,variant)
from record import boundary,episodes,events,balance,first
from geometry import regions,support

NATURAL=('N','offNeg','offPos','lag8','lead8','lagL','lagK','mirror','phase','signs','average')
TIMED=('R','O','F','Fmask','middle','Rmask','Omask','Rkick','Okick','other','self')
PAIR=('both','swap','sourceL','sourceK','C','mC','C+mC','A','mA','A+mA','moments','clear',
      'freeze','noC','noCross','sign','amplitude','mOnly','vOnly','sameDepth','matched',
      'x.85','x.95','x1.05','x1.2','x1.4','x1.8','x2.5','mask64','mask192','B+','B-','K+','K-','sameR','sameO','mCnoC','mCfreeze','clearC','mCnoCross','raw16','raw32')
FACTORS=np.array([.85,.95,1.,1.05,1.2,1.4,1.8,2.5])
POS=('both','swap','C','mC','C+mC','A+mA','freeze','matched','B+','B-','K+','K-','raw16','raw32','sameR','sameO')


def arm_record(path,p):
    w=path[:,0]
    a,b,c,k,l,j,d,e=w.T
    neg=(a<0)
    enter=np.flatnonzero(neg & ~np.r_[False,neg[:-1]])
    return np.array([a[0]<0,(a[:17]<0).all(),(a[:65]<0).all(),a[64]<-.01,
                     first(a>=0),first((a<0)&(d>0)),first(c>0),np.mean(c[:16]),
                     (c[:16]>0).mean(),support(regions(w[-1],p))==3,
                     len(enter),enter[1] if len(enter)>1 else len(w),
                     min(a[:17]),max(a[:17])])


def pair_run(seed,p,z,ts,dose,stage):
    """Paired onset states, same post-onset stream for coefficient exchange."""
    xy=rng(seed,stage+5).standard_normal((512,2,1024))
    common,amount=matched(z,ts,xy,dose)
    splits={name:matched(z,ts,xy,dose,mode=k) for name,k in zip(('B+','B-','K+','K-'),(1,-1,2,-2))}
    base=[pulse(s,t,xy,dose) for s,t in zip(z,ts)]
    records=np.empty((2,len(PAIR),14))
    weights=np.empty((2,len(POS),8))
    energy=np.empty((2,11))
    tape=np.empty((2,16,3))
    for i,(s,t) in enumerate(zip(z,ts)):
        other=z[1-i]
        path,log=base[i]
        swapped,log2=pulse(s,t,xy,dose,mode=4,tape=base[1-i][0][:128,0,C])
        tape[i]=np.c_[path[:16,0,C],swapped[:16,0,C],log2[:16,1]]
        energy[i]=[np.linalg.norm(log[:,0]),np.abs(log[:,0]).sum(),np.linalg.norm(log2[:,1]),
                   np.linalg.norm(amount),np.max(abs(log[:,0])),np.linalg.norm(log[:16,0]),
                   np.linalg.norm(log2[:,2]),path[0,0,A],path[0,0,C],
                   np.linalg.norm(splits['B+'][1]),np.linalg.norm(splits['K+'][1])]
        for index,name in enumerate(PAIR):
            if name=='both':
                arm=path
            elif name in splits:
                arm=splits[name][0][i]
            elif name in ('raw16','raw32'):
                length=int(name[3:])
                arm=pulse(s,t,xy,dose,duration=length,mode=12,tape=base[0][1][:,2])[0]
            elif name in ('sameR','sameO'):
                donor=int(name=='sameO')
                arm=path if i==donor else pulse(s,t,xy,dose,mode=12,tape=base[donor][1][:,2])[0]
            elif name=='matched':
                arm=common[i]
            elif name=='swap':
                arm=swapped
            elif name.startswith('source'):
                mode=5 if name=='sourceL' else 6
                arm=pulse(s,t,xy,dose,mode=mode,tape=log2[:,1])[0]
            elif name in ('sign','amplitude'):
                mode=10 if name=='sign' else 11
                arm=pulse(s,t,xy,dose,mode=mode,tape=base[1-i][0][:128,0,C])[0]
            elif name in ('freeze','noC','noCross','mOnly','vOnly'):
                mode={'freeze':8,'noC':7,'noCross':9,'mOnly':2,'vOnly':3}[name]
                arm=pulse(s,t,xy,dose,mode=mode)[0]
            elif name=='sameDepth':
                arm=pulse(s,t,xy,s[0,A]+dose-z[:,0,A].mean())[0]
            elif name.startswith('x'):
                arm=pulse(s,t,xy,dose*float(name[1:]))[0]
            elif name.startswith('mask'):
                arm=pulse(s,t,xy,dose,duration=int(name[4:]))[0]
            else:
                u=s.copy()
                if name in ('mCnoC','mCfreeze','mCnoCross'):
                    u[1,C]=other[1,C]
                elif name=='clearC':
                    u[1,C]=0
                elif name=='moments':
                    u[1:]=other[1:]
                elif name=='clear':
                    u[1,[A,C]]=0.
                else:
                    for key in name.split('+'):
                        loc=(int(key.startswith('m')),A if key[-1]=='A' else C)
                        u[loc]=other[loc]
                mode={'mCnoC':7,'mCfreeze':8,'mCnoCross':9}.get(name,1)
                arm=pulse(u,t,xy,dose,mode=mode)[0]
            records[i,index]=arm_record(arm,p)
            if name in POS:
                weights[i,POS.index(name)]=arm[-1,0]
    return dict(pair=records,pe=energy,pw=weights,tape=tape,frontier=boundary(z,ts))


def dose_stats(d):
    return np.array([d.sum(),np.abs(d).sum(),np.linalg.norm(d),np.abs(d).max(initial=0)])


def training(seed,p,s,info,stage,late=False):
    t,reverse,h=map(int,info[:3])
    dose=info[3]
    n=WARM-t
    xy=rng(seed,stage).standard_normal((n,2,1024))
    ref=variant(s,t,xy)[0]
    clock=events(ref)
    ta=int(clock[0])
    delta=np.array([h,0] if reverse else [0,h])
    z=ref[delta]
    assert (ref[0]==s).all()
    result=dict(bal=balance(ref,t),episodes=episodes(ref),onsets=z,
                snapshots=ref[np.clip([ta-1,ta,ta+1,ta+16,int(clock[1])],0,n)])
    steps=[512,n]
    weights=[]
    changes=[]
    event=[]
    extras=[]
    lag=None
    for name in NATURAL:
        if name=='N':
            path=ref
            d=np.zeros(n)
        elif name in ('offNeg','offPos','lag8','lead8'):
            path,d=variant(s,t,xy,{'offNeg':2,'offPos':3,'lag8':4,'lead8':5}[name])
            if name=='lag8':
                lag=d
        else:
            if name=='lagL' or name=='lagK':
                mode=7 if name=='lagL' else 8
                path,d=variant(s,t,xy,mode,lag)
            else:
                if name=='phase':
                    # Preserve the exact multiset in each 64-update block.
                    u=lag.copy()
                    for q in range(0,n,64):
                        u[q:q+64]=np.roll(lag[q:q+64],23)
                elif name=='mirror':
                    u=-lag
                elif name=='average':
                    u=np.repeat(np.add.reduceat(lag,np.arange(0,n,64))/
                                np.diff(np.r_[np.arange(0,n,64),n]),64)[:n]
                else:
                    assert name=='signs'
                    u=lag*rng(seed,stage+80).choice([-1.,1.],n)
                path,d=variant(s,t,xy,6,u)
        changes.append(dose_stats(d))
        event.append(events(path))
        weights.append(path[steps,0])
        if late and name in ('N','offNeg','offPos','lag8','lead8'):
            extras.append(path[-1].copy())
    result.update(force=np.array(changes),ne=np.array(event),nw=np.array(weights))
    arms=[]
    costs=[]
    kicks=[]
    entries=[]
    selected=ta<=n-512
    for name in TIMED:
        start=ta if name.startswith('F') else h//2 if name=='middle' else delta[int(name.startswith('O'))]
        if name.startswith('F') and not selected:
            arms.append(ref[steps,0])
            costs.append(np.zeros(4))
            kicks.append(ref[-1,0])
            entries.append(np.zeros(14))
            if late and name=='F':
                extras.append(ref[-1].copy())
            continue
        u=ref[start].copy()
        move=dose if name in ('R','O','F','middle','Rkick','Okick') else 0.
        if name in ('other','self'):
            u[0,B if name=='other' else L]-=dose
        d=0 if name.endswith('kick') else 128
        end=n if name in ('R','O','F','Fmask','middle') else 512
        path,log=pulse(u,t+start,xy[start:end],move,d)
        costs.append(dose_stats(log[:,2]))
        kicks.append(path[0,0])
        entries.append(arm_record(path[:513],p))
        arms.append(path[[max(0,512-start),-1],0] if start<=512 else np.stack((ref[512,0],path[-1,0])))
        if late and name in ('R','O','F'):
            extras.append(path[-1].copy())
    # First-entrance follow-up can be longer than time remaining to the common deadline.
    result.update(tw=np.array(arms),cost=np.array(costs),kicks=np.array(kicks),
                  te=np.array(entries),Fvalid=selected)
    result.update(pair_run(seed,p,z,delta+t,dose,stage))
    if late:
        del xy
        release=rng(seed,stage+7).standard_normal((WARM,2,1024))
        result['late']=np.array([variant(u,WARM,release)[0][-1,0] for u in extras])
    return result
