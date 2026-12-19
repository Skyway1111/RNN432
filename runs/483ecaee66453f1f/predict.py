"""Pre-cut predictions. Every draw uses an independent stage from held training."""
import numpy as np

from model import A,B,C,D,E,K,L,J,WARM,T0,evolve,native,rng
from geometry import regions,support
from record import events,balance,boundary,episodes
from trial import arm_record

# Flag names follow trial.py. MC uses real training on separate batches at a higher cost.
MODELS=('field','mean','noNeg','noPos','fixedC','lag8','lead8','MC')
MODES=(0,1,3,4,5,6,7,-1)
DRAWS=(24,1,12,4,4,12,12,4)
SWAPS=('both','C','mC','C+mC','A+mA','moments')
FIELDS=('closed','withoutMom','plain','coast','signA','withoutMC','withoutMA','Cpos','mCneg')


def graft(z,name):
    s=z.copy()
    if name=='moments':
        s[:,1:]=z[::-1,1:]
    elif name!='both':
        for key in name.split('+'):
            loc=(slice(None),int(key.startswith('m')),A if key[-1]=='A' else C)
            s[loc]=z[::-1][loc]
    return s


def run_pair(seed,rep,z,ts,dose,p):
    rows=[]
    for name in SWAPS:
        x=graft(z,name)
        br=boundary(x,ts)
        front=np.column_stack((br,x[:,0,C],x[:,1,C]))
        data=[]
        for s,t in zip(x,ts):
            u=s.copy()
            u[0,A]-=dose
            path=evolve(u,t,512,rng(seed,40+rep),8)
            data.append(arm_record(path,p))
        rows.append(np.column_stack((front,data)))
    return np.stack(rows)


def forecast(seed,p,s,info):
    t,rev,h=map(int,info[:3])
    delta=np.array([h,0] if rev else [0,h])
    dose=info[3]
    n=WARM-t
    samples=np.zeros((len(MODES),max(DRAWS),22))
    onset=[]
    pairs=[]
    first=[]
    ordinal=[]
    energy=[]
    end=[]
    for j,(mode,draws) in enumerate(zip(MODES,DRAWS)):
        for rep in range(draws):
            if mode<0:
                path=native(s,t,WARM,rng(seed,70+rep),True)
            else:
                path=evolve(s,t,n,rng(seed,10+rep),mode)
            e=events(path)
            samples[j,rep]=np.r_[e,support(regions(path[-1,0],p))]
            if mode!=0:
                continue
            energy.append(balance(path,t))
            ordinal.append(episodes(path))
            onset.append(path[delta])
            end.append(path[-1,0])
            if rep<12:
                pairs.append(run_pair(seed,rep,path[delta],delta+t,dose,p))
                idx=int(e[0])
                if idx<=n-512:
                    u=path[idx].copy()
                    u[0,A]-=dose
                    z=evolve(u,t+idx,512,rng(seed,40+rep),8)
                    first.append([1,idx,support(regions(z[-1,0],p))==3,
                                  support(regions(z[512-idx,0],p))==3 if idx<=512 else 0])
                else:
                    first.append([0,n+1,0,0])
    return dict(samples=samples,onset=np.array(onset),prediction=np.array(pairs),
                first=np.array(first),episodes=np.array(ordinal),balance=np.array(energy),
                end=np.array(end))


def blind_prediction(seed,p,s):
    x=[]
    for rep in range(6):
        path=evolve(s,T0,WARM-T0,rng(seed,54+rep))
        x.append(np.r_[events(path),support(regions(path[-1,0],p))])
    return dict(samples=np.array(x))


def blind_outcome(seed,p,s):
    path=native(s,T0,WARM,rng(seed,5),True)
    return dict(terminal=path[-1,0],clock=events(path),episodes=episodes(path))
