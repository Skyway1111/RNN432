"""One ordinary noise stream. Multiple interventions branch from the same natural history."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
import sys
from time import process_time
import memory
import numpy as np
from model import AGE, HERE, RNG, advance, batches, choose, initial, transplant

AGES=(4096,8192,16384)
TAPS=(-960,-768,0,64,256,512,768,1024,1536,2048,4096,8192)
MAIN='NUHRLGAIPK'
SIDE='NUHP'
SWAPS=[who+part for part in 'mom row out R context col v vGlobal tilt'.split() for who in 'UN']
SWAPS+='Um UvR UvRow UvO'.split()


def observations(age):
    core=TAPS+((16384,) if age==AGE else ())
    sched={'N':core,'U':core}
    for arm in (MAIN if age==AGE else SIDE)[2:]:
        sched[arm]=TAPS if arm in 'HP' and age==AGE else (-960,0,256,1024,2048)
    if age==AGE:
        for arm in SWAPS:
            sched[arm]=(0,256,1024,2048)
    return sched


def stream(seed,t):
    # Each exposure and ordinary return has its own substream. No data-selection loop.
    if t==0:
        return RNG(seed[1])
    return RNG([seed[2],t]) if t in AGES else RNG([seed[3],t-1024])


def identifiers(i,pilot=False):
    return (2440000+i,2440100+i,2440300+i,2440400+i,2440200+i) if pilot else (
        2442000+i,2444000+i,2446000+i,2448000+i,2450000+i)


def dose_stats(arms,logs):
    z=np.stack([np.concatenate(logs[k]) for k in arms])
    ref=z[1]
    unit=np.linalg.norm(z[:,:,1:3],axis=-1)
    rows=[]
    for k,a in enumerate(arms):
        d=z[k]
        raw=abs(d[:,0])
        data=(np.abs(raw-abs(ref[:,0]))/np.maximum(abs(ref[:,0]),1e-30)).max()
        err=abs(d[:,1:3]/ref[:,1:3]-1).max(0)
        full=abs(unit[k]/unit[1]-1).max()
        rows.append(np.r_[np.abs(d).mean(0),unit[k].mean(),data,err,full,d[:,5].sum(),
                          (d[:,0]<0).mean(),(d[:,0]==0).mean()])
        if a in 'HRAI': assert data<2e-6
        if a in 'HRLI': assert max(err)<.01,(a,err)
        if a in 'HRLIG': assert full<.001,(a,full)
    return np.stack(rows)


def trajectory(i,pilot=False):
    seed=identifiers(i,pilot)
    native=initial(seed[0])
    living={}
    clock=[]
    cohorts={}
    states={}
    record={}
    choices={}
    logs={}
    sched={age:observations(age) for age in AGES}
    times={0,*AGES}
    for age in AGES:
        for taps in sched[age].values():
            times.update(age+1024+r for r in taps)
    times=sorted(times)
    for idx,t in enumerate(times):
        if t in AGES:
            x=RNG([seed[4],t]).normal(size=(2048,10))
            j=choices[t]=choose(native[0],x)
            states[t]=[native.copy()]
            record[t]={}
            cohort=cohorts[t]=MAIN if t==AGE else SIDE
            living[t]={a:native.copy() for a in cohort[1:]}
            logs[t]={a:[] for a in cohort}
        for age,group in list(living.items()):
            r=t-age-1024
            if r==0:
                states[age].extend([native.copy(),group['U'].copy()])
                if age==AGE:
                    for arm in SWAPS:
                        u,n=group['U'],native
                        first,last=(u,n) if arm[0]=='U' else (n,u)
                        group[arm]=transplant(first,last,arm[1:],choices[age])
            if age==AGE and r in memory.T:
                clock.append(memory.sample(native,group,*states[age][1:],r))
            for name,w in [('N',native),*group.items()]:
                taps=sched[age][name]
                if r in taps:
                    record[age][f'{name}:{r}']=w[0].copy()
                if r==taps[-1] and name!='N':
                    del group[name]
            if not group:
                del living[age]
        if idx==len(times)-1:
            break
        if not t or t in AGES or t-1024 in AGES:
            rng=stream(seed,t)
        end=times[idx+1]
        for p in range(t,end,256):
            q=batches(rng,min(256,end-p))
            active=next((age for age in living if p<age+1024),None)
            if active is not None:
                logs[active]['N'].append(advance(native,p,q,j=choices[active],log=True))
            else:
                advance(native,p,q)
            for age,group in living.items():
                donor=None
                for arm,w in group.items():
                    if age==active:
                        d=advance(w,p,q,arm,choices[age],donor)
                        if arm=='U':
                            donor=d
                        logs[age][arm].append(d)
                    else:
                        advance(w,p,q)
    output={}
    for a in AGES:
        assert len(record[a])==sum(map(len,sched[a].values()))
        output[a]=dict(j=choices[a],before=np.stack(states[a]),w=np.stack(list(record[a].values())),
                       names=np.array(list(record[a])),d=dose_stats(cohorts[a],logs[a]))
        assert np.isfinite(output[a]['w']).all()
    np.save(memory.path(i,pilot),np.stack(clock))
    return output


def digest(data):
    h=sha256()
    for k in sorted(data):
        a=np.ascontiguousarray(data[k])
        h.update(str((k,a.dtype,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def collect(cases):
    out={}
    for k in cases[0]:
        if k=='names':
            assert all(np.array_equal(cases[0][k],a[k]) for a in cases)
            out[k]=cases[0][k]
        else:
            out[k]=np.stack([a[k] for a in cases])
    return out


def train(lo,hi,pilot=False):
    tic=process_time()
    z=[]
    def one(i):
        path=HERE/'.cache'/f'start{int(pilot)}_{i}.npz'
        if path.exists() and not os.environ.get("RNN432_REPLAY"):
            with np.load(path) as a:
                return {age:{k.split('_',1)[1]:a[k] for k in a if k.startswith(str(age)+'_')}
                        for age in AGES}
        case=trajectory(i,pilot)
        tmp=path.with_suffix('.part.npz')
        np.savez(tmp,**{f'{age}_{k}':v for age in AGES for k,v in case[age].items()})
        tmp.replace(path)
        return case
    with ThreadPoolExecutor(2) as pool:
        for i,v in enumerate(pool.map(one,range(lo,hi)),lo):
            z.append(v)
            if i%4==3 or i+1==hi:
                print('trained',i+1,round(process_time()-tic,2),flush=True)
    for age in AGES:
        block=collect([a[age] for a in z])
        print(age,block['w'].shape,digest(block))
        np.savez(HERE/'.cache'/f'{age}_{lo}_{hi}.npz',**block)


if __name__=='__main__':
    train(int(sys.argv[1]),int(sys.argv[2]),len(sys.argv)>3)
