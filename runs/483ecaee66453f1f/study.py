"""Run ordered, restartable blocks from the checkout root with PYTHONPATH=."""
import argparse
import time
import sys
from hashlib import sha256

import numpy as np

from model import (A,B,C,D,E,J,K,L,T0,WARM,ROOT,WORK,from_flat,native,
                   oriented,parallel,rng,search,table)
from trial import training
from predict import blind_outcome,blind_prediction,forecast


def init(seed):
    from az.tiny import initial
    return initial(int(seed))


def select(starts):
    from az.tiny import forecast as initial_forecast
    w=initial_forecast(starts,correction='radial')
    j=np.argmin(abs(w[:,:2]),axis=1)
    i=np.arange(len(w))
    p=np.sign(w[i,1-j])
    a=p*w[i,j]
    d=p*(w[i,8+j]-w[i,6+j])
    return (a>-.10)&(a<.80)&(d<.10)


def entry(job):
    seed,start=job
    u=native(from_flat(start),0,T0,rng(seed,0))
    j,p,s=oriented(u)
    late=int(rng(seed,3).integers(2))
    t=0
    z=np.zeros((3,8))
    info=np.zeros(12)
    if s[0,A]>0 and s[0,D]<0 and s[0,E]<0:
        t,z,info=search(s,rng(seed,4),late)
    return dict(seed=seed,start=start,j=j,p=p,base=s,late=late,stop=t,z=z,info=info)


def digest(data):
    d=sha256()
    for k in sorted(data):
        v=data[k]
        d.update(k.encode())
        d.update(str((v.shape,v.dtype)).encode())
        d.update(np.ascontiguousarray(v).data)
    return d.hexdigest()


def save(path,data):
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(path,**data)
    print(path.name,digest(data),path.stat().st_size,flush=True)


def combine(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def screen(args):
    start=time.process_time()
    rows=[]
    selected=0
    for lo in range(args.lo,args.end,256):
        seeds=np.arange(lo,min(lo+256,args.end))
        starts=np.stack([init(seed) for seed in seeds])
        use=(seeds<args.lo+args.blind)|select(starts)
        batch=parallel(entry,zip(seeds[use],starts[use]))
        rows.extend(batch)
        selected+=sum(r['stop']>0 for r in batch)
        print('screen',seeds[-1],len(rows),selected,'CPU',round(time.process_time()-start,3),flush=True)
        if selected>=args.n and seeds[-1]+1>=args.lo+args.blind:
            break
    data=combine(rows)
    chosen=np.flatnonzero(data['stop']>0)[:args.n]
    data['take']=np.isin(np.arange(len(rows)),chosen)
    data['blind']=data['seed']<args.lo+args.blind
    return data


def worker(job):
    action,seed,p,s,info,late=job
    if action=='forecast':
        return forecast(seed,p,s,info)
    if action=='blindpred':
        return blind_prediction(seed,p,s)
    if action=='blind':
        return blind_outcome(seed,p,s)
    stages=[training(seed,p,s,info,r,late) for r in (1,2)]
    out=combine(stages)
    if not late:
        out['late']=np.zeros((2,8,8))
    return out


def jobs(action,data,lo,end,nlate):
    blind=action in ('blindpred','blind')
    ix=np.flatnonzero(data['blind' if blind else 'take'])[lo:end]
    return [(action,data['seed'][i],int(data['p'][i]),data['base' if blind else 'z'][i],
             data['info'][i],n<nlate) for n,i in enumerate(ix,lo)]


def collect(action,data,lo,end,nlate,block=8):
    start=time.process_time()
    if action in ('forecast','blindpred'):
        table()
    todo=jobs(action,data,lo,end,nlate)
    rows=[]
    for i in range(0,len(todo),block):
        rows.extend(parallel(worker,todo[i:i+block]))
        if (len(rows)%32==0) or len(rows)==len(todo):
            print(action,lo+len(rows),'CPU',round(time.process_time()-start,3),flush=True)
    result=combine(rows)
    result['seed']=np.array([r[1] for r in todo])
    return result


def load(path):
    with np.load(path) as z:
        return dict(z)


def pack(action,chunks):
    parts=[load(WORK/f'{action}{start}.npz') for start in chunks]
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert (np.diff(data['seed'])>0).all()
    return data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['screen','forecast','trial','blindpred','blind'])
    parser.add_argument('--lo',type=int,default=0)
    parser.add_argument('--end',type=int)
    parser.add_argument('--blind',type=int)
    parser.add_argument('--n',type=int)
    parser.add_argument('--late',type=int,default=0)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--chunks',type=int,nargs='+')
    args=parser.parse_args()
    dest=WORK if args.pilot else ROOT
    dest.mkdir(exist_ok=True)
    path=dest/(args.action+'.npz')
    if args.action=='screen':
        assert args.lo>0 and args.end>=args.lo+args.blind
        data=screen(args)
    else:
        base=load(dest/'screen.npz')
        if args.chunks:
            data=pack(args.action,args.chunks)
            key='blind' if args.action in ('blindpred','blind') else 'take'
            assert np.array_equal(data['seed'],base['seed'][base[key]])
        else:
            data=collect(args.action,base,args.lo,args.end,args.late)
            if args.end is not None and not args.pilot:
                path=WORK/f'{args.action}{args.lo}.npz'
    save(path,data)


if __name__=='__main__':
    main()
