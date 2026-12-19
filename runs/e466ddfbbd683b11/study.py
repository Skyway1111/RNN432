"""Synchronized forecasts and held-out experiments. Run from repository root."""
from hashlib import sha256
import sys
import time

import numpy as np

from cube import Cube,panel,split
from engine import CACHE,ROOT,WIDTHS,LIB,start,iid,evolve,angular,groups

SEED = 1780000
N = 160
OTHER = 96
CORE = (8,12)
FORK = 2048
END = 4096
LATE = 6144
STOP = 8192
GRID = (2304,2560,3072,3584,4096)
PREFIX = (512,1024,1536,2048)
MASKS = 'HLAEGR'
# H,L highest/lowest forecast row, A exposure, E early contribution, G cut gradient, R uniform.
# h,j are low and high H doses. D and X use bottleneck credit on H, v on L.
ACTIONS = 'HLAEGRhjDXv'
FORECAST = 'HLDX'
RELEASE = 'HLDX'
PANEL = 1785000
DESIGN = 1783000
PULSE = 1786000
TRUE = 1787000
SHAM = 1788000
RATE = .01


def digest(a):
    h = sha256()
    for k in sorted(a):
        h.update(k.encode())
        h.update(np.ascontiguousarray(a[k]).tobytes())
    return h.hexdigest()


def key(d,t='P'):
    return t+str(d)+'_'


def job_count(kind):
    return OTHER if kind=='transfer' else N


def load(kind):
    with np.load(ROOT/(kind+'.npz')) as f:
        return dict(f)


def gather(raw, i, count):
    return {k:v[i:i+count] for k,v in raw.items()}


def roles(w0,w1,i,task):
    c=Cube(panel(PANEL,2048),task)
    early,g,gate=c.lin(w0)
    pred,_,_=c.lin(w1)
    a,r,o=split(w0)
    d=len(a)
    exposure=np.abs(a)*o.std(0)
    score=np.stack([pred,-pred,exposure,early,np.linalg.norm(g,axis=1),
                    np.random.default_rng(SHAM+i).random(d)])
    mask=np.argsort(-score,axis=1,kind='stable')[:,:d//4]
    assert not np.intersect1d(*mask[:2]).size
    return mask, np.vstack([score,gate])


def calib(task,mode):
    offset='PQN'.index(task)*10
    if mode in 'DXv':
        return groups(TRUE+offset,2048,4,task,mode=='X')
    return angular(PULSE+offset,128,5,task)


def direction(state,task,mode,sign,y,mask,norm,grid):
    src={'D':'H','X':'H','v':'L','h':'H','j':'H','W':'H'}.get(mode,mode)
    rows=mask[MASKS.index(src)]
    dose={'h':.125,'j':1.}.get(mode,.5)
    pulse=calib('P' if mode=='W' else task,mode)
    out,z=evolve(state,FORK,y,grid,pulse=pulse,rows=rows,dose=norm*(sign*dose),
                 target=mode in 'DXv')
    use=norm>0
    rel=np.abs(z[use,5:7]/(dose*norm[use,None])**2-1)
    assert rel.max()<1e-4
    # Last two log columns before residual fraction are cosines with CE and T.
    stats=np.r_[rel.max(0),z[:,4].sum(),abs(z[:,8:10]).max(0),z[:,10].mean(),
                z[:,0].sum(),np.sqrt(z[:,5]).sum(),z[:,7].sum(),z[:,1].mean(),z[:,2].mean()]
    assert len(stats)==11
    if mode in 'DXv':
        assert stats[3:5].max()<1e-4
    return out,stats


def designs(i, count):
    for t in 'PQN':
        for d in WIDTHS:
            if (t=='P' and d in CORE) or i<count:
                yield d,t


def prefix(i, seed=None, all_sizes=True):
    seed=SEED+i if seed is None else seed
    out={}
    y=iid(seed+1000,FORK,'P')
    for d,t in designs(i,OTHER if all_sizes else 0):
        q=key(d,t)
        # Only the target channels are mutated, never the Gaussian rows.
        for row in y:
            LIB.label(y.shape[2],'PQN'.index(t),row)
        state=start(seed,d)
        cut,_=evolve(state,0,y,PREFIX)
        field=angular(DESIGN,2048,4,t)
        paths,log=evolve(cut[-1],FORK,field,GRID)
        main=d in CORE and t=='P'
        out[q+'state']=cut[-1]
        out[q+'pred']=paths[:,0] if main else paths[-1,0]
        if d not in CORE:
            continue
        mask,values=roles(cut[-1,0],paths[-1,0],i,t)
        out[q+'mask']=mask.astype(np.int8)
        out[q+'values']=values
        if not main:
            continue
        out[q+'before']=np.vstack([state[0],cut[:-1,0]])
        for arm in FORECAST:
            for sign,code in ((1,'+'),(-1,'-')):
                f,info=direction(cut[-1],t,arm,sign,field,mask,log[:,0],(END,))
                out[q+arm+code]=f[-1,0]
    return out


def continue_natural(state,y):
    path,log=evolve(state,FORK,y[:FORK],GRID)
    later,_=evolve(path[-1],END,y[FORK:],(LATE,STOP))
    return np.vstack([path[:,0],later[:,0]]),log[:,0]


def primary(i, pre, seed=None):
    seed=SEED+i if seed is None else seed
    y=iid(seed+1000,STOP,'P')[FORK:]
    repeat=iid(seed+2000,FORK,'P')
    out={}
    for d in CORE:
        q=key(d)
        state,mask=pre[q+'state'],pre[q+'mask']
        base,norm=continue_natural(state,y)
        out[q+'base']=base
        alt,lr=evolve(state,FORK,repeat,(END,))
        out[q+'repeat']=alt[-1,0]
        for arm in ACTIONS:
            for sign,code in ((1,'+'),(-1,'-')):
                name=q+arm+code
                grid=(2304,3072,4096) if arm in RELEASE else (END,)
                r,z=direction(state,'P',arm,sign,y[:FORK],mask,norm,grid)
                if arm in RELEASE:
                    back,_=evolve(r[-1],END,y[FORK:END],(LATE,))
                    out[name]=np.vstack([r[:,0],back[-1,0]])
                else:
                    out[name]=r[-1,0]
                out[name+'log']=z
                if arm=='H':
                    rep,_=direction(state,'P',arm,sign,repeat,mask,lr[:,0],(END,))
                    out[q+'repeat'+code]=rep[-1,0]
    return out


def transfer(i,pre,seed=None):
    seed=SEED+i if seed is None else seed
    y=iid(seed+1000,STOP,'P')
    out={}
    for d in WIDTHS:
        if d!=16:
            original,_=evolve(start(seed,d),0,y[:END],[END],peak=.04/np.sqrt(d))
            out[key(d)+'rate']=original[-1,0]
    for t in 'PQN':
        for row in y:
            LIB.label(y.shape[2],'PQN'.index(t),row)
        for d in WIDTHS:
            if d in CORE and t=='P':
                continue
            q=key(d,t)
            state=pre[q+'state']
            base,log=evolve(state,FORK,y[FORK:],(END,STOP))
            out[q+'base']=base[:,0]
            if d not in CORE:
                continue
            mask=pre[q+'mask']
            for arm in ('HLW' if t=='N' else 'HL'):
                for sign,code in ((1,'+'),(-1,'-')):
                    w,_=direction(state,t,arm,sign,y[FORK:END],mask,log[:FORK,0],(END,))
                    out[q+arm+code]=w[-1,0]
    return out


def pilot():
    # Archive-key shape and cost check only. No fresh training or outcomes.
    for i in (0,OTHER):
        t=time.process_time()
        pre=prefix(i,1651000)
        t1=time.process_time()
        main=primary(i,pre,1651000)
        t2=time.process_time()
        extra=transfer(i,pre,1651000) if i<OTHER else {}
        t3=time.process_time()
        print('cost by job',i,*np.round(np.diff([t,t1,t2,t3]),4),'lengths',len(pre),len(main),len(extra))
        print('max absolute norm and speed increment error',
              np.max([r[:2] for k,r in main.items() if k.endswith('log')],axis=0))
        if i==0:
            for k,rows in [('prefix',pre),('primary',main),('transfer',extra)]:
                np.savez(CACHE/('fixture_'+k),**rows)
            tol=[]
            for d in CORE:
                y=iid(1652000,END,'P')
                path,_=evolve(start(1651000,d),0,y,(FORK,END))
                np.testing.assert_array_equal(path[0],pre[key(d)+'state'])
                np.testing.assert_array_equal(path[-1,0],main[key(d)+'base'][4])
            print('Single-pass prefix and continuation match batched jobs.')


def base_row(pre,i):
    return {k:a[i] for k,a in pre.items() if i<len(a)}


def job(kind,i,pre):
    if kind=='prefix':
        return prefix(i)
    return {'primary':primary,'transfer':transfer}[kind](i,base_row(pre,i))


def acquire(kind,a,b):
    pre=None if kind=='prefix' else load('prefix')
    for i in range(a,b):
        t=time.process_time()
        val=job(kind,i,pre)
        np.savez(CACHE/f'{kind}{i}.npz',**val)
        print(kind,i,'CPU',round(time.process_time()-t,3),digest(val)[:16],flush=True)


def combine(kind):
    table={}
    for i in range(job_count(kind)):
        with np.load(CACHE/f'{kind}{i}.npz') as f:
            for k in f.files:
                if k not in table:
                    table[k]=[]
                assert len(table[k])==i
                table[k].append(f[k])
    data={k:np.stack(v) for k,v in table.items()}
    for k,v in data.items():
        expected=job_count(kind)
        if kind=='prefix' and not k.startswith(('P8_','P12_')):
            expected=OTHER
        assert len(v)==expected,(k,len(v),expected)
    np.savez_compressed(ROOT/(kind+'.npz'),**data)
    print(kind,'arrays',len(data),'hash',digest(data),'size',sum(a.nbytes for a in data.values()))


def replay(i):
    p=load('prefix')
    for kind in ('prefix','primary','transfer'):
        if i>=job_count(kind):
            continue
        v=job(kind,i,p)
        truth=base_row(load(kind),i)
        np.testing.assert_equal(sorted(v),sorted(truth))
        for k in v:
            np.testing.assert_array_equal(v[k],truth[k])
        print('replay',kind,i,'exact',len(v),digest(v))


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    action,*arg=sys.argv[1:]
    if action=='pilot':
        pilot()
    elif action=='replay':
        replay(int(arg[0]))
    elif action=='combine':
        combine(arg[0])
    else:
        acquire(action,*map(int,arg))
