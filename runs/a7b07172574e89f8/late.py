"""Continue the same native states to one later common age."""
import sys
import time
from paths import *
from jobs import REAL

LAST=65536

def jobs(base,z,blind,arm):
    if arm=='late':
        ix=np.flatnonzero(base['take'])
        return [(int(base['seed'][i]),int(base['t'][i]+H),z['terminal'][k],(40,41)) for k,i in enumerate(ix)]
    assert arm in ('complement','unaligned')
    ix=(np.flatnonzero(base['u']&~base['aligned'])[:128] if arm=='unaligned' else
        np.flatnonzero(base['u']&base['aligned']&~base['take']))
    return [(int(base['seed'][i]),WARM,blind['terminal'][i:i+1],(40,)) for i in ix]

def follow(job):
    seed,t,states,stages=job
    rows=[]
    for s,stage in zip(states,stages):
        path=native(s,t,LAST,rng(seed,stage),True)
        w=path[:,0]
        wakes=(w[1:,A]<0)&(w[:-1,A]>=0)
        onset=first(wakes)+1
        rows.append(dict(w=w[-1].copy(),entered=onset+t,visits=critical(w),new=critical(w[1:][wakes]),
                         sign=np.array([first(w[:,D]>0)+t,first(w[:,L]>1)+t,
                                        sustained(w[:,A]<0)[0]+t,sustained(w[:,D]>0)[0]+t]),
                         anyChange=(support(w)!=support(w[0])).any(),endA=w[-1,A]))
    return dict(seed=seed,**stack(rows))

def collect(base,z,blind,arm,lo,end):
    start=time.process_time()
    items=jobs(base,z,blind,arm)
    todo=items[lo:end]
    rows=[]
    for k in range(0,len(todo),4):
        rows.extend(parallel(follow,todo[k:k+4]))
        if len(rows)%16==0 or len(rows)==len(todo):
            print(arm,lo+len(rows),'of',len(items),'cpu',round(time.process_time()-start,3),flush=True)
    return stack(rows)

if __name__=='__main__':
    arm=sys.argv[1]
    base,z,blind=[load(ROOT/(name+'.npz')) for name in ('screen','observe','blind')]
    if sys.argv[2]=='join':
        data=cat([load(CACHE/f'{arm}{i}.npz') for i in sys.argv[3:]])
        np.testing.assert_array_equal(data['seed'],[t[0] for t in jobs(base,z,blind,arm)][:len(data['seed'])])
        save(ROOT/(arm+'.npz'),data)
    else:
        lo,end=map(int,sys.argv[2:4])
        save(CACHE/f'{arm}{lo}.npz',collect(base,z,blind,arm,lo,end))
