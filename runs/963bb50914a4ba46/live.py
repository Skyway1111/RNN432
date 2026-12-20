"""Train every frozen order from scratch. Reuse only the untouched common prefix."""
from concurrent.futures import ThreadPoolExecutor
from time import thread_time
import sys, json
from common import *

MAIN = ('O+','O-','B+','B-','I')
EXTRA = tuple(c+s for c in 'UGLXSWR' for s in '+-')

def scenarios(i,arms):
    tags=dict(O=f'o{i}', B=f'o{i^1}', U=f'u{i}', W=f'w{i}',G='g',X='x',S='s',L='l',R='r')
    for arm in arms:
        if arm=='I':
            yield arm,None
            continue
        z=mask(tags[arm[0]])
        yield arm,z if arm[1]=='+' else ~z

def block(s,count,w,t,rows,test):
    assert len(rows)%512==t%512==0
    for j in range(0,len(rows),512):
        train(s,t+j,rows[j:j+512])
        k=(t+j)//512
        count[k]=[hits(s,p) for p in test]
        w[k]=s[0]

def branch(prefix,baseline,snapshots,x,test,swap):
    s=prefix.copy()
    w=snapshots.copy()
    h=baseline.copy()
    if swap is None:
        block(s,h,w,FORK,x[FORK:],test)
    else:
        early,late=exchange(x[EARLY],x[RESERVE],swap)
        block(s,h,w,FORK,early,test)
        block(s,h,w,EARLY.stop,x[EARLY.stop:LATE],test)
        block(s,h,w,LATE,late,test)
        block(s,h,w,RESERVE.stop,x[RESERVE.stop:],test)
    assert np.isfinite(w).all() and np.isfinite(s).all()
    return h,w,digest(s)

def run(i,x,test,extra,arms):
    t=thread_time()
    if extra:
        prior=np.load(cache/f'main{i}.npz')
        h=prior['hits'][0]
        w=prior['w'][0]
        prefix=prior['prefix']
    else:
        h=np.zeros((48,2),np.uint16)
        w=np.full((48,432),np.nan,np.float32)
        prefix=initial(KEY+i)
        block(prefix,h,w,0,x[:FORK],test)
    t0=thread_time()
    # For the P1 test only. This quantity never selects an order.
    p=pressure(prefix,x)
    diff=p[0]-p[1]
    shifts=[]; rates=[]; events=[]; ends=[]; history=[]
    t1=thread_time()
    for arm,z in scenarios(i,arms):
        shifts.append(np.where(z,diff*-1,diff).mean(dtype='d') if z is not None else diff.mean(dtype='d'))
        rates.append(z.mean() if z is not None else 0.)
        a,b,c=branch(prefix,h,w,x,test,z)
        events.append(a); history.append(b); ends.append(c)
    path=cache/f'{"extra" if extra else "main"}{i}.npz'
    events=np.stack(events)
    np.savez(path,prefix=prefix,hits=events,w=np.stack(history),end=np.array(ends),arms=arms,
             shifts=shifts,rates=rates)
    return dict(index=i,pre=digest(prefix),counts=digest(events),prefix_cpu=t0-t,
                pressure_cpu=t1-t0,branch_cpu=thread_time()-t1)

def live(mode='main',begin=0,end=N,limit=3000):
    extra=mode!='main'
    arms=MAIN if not extra else EXTRA if mode=='extra' else tuple(c+s for c in mode for s in '+-')
    assert begin%2==end%2==0
    x=gen(5602000,POOL)
    test=[gen(k,NTEST//1024) for k in (5603000,5603001)]
    print('pool',digest(x),'panels',*[digest(p) for p in test],'arms',*arms,'setup',cpu(),flush=True)
    with ThreadPoolExecutor(2) as workers:
        for i in range(begin,end,2):
            projected=(len(arms)*2*3.25 + (1 if extra else 5))
            if cpu()+projected>limit:
                print('metered stop before pair',i,'cpu',cpu(),flush=True)
                break
            for data in workers.map(lambda j:run(j,x,test,extra,arms),[i,i+1]):
                print(json.dumps(data),flush=True)
            print('through',i+1,'cpu',cpu(),flush=True)
    print('total',cpu(),flush=True)

if __name__=='__main__':
    live(sys.argv[1],*map(int,sys.argv[2:]))
