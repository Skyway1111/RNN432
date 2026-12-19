"""Matched post-Adam displacements during recovery, separate from the natural suffix."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys
import numpy as np
from model import AGE,HERE,RNG,advance,batches
from trial import collect,digest

ARMS=('N','U','V','Y','X','Z','B')
T=(256,1024,2048)


def one(i,d,pilot):
    _,n,u=d['before'][i]
    j=d['j'][i]
    v=u.copy()
    v[2]=n[2]
    states=[s.copy() for s in (n,u,v,u,n,v,u)]
    seed=2440974+i if pilot else 2456000+i
    rng=RNG([seed,AGE,0])
    w=[]
    err=[]
    dose=[]
    for t in range(0,2048,256):
        q=batches(rng,256)
        a=AGE+1024+t
        logs=[advance(s,a,q,j=j,log=True) for s in states[:3]]
        for k,b in zip(range(3,7),(0,1,1,0)):
            y=advance(states[k],a,q,'L' if k==6 else 'G',j,logs[b])
            p=y[:,1:3]
            r=logs[b][:,1:3]
            if k!=6:
                p,r=map(lambda z:np.linalg.norm(z,axis=1),(p,r))
            err.append(abs(p/r-1).max())
            logs.append(y)
        dose.append(np.linalg.norm(np.stack(logs)[:,:,1:3],axis=-1).mean(1))
        if t+256 in T:
            w.append([s[0].copy() for s in states])
    assert max(err)<.01
    return dict(w=np.array(w),err=max(err),dose=np.array(dose),seed=seed)


def score(data):
    def case(i):
        x=RNG([data['seed'][i],AGE,1]).normal(size=(8192,10))
        top,y=x.argsort(axis=1,kind='stable')[:,[-1,-2]].T
        H=top==9
        C=y==9
        L=~(H|C)
        out=[]
        for w in data['w'][i].reshape(-1,432):
            a,r,o=np.split(w.astype(float),[16,272])
            h=np.zeros((len(y),16))
            for u in x.T:
                h=(h@r.reshape(16,16).T+u[:,None]*a).clip(0)
            hit=(h@o.reshape(10,16).T).argmax(1)==y
            out.append([hit.mean(),hit[H].mean(),hit[C].mean(),hit[L].mean()])
        return np.array(out).reshape(len(T),len(ARMS),4)
    with ThreadPoolExecutor(2) as pool:
        return np.stack(list(pool.map(case,range(len(data['w'])))))


def acquire(pilot,check):
    tic=process_time()
    path='.cache/8192_22_24.npz' if pilot else 'raw8192.npz'
    with np.load(HERE/path) as f:
        d={k:f[k] for k in ('before','j')}
    ids=range(2) if pilot else range(96,160)
    rows=[]
    with ThreadPoolExecutor(2) as pool:
        for k,v in enumerate(pool.map(lambda i:one(i,d,pilot),ids)):
            rows.append(v)
            if not (k+1)%16: print('speed',k+1,round(process_time()-tic,2),flush=True)
    z=collect(rows)
    z['hit']=score(z)
    print('speed',z['err'].max(),digest(z))
    if check:
        with np.load(HERE/'speed.npz') as f:
            assert digest(dict(f))==digest(z)
    elif not pilot:
        np.savez(HERE/'speed.npz',**z)


def report():
    from report import Resample
    with np.load(HERE/'speed.npz') as f:
        d=dict(f)
    print('\nSPEED. Last 64 paired releases. Fresh continuation [2456000+i,8192,0], 8192 rows [2456000+i,8192,1].')
    print('N,U ordinary return, V=U with N v. Match global steps per update Y=U to N, X=N to U, Z=V to U.')
    print('B=U matched to N on R_j and remaining separately. Same Adam moment updates at own weights.')
    print('Paired PCG64 2459005. Max post-Adam relative length error',d['err'].max(),digest(d))
    b=Resample(64,2459005)
    n,u,v,y,x,z,p=d['hit'][:,-1,:,0].T
    b.emit('r2048 Y minus midpoint',y-(n+u)/2,lo=0)
    b.emit('r2048 X minus midpoint',x-(n+u)/2,hi=0)
    b.emit('r2048 U−X',u-x,lo=0)
    b.emit('r2048 Z−V',z-v,lo=0)
    b.finish()
    print('Mean step lengths in 256-step bins, N U V Y X Z B')
    print(d['dose'].mean(0).round(6))
    for k,r in enumerate(T):
        values=d['hit'][:,k,:,0]
        for a in ARMS[1:]:
            b.emit(f'r{r} {a}−N',values[:,ARMS.index(a)]-values[:,0])
        for a,q in [('Y','U'),('X','U'),('Z','U'),('B','U'),('Z','V'),('Y','B')]:
            b.emit(f'r{r} {a}−{q}',values[:,ARMS.index(a)]-values[:,ARMS.index(q)])
    print('Mean hit,H,C,L at r2048')
    for a,y in zip(ARMS,d['hit'][:,-1].mean(0)):
        print(a,y.round(6))


if __name__=='__main__':
    if 'report' in sys.argv: report()
    else: acquire('pilot' in sys.argv,'check' in sys.argv)
