"""Change the inherited part of v only in the first or last half of recovery."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import process_time
import numpy as np
from model import AGE,HERE,RNG,advance,batches
from trial import digest,collect

CUT=1024
ARMS=('N','U','both','early','late')
TAPS=(256,CUT,1280,1536,2048)


def split(u,v,delta):
    # beta^CUT times the difference in the inherited term. Keep every subsequent gradient.
    early=v.copy()
    late=u.copy()
    old=.999**CUT*delta
    early[2]-=old
    late[2]+=old
    assert (early[2]>=0).all() and (late[2]>=0).all()
    return early,late


def replicate(i,d,pilot):
    if pilot:
        stream,xseed=2440950+i,2440970+i
    else:
        stream,xseed=2454000+i,2455000+i
    rng=RNG([stream,AGE])
    _,n,u=d['before'][i]
    z={'N':n.copy(),'U':u.copy(),'both':u.copy()}
    z['both'][2]=n[2]
    delta=n[2].astype(float)-u[2]
    trace=[]
    t=0
    for r in TAPS:
        if t==CUT:
            z['early'],z['late']=split(z['U'],z['both'],delta)
        for offset in range(t,r,256):
            q=batches(rng,min(r-offset,256))
            for s in z.values():
                advance(s,AGE+1024+offset,q)
        t=r
        w=np.stack([z[a][0] for a in z])
        trace.append(w if len(w)==5 else w[[0,1,2,2,1]])
    return dict(w=np.stack(trace),seed=xseed)


def score(d):
    def one(i):
        x=RNG([d['seed'][i],AGE]).normal(size=(8192,10))
        top,y=x.argsort(axis=1,kind='stable')[:,[-1,-2]].T
        H=top==9
        C=y==9
        L=~(H|C)
        out=[]
        for t,w in enumerate(d['w'][i]):
            rows=[]
            for v in w[:3 if t<2 else 5]:
                a,r,o=np.split(v.astype(float),[16,272])
                h=np.zeros((len(y),16))
                for u in x.T:
                    h=(h@r.reshape(16,16).T+u[:,None]*a).clip(0)
                hit=(h@o.reshape(10,16).T).argmax(1)==y
                rows.append([hit.mean(),hit[H].mean(),hit[C].mean(),hit[L].mean()])
            out.append(rows if t>=2 else [rows[k] for k in (0,1,2,2,1)])
        return np.stack(out)
    with ThreadPoolExecutor(2) as pool:
        return np.stack(list(pool.map(one,range(len(d['w'])))))


def acquire(n,pilot=False,check=False):
    tic=process_time()
    path='.cache/8192_22_24.npz' if pilot else 'raw8192.npz'
    with np.load(HERE/path) as r:
        d={'before':r['before']}
    with ThreadPoolExecutor(2) as pool:
        rows=[]
        for k,line in enumerate(pool.map(lambda i:replicate(i,d,pilot),range(n))):
            rows.append(line)
            if not (k+1)%16: print('window',k+1,round(process_time()-tic,2),flush=True)
    z=collect(rows)
    z['hit']=score(z)
    print('window digest',digest(z))
    if pilot:
        print('window development',z['hit'].shape)
    elif check:
        with np.load(HERE/'window.npz') as f:
            assert digest(dict(f))==digest(z)
    else:
        np.savez(HERE/'window.npz',**z)


def report():
    from report import Resample
    with np.load(HERE/'window.npz') as f:
        data=dict(f)
    z=data['hit']
    b=Resample(len(z),2459004)
    print('\nTIMING. Fresh ordinary suffix after 8192 intervention.',digest(data))
    print('First',len(z),'paired release states. New noise [2454000+i,8192]. 8192 rows [2455000+i,8192].')
    print('Only inherited v replaced by N. Both = throughout. Early = first 1024 ordinary steps.')
    print('Late = last 1024. To switch, add or subtract .999^1024 (v_N(0)−v_U(0)), retaining all newer contributions.')
    print('W and m unchanged at switches. Fresh suffix, same starts. Paired PCG64 2459004.')
    t=b.emit
    n,u,both,early,late=z[:,-1,:,0].T
    t('r2048 fresh U−N',u-n,lo=0)
    t('r2048 fresh U−both',u-both,lo=0)
    t('r2048 fresh late−early',late-early,lo=0)
    t('r2048 fresh early−U',early-u,hi=0)
    b.finish()
    print('Timing diagnostics, accuracy U−N then U minus reset, including fractional decompositions.')
    for k,r in enumerate(TAPS):
        print('return',r)
        n,u,both,early,late=z[:,k,:,0].T
        t(f'{r} U−N',u-n)
        t(f'{r} both−N',both-n)
        t(f'{r} U−both',u-both)
        if r>CUT:
            t(f'{r} U−early',u-early)
            t(f'{r} U−late',u-late)
            t(f'{r} early−both',early-both)
            t(f'{r} late−both',late-both)
            t(f'{r} interaction U+both−early−late',u+both-early-late)
            t(f'{r} early damage minus late damage',late-early)
        for label,v in zip(ARMS,z[:,k].mean(0)):
            print(f'{label:8s} hit,H,C,L',v.round(6))
    ref=np.load(HERE/'panels.npz')[str(AGE)]
    with np.load(HERE/'raw8192.npz') as f:
        names=['onset']+list(f['names'])
        j=f['j'][:len(z)]
        neg=f['before'][np.arange(len(z)),0,0,j]<0
    for label,metric in (('benefit',u-n),('v cost',u-both),('early cost',u-early),('late cost',u-late)):
        b.emit(label+' negative',metric,mask=neg)
        b.emit(label+' positive',metric,mask=~neg)
    original=ref[:len(z),names.index('U:2048'),0]-ref[:len(z),names.index('N:2048'),0]
    t('fresh minus initial U−N',u-n-original)
    t('same direction U−N',.5*(1+np.sign((u-n)*original)))
    print('Observed correlation of two suffix benefits',np.corrcoef(u-n,original)[0,1])


if __name__=='__main__':
    if sys.argv[1]=='report': report()
    else: acquire(int(sys.argv[1]),'pilot' in sys.argv,'check' in sys.argv)
