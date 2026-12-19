"""A second decision test. Opposite changes of slope are required for each prefix."""
from functools import lru_cache
import sys
import time
import numpy as np

from engine import CACHE,ROOT,SIGNS,WIDTHS
from cube import split
from study import N,OTHER,CORE,RELEASE,load,key,digest

PREFIX=SIGNS[::2,:2]
PATTERN=np.array([1,-1,1,-1])[None,:,None]
FIELDS='count ordered curvature slope pair16 S16 accuracy own16 own_accuracy mean_curvature prefix4'.split()


@lru_cache(4)
def sample(n):
    return np.vstack([np.sort(abs(np.random.default_rng(seed).normal(size=(n,4))),axis=1)[:,::-1]
                      for seed in (1790300,1790301)])


def groups(x,j):
    u,h,v,l=x.T
    px=PREFIX[:,:,None]*np.stack([u,v] if j else [v,u])
    return px,np.stack([-h,-l,l,h])


def case(w,j,x,task,verify=False):
    a,r,o=split(w)
    px,last=groups(x,j)
    u,h,v,l=x.T
    h1=np.maximum(px[:,0,:,None]*a,0)
    h2=np.maximum(h1@r.T+px[:,1,:,None]*a,0)
    q=h2@r.T
    h3=np.maximum(q[:,None]+last[:,:,None]*a,0)
    z=h3@o.T
    g=z[:,:,:,j]-z[:,:,:,2]
    tau=PREFIX.prod(1)[:,None]*(-1 if task=='Q' else 1)
    req=tau[:,None]*PATTERN
    m=req*g
    f=tau[:,None]*g
    slopes=(f[:,0]>f[:,1])&(f[:,1]<f[:,2])&(f[:,2]>f[:,3])
    sL=(f[:,1]-f[:,0])/(h-l)
    sM=(f[:,2]-f[:,1])/(2*l)
    sR=(f[:,3]-f[:,2])/(h-l)
    curvature=(sM>sL)&(sM>sR)
    K=sM-(sL+sR)/2
    read=o[j]-o[2]
    count=min((read>0).sum(),(read<0).sum())>=2
    kink=np.divide(-q,a,out=np.full_like(q,np.inf),where=a!=0.)
    jump=tau[:,:,None]*(abs(a)*read)
    pos=(jump>0)&(kink>-h[:,None])&(kink<l[:,None])
    neg=(jump<0)&(kink>-l[:,None])&(kink<h[:,None])
    first=np.where(pos,kink,np.inf).min(2)
    second=np.where(neg,kink,-np.inf).max(2)
    ordered=first<second
    support=(z[:,:,:,j]+z[:,:,:,2])/2-z[:,:,:,1-j]
    strict=(m>0)&(support+m/2>0)
    own=strict
    if task=='N':
        # |x_i| always highest; the median is the lower or higher of j and 3.
        mult=PREFIX[:,1-j][:,None,None]*np.sign(last[None])
        ref=np.where((abs(last)<v)[None],tau[:,None],-mult)
        own=(g*ref>0)&(support+g*ref/2>0)
    pair=(m>0).all(1)
    ok=strict.all((0,1))
    assert not (pair&~slopes).any()
    assert not (pair&~ordered).any()
    assert count or not pair.any()
    assert not (slopes&~curvature).any()
    if verify:
        # Check the signed triangular kernel from hinge positions.
        shape=np.maximum(0,np.minimum(abs(kink)/l[:,None],(h[:,None]-abs(kink))/(h-l)[:,None]))
        predicted=(-np.sign(kink)*shape*jump/2).sum(-1)
        np.testing.assert_allclose(predicted,K,rtol=1.e-9,atol=1.e-8)
        rows=inputs(x,j)
        ids=truth(rows,task)
        ref=z.reshape(-1,3)
        assert np.array_equal(ref.argmax(1)==ids,own.ravel() |
                 ((np.sum(ref==ref.max(1,keepdims=True),axis=1)>1)&(ref.argmax(1)==ids)))
    stages=[count,count*ordered.all(0).mean(),count*(ordered&curvature).all(0).mean(),
            count*slopes.all(0).mean(),pair.all(0).mean(),ok.mean(),strict.mean(),
            own.all((0,1)).mean(),own.mean(),K.mean(),pair.mean()]
    assert np.all(np.diff(stages[:6])<=1e-12)
    return np.asarray(stages),ok


def inputs(x,j):
    px,last=groups(x,j)
    return np.stack(np.broadcast_arrays(px[:,0,None,:],px[:,1,None,:],last[None]),axis=-1).reshape(-1,3)


def truth(x,task):
    if task=='N':
        return x.argsort(1)[:,1]
    a,b,c=np.argsort(-abs(x),axis=1).T
    return np.where(np.sign(x).prod(1)*(1 if task=='P' else -1)>0,b,c)


def eval_w(w,t,n=1024,verify=False):
    return np.mean([case(w,j,sample(n),t,verify)[0] for j in (0,1)],0)


def record(pre,main,other,i,verify=False):
    out={}
    for d in WIDTHS:
        if d not in CORE and i>=OTHER:
            continue
        q=key(d)
        core=d in CORE
        a=main[q+'base'][i,[4,-1]] if core else other[q+'base'][i]
        forecast=pre[q+'pred'][i,4] if core else pre[q+'pred'][i]
        rows=[pre[q+'state'][i,0],forecast,*a]
        if core:
            rows.extend(main[q+arm+code][i,2] for arm in RELEASE for code in '+-')
        out[q]=np.stack([eval_w(w,'P',verify=verify) for w in rows])
        if i<OTHER:
            for task in 'NQ':
                out[key(d,task)]=eval_w(other[key(d,task)+'base'][i,0],task,verify=verify)
    return out


def data():
    return [load(k) for k in ('prefix','primary','transfer')]


def combine():
    table={}
    for i in range(N):
        with np.load(CACHE/f'cross{i}.npz') as f:
            for k,v in f.items():
                table.setdefault(k,[]).append(v)
    a={k:np.stack(v) for k,v in table.items()}
    assert all(len(v)==(N if k in ('P8_','P12_') else OTHER) for k,v in a.items())
    np.savez_compressed(ROOT/'cross.npz',**a)
    print('cross',digest(a))


def report(a):
    from report import Boot,line
    bp=Boot(N,1791000)
    bt=Boot(OTHER,1791001)
    def emit(name,rows):
        print(name,len(rows),*np.round(rows.mean(0),6))
    print('Paired absolute-rank reversals. Shared 2048 quadruples times both prefix orders.')
    print('First six probabilities nested. count = at least two readout coefficients of each sign.')
    print('ordered = necessary signed hinge pair in order on all four prefixes; curvature = both slope')
    print('changes signed correctly; slope = -,+,- secants. pair16 and S16 require all 16 answers.')
    print('N columns through accuracy use P labels. Last two accuracy columns use each own teacher.')
    print(*FIELDS)
    for d in WIDTHS:
        for j,t in enumerate(('cut','pred','actual','8192')):
            emit(key(d)+t,a[key(d)][:,j])
        for task in 'NQ':
            emit(key(d,task),a[key(d,task)])
        p=a[key(d)]
        b=bp if d in CORE else bt
        b.report(key(d)+'strict16',p[:,2,5],.02 if d==12 else None)
        b.report(key(d)+'forecast MAE',abs(p[:,2,5]-p[:,1,5]))
        b.report(key(d)+'positive-mass estimate',(p[:,2,5]>0).astype(float))
        print(key(d)+'nonzero strict16 count',(p[:,2,5]>0).sum())
        if d in CORE:
            line(key(d)+'count alone less than half of failures (1-share)',
                 1-b.mean(1-p[:,2,0])/b.mean(1-p[:,2,5]),.5)
            for j,tag in enumerate(RELEASE):
                vals=p[:,4+2*j]-p[:,5+2*j]
                emit(key(d)+tag+'+/-',vals)
                b.report(key(d)+tag+'+/- strict16',vals[:,5])
    bp.report('P16 d12 minus d8',a['P12_'][:,2,5]-a['P8_'][:,2,5],0.)
    x=avg_pair(a)
    for j,tag in enumerate(RELEASE):
        bp.report(tag+' pooled P16 +/-',x[:,4+2*j,5]-x[:,5+2*j,5])


def avg_pair(a):
    return (a['P8_']+a['P12_'])/2


if __name__=='__main__':
    if sys.argv[1]=='pilot':
        rows=[]
        for k in ('prefix','primary','transfer'):
            with np.load(CACHE/f'fixture_{k}.npz') as f:
                rows.append({name:v[None] for name,v in f.items()})
        t=time.process_time()
        v=record(*rows,0,True)
        print('Crossing fixture arrays',len(v),'CPU',time.process_time()-t)
    elif sys.argv[1]=='merge':
        combine()
    elif sys.argv[1]=='report':
        report(load('cross'))
    else:
        raw=data()
        for i in range(*map(int,sys.argv[1:3])):
            t=time.process_time()
            v=record(*raw,i,i<3)
            np.savez(CACHE/f'cross{i}.npz',**v)
            print(i,'crossing',len(v),round(time.process_time()-t,3),flush=True)

