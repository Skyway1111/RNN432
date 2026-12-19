"""Independent recurrence and grading. No shared panel functions."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys
import numpy as np
import torch
from torch.nn import functional as F

from model import HERE, RNG
from trial import digest,collect,AGES,MAIN,SWAPS

EXTRA=('N:0','U:0','H:0','P:0','N:1024','U:1024','H:1024','P:1024',
       *[a+':2048' for a in MAIN], 'NR:2048','UR:2048','Ncontext:2048',
       'Umom:2048','Nmom:2048','Urow:2048','Nrow:2048','Uv:2048','UvGlobal:2048',
       'N:8192','U:8192','N:16384','U:16384')


def check_metrics(w,samples,j):
    a,r,o=torch.tensor(w,dtype=torch.float64).split([16,256,160])
    r=r.reshape(16,16)
    o=o.reshape(10,16)
    u=torch.tensor(samples,dtype=torch.float64)
    hits=u.sort(dim=1,stable=True).indices
    mask=hits[:,-1]==9
    last=hits[:,-2]==9
    state=torch.zeros((len(u),16),dtype=u.dtype)
    levels=[]
    for x in u.T:
        z=F.linear(state,r)
        levels.append(-z/a)
        state=F.relu(z+torch.outer(x,a))
    scores=F.linear(state,o)
    choice=scores.argmax(1)
    correct=(choice==hits[:,-2]).double()
    past=F.pad(torch.cummax(u[:,:-1].clamp_min(0.),dim=1).values,(1,0))
    thresholds=torch.stack(levels,dim=1)
    error=((thresholds-past[:,:,None])**2).mean((0,1))
    q=torch.special.ndtr(thresholds[:,:,j])-torch.special.ndtr(past)
    return np.array([correct.mean(),F.cross_entropy(scores,hits[:,-2]),correct[mask].mean(),
                     correct[last].mean(),correct[~(mask|last)].mean(),
                     (choice[mask]==9).double().mean(),(choice[~(mask|last)]==9).double().mean(),
                     (choice==hits[:,-1]).double().mean(),(choice==hits[:,-3]).double().mean(),
                     scores.softmax(1).max(1).values.mean(),error.argmin(),q.mean(),q.abs().mean(),
                     error[j],(thresholds[:,:,j]-past).mean(),q[:,-1].mean(),q.clamp_min(0).mean(),
                     (-q).clamp_min(0).mean(),*[correct[hits[:,-2]==k].mean() for k in range(10)]])


def read(key):
    with np.load(HERE/f'{key}.npz') as f:
        return dict(f)


def validate():
    ref=read('panels')
    for age in AGES:
        d=read(f'raw{age}')
        labels=['N:0','U:0','N:2048','U:2048','H:2048','P:2048','U:8192']
        if age==8192:
            labels+=['L:2048','R:2048','Uv:2048','UvGlobal:2048','NR:2048']
        ids=[list(d['names']).index(k) for k in labels]
        def one(i):
            j=d['j'][i]
            samples=RNG([2450000+i,age]).normal(size=(2048,10))
            assert check_metrics(d['before'][i,0,0],samples,j)[10]==j
            samples=RNG([2452000+i,age]).normal(size=(4096,10))
            out=np.stack([check_metrics(w,samples,j) for w in d['w'][i,ids]])
            gold=ref[str(age)][i,np.array(ids)+1,:out.shape[1]]
            np.testing.assert_allclose(out,gold,rtol=1e-10,atol=1e-11)
            return abs(gold-out).max()
        with ThreadPoolExecutor(2) as pool:
            values=list(pool.map(one,range(len(d['j']))))
        print('Torch independent role selection and panel',age,'models',len(values)*len(ids),
              'maximum absolute discrepancy',max(values),flush=True)


def answers(w,x):
    h=np.zeros((len(x),16))
    a,r,o=np.split(w.astype(float),[16,272])
    r=r.reshape(16,16)
    for u in x.T:
        h=(h@r.T+np.outer(u,a)).clip(0)
    return (h@o.reshape(10,16).T).argmax(1)


def extra_case(i,d,stock=None,n=32768):
    x=RNG([2457000+i,8192]).normal(size=(n,10))
    gold=x.argsort(axis=1,kind='stable')[:,-2]
    idx=[list(d['names']).index(k) for k in EXTRA]
    wins=np.array([answers(w,x) for w in d['w'][i,idx]])
    correct=wins==gold
    paired=[]
    for k,v in enumerate(EXTRA):
        r=v.split(':')[1]
        ref=EXTRA.index('N:'+r)
        pared=EXTRA.index('U:'+r)
        paired.append([correct[k].mean(),(wins[k]!=wins[ref]).mean(),
                       (correct[k]&~correct[ref]).mean(),(~correct[k]&correct[ref]).mean(),
                       (wins[k]!=wins[pared]).mean()])
    audits=None
    if stock is not None and i<len(stock['w']):
        audits=[]
        for k,nm in enumerate(stock['names']):
            a,r=nm.split(':')
            source=f'{a}:{int(r)-1024}'
            if source not in d['names']:
                continue
            w0=d['w'][i,list(d['names']).index(source)]
            w1=stock['w'][i,k]
            win1=answers(w1,x)
            win0=wins[EXTRA.index(source)] if source in EXTRA else answers(w0,x)
            audits.append([(win0==gold).mean(),(win1==gold).mean(),(win0!=win1).mean(),
                           np.linalg.norm(w1-w0)/np.linalg.norm(w0),abs(w1-w0).max()])
    return paired,audits


def extra(check=False):
    d=read('raw8192')
    stock=read('stock')
    with ThreadPoolExecutor(2) as pool:
        z=list(pool.map(lambda i:extra_case(i,d,stock),range(len(d['j']))))
    main,audit=zip(*z)
    result=dict(paired=np.stack(main),audit=np.stack(audit[:len(stock['w'])]))
    if check:
        assert digest(result)==digest(read('extra'))
    else:
        np.savez(HERE/'extra.npz',**result)
    print('independent panel',digest(result))


def report():
    from report import Resample
    stock=read('stock')
    data=read('raw8192')
    extra=read('extra')
    z=extra['paired']
    print('\nRepeat measurement on 32768 new rows per start [2457000+i,8192].',digest(extra))
    print('hit disagreement vs N repairs losses disagreement vs U')
    for k,a in enumerate(EXTRA):
        print(a,z[:,k].mean(0).round(6))
    def score(name):
        return z[:,EXTRA.index(name),0]
    b=Resample(len(z),2459001)
    for a in EXTRA:
        if a.startswith('N:'):
            continue
        n='N:'+a.split(':')[1]
        b.emit(f'New panel {a}−{n}',score(a)-score(n))
    for a in ('H','P','L','R','Uv','UvGlobal'):
        b.emit(f'New panel r2048 U−{a}',score('U:2048')-score(a+':2048'))
    m=extra['audit']
    labels=[a for a in stock['names'] if a.split(':')[1]!='1']
    print('Stock PyTorch n',len(m),digest(stock),'max row/rest relative mismatch',stock['worst'].max(0))
    print('t from onset. Mean custom hit, Torch hit, disagreement, relative W difference, max absolute difference')
    for k,a in enumerate(labels):
        print(a,m[:,k].mean(0).round(7))
    bs=Resample(len(m),2459002)
    for r,arms in [(1024,['U','H','L','P']),(3072,['U','H','L','P','Uv','NR'])]:
        for a in arms:
            delta=m[:,labels.index(f'{a}:{r}')]-m[:,labels.index(f'N:{r}')]
            bs.emit('Stock '+a+'−N at '+str(r),delta[:,1])
            bs.emit('Stock minus main '+a+'−N at '+str(r),delta[:,1]-delta[:,0])


if __name__=='__main__':
    torch.set_num_threads(1)
    op=sys.argv[1]
    if op=='validate': validate()
    elif op=='report': report()
    else: extra(op=='check')
