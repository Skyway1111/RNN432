"""Clustered point estimates, uncertainty and failure cases for the frozen design."""
import sys
import time

import numpy as np
from experiment import ARMS,CORE,INDEPENDENT,LOCAL,RIVALS
from run import SPLITS,starts,block,seal

D,U,V,DEAD,RAY,JUMP,WRONG,ACC,MEAN,TIE=range(10)


def sign(v):
    return np.where(abs(v)<=1.e-12,0,np.sign(v))


def agree(v,w):
    return .5+.5*sign(v)*sign(w)


def select(a,b,c,d):
    return a*d/(b*c)


def ratio(a,b):
    return a/b


def score(error,total):
    return 1-error/total


def ident(x):
    return x


class Stats:
    """Resample whole initializations together before taking any ratio."""
    def __init__(self,n,t,draws):
        self.n=n
        self.t=t
        self.draws=draws
        self.rows=[]
        self.values=[]

    def add(self,label,*arrays,fn=None,lo=-np.inf,hi=np.inf):
        n=len(self.values)
        for a in arrays:
            self.values.append(np.asarray(a).reshape(self.n,-1).mean(1))
        self.rows.append((label,slice(n,len(self.values)),fn or (ratio if len(arrays)>1 else ident),lo,hi))

    def section(self,label):
        self.rows.append(label)

    def show(self):
        print(f'\nPointwise 95% paired start intervals, {self.draws} resamples')
        data=np.stack(self.values,1)
        samples=np.empty((self.draws+1,len(self.values)))
        samples[0]=data.mean(0)
        rng=np.random.default_rng([getattr(self,"seed",2227000),self.t])
        for i in range(1,self.draws+1,512):
            size=min(512,self.draws+1-i)
            ix=rng.integers(self.n,size=(size,self.n))
            offsets=np.arange(size)[:,None]*self.n
            counts=np.bincount((ix+offsets).ravel(),minlength=size*self.n).reshape(size,self.n)
            samples[i:i+size]=counts@data/self.n
        for r in self.rows:
            if isinstance(r,str):
                print('\n'+r)
                continue
            label,sl,fn,lo,hi=r
            with np.errstate(divide='ignore',invalid='ignore'):
                v=fn(*samples[:,sl].T)
            x,y=np.quantile(v[1:],[.025,.975])
            check=''
            if lo!=-np.inf or hi!=np.inf:
                check=('pass' if x>lo and y<hi else 'MISS')+f' ({lo},{hi})'
            print(f'{label:55} {v[0]: .8f} [{x: .8f},{y: .8f}] {check}'.rstrip())
            if not np.isfinite(v[1:]).all():
                print('  nonfinite replicates',np.sum(~np.isfinite(v[1:])),
                      'including undefined',np.isnan(v[1:]).sum())


def load(name,phase,omit):
    a=[block(name,phase,j) for j in starts(name)]
    return {k:np.concatenate([d[k] for d in a]) for k in a[0] if k not in omit}


def local(p,o,s):
    z=o['first'].mean(1)
    f=p['lf']
    print('\nOne exchanged update. D multiplied by the orientation coin.')
    print('arm      D          U          V       Dpred    U+Vpred  diagPred  GNcorrPred  U_ray  U_dead')
    for j,name in enumerate(LOCAL):
        row=np.r_[z[:,j,:3].mean(0),f[:,0,j,0].mean(),f[:,:,j,1:3].sum(-1).mean(0),
                  z[:,j,[RAY,DEAD]].mean(0)]
        print(f'{name:4}',*['% .8f'%x for x in row])
    s.section('P1. One fixed-state exchange')
    actual=z[:,:,U]+z[:,:,V]
    pred=f[:,:,:,1:3].sum(-1)
    for j in [0,1]:
        s.add(f'{LOCAL[j]} total predicted/observed',pred[:,0,j],actual[:,j],lo=.75,hi=1.3)
    s.add('J observed D × coin / predicted',z[:,1,D],f[:,0,1,D],lo=.65,hi=1.4)
    s.add('J signed D vs coin',agree(o['first'][:,:,1,D],1))
    s.add('J/N target U',z[:,1,U],z[:,0,U])
    s.add('fixed high/low C/L target U',z[:,3,U],z[:,4,U])
    s.add('fixed C/CF curvature control target U',z[:,3,U],z[:,5,U])
    s.add('pair Euclidean distance at exchange',o['dose'])
    err=abs(pred-actual[:,None])
    s.add('total L1 / actual mass all arms',err[:,0],actual)
    s.add('total MAE ratio actual C/diagonal',err[:,0],err[:,1])
    s.add('total MAE ratio actual C/GN correlations',err[:,0],err[:,2])
    s.add('total MAE ratio actual C/constant observed N',err[:,0],abs(actual-actual[:,:1]))
    s.add('one-step U from whole-ray flips',z[:,:,RAY],z[:,:,U])
    s.add('one-step U involving dead output',z[:,:,DEAD],z[:,:,U])
    print('\nFirst local pair, elapsed steps including pulse, orientation unchanged')
    print(' step  arm       D×coin        U          V')
    for step,col in zip((1,16,64,160),[o['first'][:,0],*o['paths'].transpose(1,0,2,3)]):
        for j,name in enumerate(LOCAL):
            print(f'{step:5} {name:5}',*['% .8f'%x for x in col[:,j,:3].mean(0)])
        s.add(f'pulse +{step} J/N mean |D|',abs(col[:,1,D]),abs(col[:,0,D]))
        s.add(f'pulse +{step} J/N mean U',col[:,1,U],col[:,0,U])
        s.add(f'pulse +{step} J D × coin',col[:,1,D])


def summary(label,z,names):
    print('\n'+label)
    print('arm    |D|          U          V       U_dead      U_ray    U_bothWrong    Δaccuracy    accuracy')
    for i,k in enumerate(names):
        x=z[...,i,:].reshape(-1,10)
        row=np.r_[abs(x[:,D]).mean(),x[:,[U,V,DEAD,RAY,WRONG,ACC,MEAN]].mean(0)]
        print(f'{k:4}',*['% .8f'%r for r in row])


def perf(p,o,s):
    paired=o['paired']
    z=paired[:,:,1]
    f=p['forecast'][:,:,0]
    d=z[:,:,D]
    n=paired[:,:,0]
    summary('At last assignment',o['end'],CORE)
    summary('After 32 ordinary steps, four complementary panels',paired,CORE)
    summary('After 32 ordinary steps, independent learners (|D| averages signed D across 24 pairings before taking its absolute value)',o['indep'],INDEPENDENT)
    summary('After 32 ordinary steps, first panel only',o['allpost'],ARMS)
    summary('After 256 ordinary steps',o['later'],CORE[:4])
    summary('After 1024 ordinary steps, first panel only',o['last'],CORE[:2])
    s.section('P2. Post-restoration comparison, all panels')
    s.add('A D signed agreement',agree(f,d),lo=.60)
    s.add('A D raw 1−MSE/E[D²]',(f-d)**2,d*d,fn=score,lo=.15)
    s.add('A/N mean |D|',abs(d),abs(n[:,:,D]),lo=1.25)
    for j in (4,3):
        c=paired[:,:,j]
        s.add(f'A/{CORE[j]} U/V selectivity',z[:,:,U],z[:,:,V],c[:,:,U],c[:,:,V],fn=select,lo=1.15)
    ind=o['indep']
    s.add('independent A/N U',ind[:,1,U],ind[:,0,U],lo=1.05)
    s.add('A |D|',abs(d))
    s.add('A minus N |D|',abs(d)-abs(n[:,:,D]))
    s.add('A U',z[:,:,U])
    s.add('A minus N U',z[:,:,U]-n[:,:,U])
    s.add('A/N U',z[:,:,U],n[:,:,U])
    s.add('A/N V',z[:,:,V],n[:,:,V])
    s.add('A/N U/V selectivity',z[:,:,U],z[:,:,V],n[:,:,U],n[:,:,V],fn=select)
    s.add('A/N U both wrong',z[:,:,WRONG],n[:,:,WRONG])
    s.add('A minus N paired mean accuracy',z[:,:,MEAN]-n[:,:,MEAN])
    s.add('A mean signed accuracy difference',z[:,:,ACC])
    s.add('A U whole-ray fraction',z[:,:,RAY],z[:,:,U])
    s.add('A U dead fraction',z[:,:,DEAD],z[:,:,U])
    s.add('A/N |D| outside shared rays',abs(d-z[:,:,JUMP]),abs(n[:,:,D]-n[:,:,JUMP]))
    s.add('A/N U outside shared rays',z[:,:,U]-z[:,:,RAY],n[:,:,U]-n[:,:,RAY])
    s.add('A/N U excluding shared rays and dead',z[:,:,U]-z[:,:,RAY]-z[:,:,DEAD],
          n[:,:,U]-n[:,:,RAY]-n[:,:,DEAD])
    s.add('A/N independent U excluding shared rays',ind[:,1,U]-ind[:,1,RAY],ind[:,0,U]-ind[:,0,RAY])
    s.add('independent A minus N U',ind[:,1,U]-ind[:,0,U])
    s.add('independent A/N V',ind[:,1,V],ind[:,0,V])
    s.add('independent A/N selectivity',ind[:,1,U],ind[:,1,V],ind[:,0,U],ind[:,0,V],fn=select)
    s.add('independent A/average-of-two U',ind[:,1,U],ind[:,-1,U])
    s.add('independent C/L target U',ind[:,6,U],ind[:,7,U])
    s.add('independent A/I target U',ind[:,1,U],ind[:,2,U])
    s.add('independent A/P target U',ind[:,1,U],ind[:,3,U])
    s.section('Signed forecasts of the same A assignment')
    for j,k in enumerate(RIVALS):
        y=p['forecast'][:,:,j]
        s.add(f'{k} signed agreement',agree(y,d))
        s.add(f'{k} D MAE',abs(y-d))
        s.add(f'{k} D raw 1−MSE/E[D²]',(y-d)**2,d**2,fn=score)
        if j:
            s.add(f'joint Gaussian / {k} D MAE',abs(f-d),abs(y-d))
    s.add('A projection E[D sign(forecast)]',d*sign(f))
    s.add('A slope through origin',d*f,f*f)
    s.add('A mean |forecast| / mean |D|',abs(f),abs(d))
    s.add('A mean absolute forecast error in U',abs(p['cond'][:,:,U]-z[:,:,U]))
    s.add('A forecast/actual U, conditional',p['cond'][:,:,U],z[:,:,U])
    s.add('A forecast/actual U, marginal over coins',p['pop'][:,0,U],z[:,:,U])
    s.add('A forecast/actual U, independent',p['pop'][:,1,U],ind[:,1,U])
    s.add('N forecast/actual U, independent',p['pop'][:,2,U],ind[:,0,U])
    s.add('A/N forecast independent U',p['pop'][:,1,U],p['pop'][:,2,U])
    s.add('A non-ray raw 1−MSE/E[D²]',
          (f-p['cond'][:,:,JUMP]-d+z[:,:,JUMP])**2,(d-z[:,:,JUMP])**2,fn=score)
    s.add('A non-ray sign agreement',agree(f-p['cond'][:,:,JUMP],d-z[:,:,JUMP]))
    s.add('A observed D² from largest 1% by predicted risk',
          d*d*(p['pop'][:,0,U]>=np.quantile(p['pop'][:,0,U],.99))[:,None],d*d)
    s.add('A absolute observed D > .01',abs(d)>.01)
    s.add('A absolute observed D > .05',abs(d)>.05)
    s.add('A predicted center distance from true midpoint',o['error'])
    s.section('After routing stops')
    for zeta,k in [(o['end'],0),(paired,HORIZON),(o['later'],256),(o['last'][:,None],1024)]:
        a=zeta[:,:,1];b=zeta[:,:,0]
        s.add(f'+{k} A/N |D|',abs(a[:,:,D]),abs(b[:,:,D]))
        s.add(f'+{k} A/N U',a[:,:,U],b[:,:,U])
        s.add(f'+{k} A D × sign of +32 forecast',a[:,:,D]*sign(f[:,:a.shape[1]]))
        s.add(f'+{k} A sign of +32 forecast',agree(a[:,:,D],f[:,:a.shape[1]]))
        s.add(f'+{k} A/N U outside rays',a[:,:,U]-a[:,:,RAY],b[:,:,U]-b[:,:,RAY])
        s.add(f'+{k} A minus N accuracy',a[:,:,MEAN]-b[:,:,MEAN])


HORIZON=32


def controls(p,o,s):
    paired=o['paired']
    z=paired[:,:,1]
    d=z[:,:,D]
    c=o['allpost']
    e=o['edge']
    s.section('P3. Directed assignments and coordinate forecasts')
    s.add('A/I |D| vs immediate',abs(d),abs(paired[:,:,2,D]),lo=1.10)
    s.add('edge e predicted sign of weight displacement',agree(e[:,:,0,5],e[:,:,0,6]),lo=.60)
    for j in range(2,len(ARMS)):
        k=ARMS[j]
        s.add(f'A/{k} |D| first panel',abs(c[:,1,D]),abs(c[:,j,D]),
              lo=1 if k in ('G','F','H','D','R','T') else -np.inf)
    for j in (2,3,4,5,6,7):
        s.add(f'A/{CORE[j]} |D| all panels',abs(d),abs(paired[:,:,j,D]))
    s.add('A/P actual distance',o['distance'][:,:,1],o['distance'][:,:,3])
    s.add('A/P predicted squared distance',p['var'][:,1,1],p['var'][:,3,1])
    s.add('A/N actual distance',o['distance'][:,:,1],o['distance'][:,:,0])
    s.add('A/N predicted squared distance',p['var'][:,1,1],p['var'][:,0,1])
    for j,k in enumerate(('N','I','P','B')):
        x=o['equal'][:,:,:,j]
        s.add(f'A/{k} |D| at matched distance',abs(x[:,:,0,D]),abs(x[:,:,1,D]))
        s.add(f'A/{k} U/V at matched distance',x[:,:,0,U],x[:,:,0,V],x[:,:,1,U],x[:,:,1,V],fn=select)
    for j,k in enumerate(('e','R','O','matched |Δw|','largest |Δw|','largest |G0|')):
        row=e[:,:,j]
        s.add(f'{k} sign of Δw',agree(row[:,:,5],row[:,:,6]))
        s.add(f'{k} signed D after transferring that weight',agree(row[:,:,2],row[:,:,1]))
        s.add(f'{k} mean |D| after transfer',abs(row[:,:,2]))
        s.add(f'{k} mean absolute weight displacement',abs(row[:,:,5]))
    s.add('e/matched |Δw| transfer |D|',abs(e[:,:,0,2]),abs(e[:,:,3,2]))
    s.add('e/largest |Δw| transfer |D|',abs(e[:,:,0,2]),abs(e[:,:,4,2]))
    s.add('e/largest |G0| transfer |D|',abs(e[:,:,0,2]),abs(e[:,:,5,2]))
    s.add('e is recurrent',e[:,:,0,0]<20)
    s.add('e transfer D same sign as full D',agree(e[:,:,0,2],d))
    s.add('site forecast RMS unfiltered kick / sham',
          p['energy'][np.arange(s.n),p['sites'][:,0]],p['energy'][np.arange(s.n),p['sites'][:,1]])
    for j,k in enumerate(('X','Y')):
        q=c[:,1,D]-c[:,8+j,D]
        y=p['attacks'][:,0,j]
        s.add(f'A−{k} D sign',agree(q,y))
        s.add(f'A−{k} D × predicted sign',q*sign(y))
        s.add(f'A−{k} predicted |D difference|',abs(y))
        s.add(f'A−{k} actual |D difference|',abs(q))
    s.add('one-site sign reversal |A−X| / |A−Y|',abs(c[:,1,D]-c[:,8,D]),abs(c[:,1,D]-c[:,9,D]))
    s.add('one-site sign reversal X/Y |D|',abs(c[:,8,D]),abs(c[:,9,D]))
    s.add('guarded K/A U/V',paired[:,:,5,U],paired[:,:,5,V],z[:,:,U],z[:,:,V],fn=select)
    s.add('fixed high/low C/L |D|',abs(paired[:,:,6,D]),abs(paired[:,:,7,D]))
    s.add('fixed high/low C/L U',paired[:,:,6,U],paired[:,:,7,U])
    s.add('fixed C/CF curvature control |D|',abs(c[:,6,D]),abs(c[:,19,D]))
    s.add('C/N |D|',abs(paired[:,:,6,D]),abs(paired[:,:,0,D]))
    s.add('L/N |D|',abs(paired[:,:,7,D]),abs(paired[:,:,0,D]))
    s.section('Sensitivity to fixed target and large shifts')
    for j,pair in enumerate(('01','02','12')):
        keep=(p['idx']%3==j)[:,None]
        s.add(f'{pair} A/N |D|',keep*abs(d),keep*abs(paired[:,:,0,D]))
        s.add(f'{pair} A signed agreement',keep*agree(d,p['forecast'][:,:,0]),keep)
    print('\nExploratory influence of removing each whole start (range over deletions)')
    for name,num,den in [('A/N |D|',abs(d),abs(paired[:,:,0,D])),
                         ('A/I |D|',abs(d),abs(paired[:,:,2,D])),
                         ('independent A/N U',o['indep'][:,1,U],o['indep'][:,0,U]),
                         ('1−R²',(d-p['forecast'][:,:,0])**2,d**2)]:
        a,b=[x.reshape(s.n,-1).mean(1) for x in (num,den)]
        r=(a.sum()-a)/(b.sum()-b)
        print(name,r.min(),r.max(),'min/max omitted indices',p['idx'][[r.argmin(),r.argmax()]])
    ray=z[:,:,JUMP]
    print('starts with |D|, U_ray, |nonray D|, dead U >.01 at least once',
          *[(abs(x)>.01).any(1).sum() for x in (d,z[:,:,RAY],d-ray,z[:,:,DEAD])])
    print('starts with all-zero current/terminal signed response',
          *(np.all(p[k]==0,axis=1).sum() for k in ('current','target')))
    print('start index, replica, largest absolute error, forecast, D, jump, U, V, selected coordinate')
    for i,j in zip(*np.unravel_index(np.argsort(abs(d-p['forecast'][:,:,0]).ravel())[-10:][::-1],d.shape)):
        f=p['forecast'][i,j,0]
        print(int(p['idx'][i]),int(j),' '.join('%.8f'%x for x in
              (abs(f-d[i,j]),f,d[i,j],ray[i,j],z[i,j,U],z[i,j,V])),int(e[i,j,0,0]))


def report(name,draws=20000):
    start=time.process_time()
    t,first,n=SPLITS[name]
    print('\n',name,'age',t,'n',n,'first index',first,'no exclusions')
    print('Forecast seal',seal(name,'forecast'))
    print('Outcome seal',seal(name,'observe'))
    p=load(name,'forecast',('rules','pressure'))
    o=load(name,'observe',('weights','allstates'))
    np.testing.assert_array_equal(p['idx'],np.arange(first,first+n))
    np.testing.assert_array_equal(p['idx'],o['idx'])
    np.testing.assert_allclose(o['allpost'][:,:len(CORE)],o['paired'][:,0])
    s=Stats(n,t,draws)
    local(p,o,s)
    perf(p,o,s)
    controls(p,o,s)
    s.show()
    ms=np.column_stack([p['prefix_time'],p['timers'],o['timing']])*1000
    print('\nMeasured per-start thread CPU ms, average and p10/p50/p90')
    labels='prefix block0 restH center_and_atoms frozen_controls routes finite conditional local pulse repeat independent'
    for k,v in zip(labels.split(),ms.T):
        print(f'{k:20} {v.mean():8.3f}',*['%.3f'%q for q in np.quantile(v,[.1,.5,.9])])
    print('analysis CPU s',round(time.process_time()-start,3),flush=True)


if __name__=='__main__':
    report(*([sys.argv[1]]+[int(v) for v in sys.argv[2:]]))
