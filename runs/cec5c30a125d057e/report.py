"""Registered paired comparisons, then diagnostic contrasts. Units are fractions."""
import sys
import memory
import numpy as np
from model import AGE, HERE, RNG
from panel import KEYS, full
from trial import AGES, TAPS, MAIN, SIDE, SWAPS, digest


class Resample:
    def __init__(self,n,seed=2459000):
        b=RNG(seed).integers(n,size=(20000,n))
        index=b+np.arange(len(b))[:,None]*n
        self.w=np.bincount(index.ravel(),minlength=b.size).reshape(b.shape)/n
        self.tests=[]
        self.draws=[]

    def mean(self,x,mask=None):
        x=np.asarray(x,float)
        if mask is None:
            return np.r_[x.mean(),self.w@x]
        count=self.w@mask
        assert (count>0).all()
        return np.r_[x[mask].mean(),(self.w@(x*mask))/count]

    def gap(self,x,first):
        return self.mean(x,first)-self.mean(x,~first)

    def emit(self,name,x,lo=-np.inf,hi=np.inf,mask=None,estimate=False):
        z=x if estimate else self.mean(x,mask)
        l,r=np.quantile(z[1:],[.025,.975])
        test=''
        if np.isfinite(lo) or np.isfinite(hi):
            ok=l>lo and r<hi
            self.tests.append((name,lo,hi,ok))
            self.draws.append(z)
            test=(' PASS' if ok else ' MISS')+f' ({lo:g},{hi:g})'
        print(f'{name:43s} {z[0]:+.6f} [{l:+.6f},{r:+.6f}]{test}')

    def finish(self):
        misses=[name for name,lo,hi,ok in self.tests if not ok]
        print(f'Pointwise {len(self.tests)-len(misses)}/{len(self.tests)}, misses',*misses,sep=' | ')
        # Diagnostic family band over all registered main and secondary endpoints.
        z=np.array(self.draws)
        sd=z[:,1:].std(1)
        critical=np.quantile(np.max(abs(z[:,1:]-z[:,:1])/np.maximum(sd[:,None],1e-30),0),.95)
        fails=[name for (name,lo,hi,_),mu,e in zip(self.tests,z[:,0],sd*critical)
               if not lo<mu-e or not mu+e<hi]
        print('Exploratory joint 95% max-deviation critical',round(critical,4),
              'survive',len(self.tests)-len(fails),'misses',*fails,sep=' | ')


class Cohort:
    def __init__(self,age,data,scores):
        self.age=age
        self.data=data
        self.names=['onset']+list(data['names'])
        self.val=scores
        self.j=data['j']
        self.neg=data['before'][np.arange(len(self.j)),0,0,self.j]<0
        self.pre=data['before']
        self.idx={k:i for i,k in enumerate(self.names)}
        assert len(self.names)==scores.shape[1]
        assert len(KEYS)==scores.shape[-1]

    def v(self,arm='U',r=2048,metric='hit'):
        name='onset' if arm=='onset' else f'{arm}:{r}'
        return self.val[:,self.idx[name],KEYS.index(metric)]

    def diff(self,arm='U',r=2048,key='hit',ref='N'):
        return self.v(arm,r,key)-self.v(ref,r,key)

    def release_log_ratio(self,region=slice(None)):
        return .5*np.log(self.pre[:,2,2,region].astype(float).sum(-1)/
                         self.pre[:,1,2,region].astype(float).sum(-1))


def registered(cases,b):
    c=cases[AGE]
    d=c.diff
    t=b.emit
    mid=d()/2
    print('\nREGISTERED. P1 delayed benefit')
    t('r0 U−N',d(r=0),hi=-.015)
    t('r256 U−N',d(r=256),hi=0)
    t('r2048 U−N',d(),lo=.01)
    t('r2048 minus r1024 U−N',d()-d(r=1024),lo=0)
    t('r8192 minus r2048 U−N',d(r=8192)-d(),hi=0)
    t('r0 H record U−N',d(r=0,key='H'),hi=0)
    t('r2048 L other U−N',d(key='L'),lo=0)
    print('P2 age and sign at onset')
    for age in (4096,16384):
        t(f'r2048 U−N 8192 minus {age}',d()-cases[age].diff(),lo=0)
    t('r0 U−N 4096 minus 8192',cases[4096].diff(r=0)-d(r=0),lo=0)
    t('r2048 U−N negative minus positive',b.gap(d(),c.neg),lo=0,estimate=True)
    for label,m in [('negative',c.neg),('positive',~c.neg)]:
        t(f'exposure64 U−N Q {label}',d(r=-960,key='Q'),mask=m,lo=0)
    print('P3 exposure controls')
    for a in 'LR':
        t(f'r2048 U−{a}',d(ref=a),lo=.01)
    t('r2048 H−N',d('H'),lo=0)
    t('r2048 U−H',d(ref='H'),lo=-.01,hi=.01)
    print('P4 release halfway = average of U,N accuracies at r2048')
    for label in ('mom','row'):
        t(f'U{label} minus halfway',d('U'+label)-mid,lo=0)
        t(f'N{label} minus halfway',d('N'+label)-mid,hi=0)
    print('P5 release connection transfers')
    t('r0 U−N |a_j|',abs(c.v('U',0,'aj'))-abs(c.v('N',0,'aj')),lo=1)
    t('r0 U−N R off-self column norm',d(r=0,key='col'),hi=-.35)
    t('r0 U−N O other centered norm',d(r=0,key='otherOut'),lo=.30)
    for ref in ('N','Nrow','Nout'):
        t(f'r2048 negative NR−{ref}',d('NR',ref=ref),lo=.005 if ref=='N' else 0,mask=c.neg)
    t('r2048 NR−N negative minus positive',b.gap(d('NR'),c.neg),lo=.02,estimate=True)
    t('Uout minus halfway',d('Uout')-mid,lo=0)
    t('UR minus halfway',d('UR')-mid,hi=0)
    t('Ntilt−N',d('Ntilt'),lo=-.005,hi=.005)
    print('P6 optimizer only at release')
    t('r0 log RMS g U/N',c.release_log_ratio(),hi=-.1)
    t('r1024 U−Uv',d(r=1024,ref='Uv'),lo=.003)
    t('r1024 Um−Uv',d('Um',1024,ref='Uv'),lo=.002)
    t('r1024 UvRow−Uv',d('UvRow',1024,ref='Uv'),lo=0)
    t('r2048 U−Uv',d(ref='Uv'),lo=0)
    t('r2048 U−Uv positive minus negative',b.gap(d(ref='Uv'),~c.neg),lo=0,estimate=True)
    t('r2048 UvGlobal−Uv',d('UvGlobal',ref='Uv'),lo=-.005,hi=.005)
    print('P7 no donor or ranks in extra update')
    t('exposure64 P−N Q',d('P',-960,'Q'),lo=0)
    t('r0 P−N',d('P',0),hi=0)
    t('r2048 P−N',d('P'),lo=.005)
    t('r2048 P−K',d('P',ref='K'),lo=0)
    b.finish()


def summary(a):
    return ' '.join(f'{v: .5f}' for v in a)


def quality(c):
    z=c.data['d']
    arms=MAIN if c.age==AGE else SIDE
    print('\nONSET',c.age,'n',len(z),'positives',sum(~c.neg),'negatives',sum(c.neg),
          'finite',np.isfinite(c.val).all(axis=(1,2)).sum(),'raw',digest(c.data))
    print('mean absolute extra gradient, realized row and rest, pre-match row and rest, full step, '
          'negative sign frequency, zero dose frequency, total active-direction fallbacks')
    for k,a in enumerate(arms):
        v=z[:,k]
        print(a,summary(v.mean(0)[[0,1,2,3,4,6,12,13]]),int(v[:,11].sum()))
    print('largest relative dose errors: raw extra, row, remaining, full step')
    for k,a in enumerate(arms):
        if a not in 'HRAILG': continue
        col=[a in 'HRAI',a in 'HRIL',a in 'HRIL',a in 'HRILG']
        print(a,' '.join(f'{x:.7g}' if yes else '-' for yes,x in zip(col,z[:,k,7:11].max(0))))
    print('onset hit,CE,Q,|Q| per input, squared threshold error, role agreement, |a|, veto')
    print(summary([c.v('onset',0,k).mean() for k in 'hit ce Q absQ Tmse'.split()]+[
        (c.v('onset',0,'role')==c.j).mean(),abs(c.v('onset',0,'aj')).mean(),c.v('onset',0,'veto').mean()]))
    print('Q is mean Phi(T)−Phi(max(0,previous)), absQ is mean absolute difference. Orientation from onset.')


def course(c,b):
    d,v,t=c.diff,c.v,b.emit
    print('Accuracy fractions, paired differences. H,C,L denote last largest, second and below.')
    times=TAPS+((16384,) if c.age==AGE else ())
    print('r Nhit Uhit U−N(H C L lastH CE Q absQ) U−N first-choice max,third; changed role frac, hit wins')
    for r in times:
        num=[v(a,r).mean() for a in 'NU']+[d(r=r,key=k).mean() for k in
            'H C L lastH ce Q absQ pickMax pickThird'.split()]
        print(f'{r:6d}',summary(num+[(v('U',r,'role')!=v('N',r,'role')).mean()]),(d(r=r)>0).sum())
    for r in times:
        t(f'{c.age} U−N hit at r{r}',d(r=r))
    for r in (0,2048,8192):
        for metric in ('H','C','L','ce','lastH','pickMax','pickThird'):
            t(f'{c.age} r{r} U−N {metric}',d(r=r,key=metric))
        print('r',r,'conditional accuracy by true slot 1..10')
        for arm in ('N','U'):
            print(arm,summary(v(arm,r,f'hit{k}').mean() for k in range(1,11)))
        print('Δ',summary(d(r=r,key=f'hit{k}').mean() for k in range(1,11)))
    print('Per-start paired hit quintiles, wins ties losses, signs conditional on preselected orientation')
    for r in (0,256,1024,2048,8192):
        x=d(r=r)
        print(r,summary(np.quantile(x,[0,.2,.4,.6,.8,1])),sum(x>0),sum(x==0),sum(x<0))
        for name,m in [('negative',c.neg),('positive',~c.neg)]:
            t(f'{c.age} r{r} U−N {name}',x,mask=m)
    for a in ('H','P'):
        t(f'{c.age} r0 {a}−N',d(a,0))
        t(f'{c.age} r2048 {a}−N',d(a))
        t(f'{c.age} r2048 U−{a}',d(ref=a))
    print('U−N learning by orientation: input a, residual input norm, centered last veto, '
          '|a| times veto, O other and total, R off-self row and col, R rest, −self, '
          'scaled row and col, source weight, pulse RMSE, signed source strength, '
          'changed cue sender, changed threshold unit')
    for r in (-960,0,256,1024,2048,8192):
        for name,m in [('neg',c.neg),('pos',~c.neg)]:
            keys='aj inRest veto gain otherOut outNorm row col otherR self incoming outgoing contact pulseRMS fromSrc'.split()
            vec=[d(r=r,key=k)[m].mean() for k in keys]
            print(r,name,summary(vec+[(v('U',r,k)[m]!=v('N',r,k)[m]).mean() for k in ('src','role')]))
    for name,region in [('all',slice(None)),('a',slice(16)),('R',slice(16,272)),('O',slice(272,None))]:
        t(f'{c.age} log RMS g U/N {name}',c.release_log_ratio(region))


def profiles(c,b):
    print('Descriptive clock comparison at r2048, linear interpolation of N from r1024 to r4096.')
    print('Mixture weight f matches pooled hit rate. Values outside [0,1] extrapolate. Not a training intervention.')
    v=c.v
    for arm in ('U','H','P'):
        f=b.mean(v(arm,2048)-v('N',1024))/b.mean(v('N',4096)-v('N',1024))
        b.emit(f'{c.age} {arm} f',f,estimate=True)
        for key in ('H','C','L','ce','pickMax','pickThird','confidence','Q'):
            x=b.mean(v(arm,2048,key)-v('N',1024,key))
            y=b.mean(v('N',4096,key)-v('N',1024,key))
            b.emit(f'{c.age} {arm} minus mixture {key}',x-f*y,estimate=True)
    print('Raw mean row movement, then threshold and pulse source measures relative to N.')
    for r in (-960,0,2048,8192):
        u,n=[c.data['w'][:,c.idx[f'{arm}:{r}']-1].astype(float) for arm in 'UN']
        change=(u-n)[:,16:272].reshape(-1,16,16)
        avg=change[np.arange(len(u)),c.j].mean(1)
        for label,m in [('pos',~c.neg),('neg',c.neg)]:
            b.emit(f'{c.age} r{r} mean Rj U−N {label}',avg,mask=m)
            if r in (0,2048):
                for k in ('Q','absQ','missed','false','pulseRMS','fromSrc'):
                    b.emit(f'{c.age} r{r} U−N {k} {label}',c.diff('U',r,k),mask=m)


def mechanisms(c,b):
    v,d,t=c.v,c.diff,b.emit
    print('\n8192 mechanism contrasts. U arm name prefix gets N values. N prefix receives U values.')
    print('Exposure controls, all as differences from N, pooled and separately by initial sign.')
    for a in MAIN[1:]:
        for r in (0,2048):
            for label,m in [('all',None),('neg',c.neg),('pos',~c.neg)]:
                t(f'r{r} {a}−N {label}',d(a,r),mask=m)
    for a in 'HP':
        for r in TAPS:
            t(f'{a}−N r{r}',d(a,r))
    print('Weight and optimizer transfers: recipient minus N, then U minus recipient when relevant')
    for a in SWAPS:
        for r in (0,256,1024,2048):
            t(f'r{r} {a}−N',d(a,r))
        if a[0]=='U':
            t(f'r2048 U−{a}',d(ref=a))
        for label,m in [('neg',c.neg),('pos',~c.neg)]:
            t(f'r2048 {a}−N {label}',d(a),mask=m)
    print('Moments only. U minus reset variant, by orientation.')
    for a in ['Um','Umom','Uv','UvR','UvRow','UvO','UvGlobal']:
        for r in (256,1024,2048):
            for label,m in [('neg',c.neg),('pos',~c.neg)]:
                t(f'r{r} U−{a} {label}',d(r=r,ref=a),mask=m)
    print('r2048 contrasts by outcome. Name then H C L CE pickMax pickThird Q absQ role mismatch vs N')
    for a in [*MAIN[1:],*SWAPS]:
        print(f'{a:10s}',summary([d(a,key=k).mean() for k in 'H C L ce pickMax pickThird Q absQ'.split()]+[
            (v(a,2048,'role')!=v('N',2048,'role')).mean()]))
    print('Variability and timing, descriptive (conditioning on release damage is post-treatment)')
    lost=d(r=0)<0
    print('loss at release',lost.sum(),'later improved',sum(lost&(d()>0)))
    for r in (64,256,512,768,1024,1536,2048,4096,8192,16384):
        print(f'r{r} regained among initial losses',sum(lost&(d(r=r)>0)))
    for m,name in [(np.ones_like(c.neg),'all'),(c.neg,'neg'),(~c.neg,'pos')]:
        t(f'U r2048 minus N r4096 {name}',v('U',2048)-v('N',4096),mask=m)
        t(f'U r16384 minus N r16384 {name}',d(r=16384),mask=m)
        t(f'reset minus halfway Uv {name}',d('Uv')-.5*d(),mask=m)
        t(f'R context transfer vs all R {name}',d('Ncontext',ref='NR'),mask=m)
        t(f'reciprocal R vs O {name}',d('NR',ref='Nout'),mask=m)
    for k in range(1,11):
        t(f'r2048 U−N true slot {k}',d(key='hit'+str(k)))
    first=np.mean([d(key='hit'+str(k)) for k in (1,2,3)],axis=0)
    last=np.mean([d(key='hit'+str(k)) for k in (8,9,10)],axis=0)
    t('r2048 U−N first three minus last three',first-last)
    print('Pooled controls under matching, U,H,A,I,L,R,G,P,K are distinct.')
    for a,q in [('U','G'),('U','A'),('U','I'),('U','P'),('U','K'),('H','A'),('H','I'),
                ('H','P'),('H','R'),('P','K'),('P','L'),('A','P')]:
        t(f'r2048 {a}−{q}',d(a,ref=q))


def report(cases):
    b=Resample(len(cases[AGE].j))
    registered(cases,b)
    print('\nDIAGNOSTICS. Intervals below descriptive. No endpoint selection or seed exclusion.')
    for c in cases.values():
        quality(c)
        course(c,b)
        profiles(c,b)
    mechanisms(cases[AGE],b)


if __name__=='__main__':
    if 'pilot' in sys.argv:
        from panel import assess
        cases={}
        for age in AGES:
            d=full(f'.cache/{age}_22_24')
            z=assess(d,age,22,root=2440600)
            d={k:(v if k=='names' else np.repeat(v,16,axis=0)) for k,v in d.items()}
            d['before'][::2,0,0,:16]=abs(d['before'][::2,0,0,:16])
            d['before'][1::2,0,0,:16]=-abs(d['before'][1::2,0,0,:16])
            cases[age]=Cohort(age,d,np.repeat(z,16,axis=0))
    else:
        z=full('panels')
        print('Panel digest',digest(z))
        cases={age:Cohort(age,full('raw'+str(age)),z[str(age)]) for age in AGES}
    report(cases)
    if 'pilot' not in sys.argv:
        memory.report(Resample(len(cases[AGE].j)),cases[AGE])
        memory.sensitivity(cases[AGE])
