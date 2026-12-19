"""Registered tests use paired start means. Forecast and evaluation designs stay fixed."""
import sys
import numpy as np
from archive import load
from spec import A, BOOT, CACHE, FORECAST, GRID, HERE, STOP, TIMES


class Pairs:
    def __init__(self,n):
        self.n = n
        ids = np.random.default_rng(BOOT).integers(n,size=(20000,n))
        counts = np.bincount((n*np.arange(len(ids))[:,None]+ids).ravel(),minlength=n*len(ids))
        self.draw = counts.reshape(len(ids),n)/n

    def show(self, name, row, op='', target=0):
        x = np.asarray(row,dtype=float)
        assert x.shape==(self.n,) and np.isfinite(x).all(),name
        m = x.mean()
        lo,hi = np.quantile(self.draw@x,[.025,.975])
        line = f'{name:37} {m:+.6f} [{lo:+.6f}, {hi:+.6f}] >0 {sum(x>0):2d}/{len(x)}'
        if op:
            good = {'lo>':lo>target, '>':m>target,'<':m<target,'abs<':abs(m)<target}[op]
            line += f' {"PASS" if good else "MISS"} {op}{target:g}'
        print(line)


class Panel:
    def __init__(self,meta,draw):
        self.arms = list(meta['arms'])
        self.fields = list(meta['fields'])
        self.x = draw

    def __call__(self,arm,time,field):
        return self.x[:, self.arms.index(arm),TIMES.searchsorted(time),self.fields.index(field)]

    def diff(self,arms,t,field):
        a,b = arms.split('-')
        return self(a,t,field)-self(b,t,field)

    def onset(self,arm,field,value,sustain=False):
        hit = self(arm,GRID,field)
        hit = hit<=value if field=='flip' else hit>=value
        if sustain:
            hit = np.logical_and.accumulate(hit[:,::-1],axis=1)[:,::-1]
        else:
            hit[:,0:-1] = hit[:,:-1]&hit[:,1:]
            hit[:,-1] = False
        return np.where(hit.any(1),GRID[hit.argmax(1)],np.inf)


def primary(panel,report,repeat):
    print('Independent repeat of primary scores' if repeat else 'Registered primary joint lower limits at t4096')
    for field,limit in [('acc',.03),('order',.03),('R7',.01)]:
        report(f'K-N {field}',panel.diff('K-N',4096,field),'lo>',limit)


def secondary(p,show):
    print('Secondary thresholds on paired means')
    for pair,field,op,v in [('K-N','ce','>',.25),('K-N','tuned','<',0),('K-N','flip','<',-.02),
                            ('K-M','acc','>',.03),('L-N','acc','abs<',.02),('F-K','acc','>',.02),
                            ('K-T','acc','>',.01),('W-F','acc','>',0),('C-D','acc','>',.03),
                            ('B-A','acc','>',.02)]:
        show(f'{pair} {field} 4096',p.diff(pair,4096,field),op,v)
    for pair,cutoff in [('NK-NL',.015),('NB-NA',0)]:
        show(pair+' acc 6144',p.diff(pair,6144,'acc'),'>',cutoff)
    show('K-N R9 8192',p.diff('K-N',8192,'R9'),'>',.02)
    show('K-N share9 8192',p.diff('K-N',8192,'share9'),'>',.04)
    show('K gate sham-cut 8192',p('K',8192,'extra'),'>',.01)
    for field,threshold,q in [('R7',.05,.60),('R9',.10,.50)]:
        show(f'K earlier than N {field}',p.onset('K',field,threshold)<p.onset('N',field,threshold),'>',q)
    show('P-N acc 8192',p.diff('P-N',8192,'acc'),'>',.01)
    show('P-N CE minus half K-N CE 8192',p.diff('P-N',8192,'ce')-.5*p.diff('K-N',8192,'ce'),'<',0)
    for pair,cutoff in [('P-N',.02),('U-N',.03)]:
        show(pair+' acc 65536',p.diff(pair,65536,'acc'),'abs<',cutoff)
    show('K-N CE 65536',p.diff('K-N',65536,'ce'),'>',.5)


def agreement(a,b):
    return (.5+.5*np.sign(a)*np.sign(b)).mean(-1)


def field(w,forecast,show):
    ix = TIMES.searchsorted(FORECAST)
    n,k,t = [w[a][:,ix].astype(float) for a in 'NKT']
    seed = w['N'][:,:1].astype(float)
    fn,fk,ft = forecast[:len(k)].transpose(1,0,2,3)
    actual = k-n
    prior = (fk-fn)[:,1:]
    initial = fk[:,0:1]/A-fn[:,0:1]
    others = (actual.sum(0)-actual)/(len(k)-1)
    hit = agreement(actual,prior)
    early = agreement(actual,initial)
    mean = agreement(actual,others)
    kt = agreement(k-seed,t-seed)
    kn = agreement(k-seed,n-seed)
    print('Field predictions, 432 signs per start, half for zeros')
    show('K-N sign 512',hit[:,2],'>',.75)
    show('K-N sign 4096',hit[:,-1],'>',.56)
    show('sign minus initialization 4096',(hit-early)[:,-1],'>',.03)
    show('sign minus LOO 4096',(hit-mean)[:,-1],'>',.03)
    show('K,T minus K,N movement 512',(kt-kn)[:,2],'>',.05)
    print('t  signK-N initial LOO KTmove KNmove NTmove relativeL2 signK-T signK-N(recur) cosK-N')
    l2 = lambda a: np.linalg.norm(a,axis=-1)
    rows = [hit,early,mean,kt,kn,agreement(n-seed,t-seed),l2(prior-actual)/l2(actual),
            agreement(k-t,(fk-ft)[:,1:]),agreement(actual[:,:,16:272],prior[:,:,16:272]),
            (actual*prior).sum(2)/(l2(prior)*l2(actual))]
    for i,step in enumerate(FORECAST):
        print(step, *(f'{r[:,i].mean():.6f}' for r in rows))
    print('Actual displacement sign vs population field and norm by arm, t=4096')
    for name,v,f in zip('NKT',(n,k,t),(fn,fk,ft)):
        show(name+' sign',agreement(v-seed,f[:,1:]-seed)[:,-1])
        show(name+' norm',l2(v-seed)[:,-1])

    print('Exploratory speed rivals. Negative directions give one minus sign agreement.')
    print('N movement and most recent increment from N forecast. Actual contrasts use extra matched training.')
    move = fn[:,1:]-seed
    velocity = np.diff(np.concatenate([seed,fn[:,1:]],axis=1),axis=1)
    other = {'forecast N move':move,'forecast N increment':velocity,'forecast T-N':(ft-fn)[:,1:],
             'actual T-N':t-n,'actual F-N':w['F'][:,ix]-n,'actual L-N':w['L'][:,ix]-n}
    direction = n-seed
    unit = direction/l2(direction)[...,None]
    parallel = lambda v: (unit*v).sum(2,keepdims=True)*unit
    residual = actual-parallel(actual)
    estimate = prior-parallel(prior)
    orthogonal = (estimate*residual).sum(2)/(l2(estimate)*l2(residual))
    for j in [2,5]:
        t0 = FORECAST[j]
        for label,v in other.items():
            agree = agreement(actual[:,j],v[:,j])
            show(f'{t0} {label} sign',agree)
            show(f'{t0} main minus {label}',hit[:,j]-agree)
        show(f'{t0} orthogonal power fraction',(l2(residual[:,j])/l2(actual[:,j]))**2)
        show(f'{t0} orthogonal cosine',orthogonal[:,j])


def timing(p,show):
    print('Timing through 32768. R7/R9 and descriptive acc first of two, order and flip sustained. Median among uncensored.')
    for metric,val in [('R7',.05),('R9',.10),('order',.55),('flip',.20),('acc',.5),('acc',.6),('acc',.7)]:
        obs = {arm:p.onset(arm,metric,val,metric in ['order','flip']) for arm in 'NKTFPU'}
        for name,u in obs.items():
            ok = np.isfinite(u)
            med = np.median(u[ok]) if ok.any() else 'NA'
            print(metric, val, name, 'n',ok.sum(),'median',med)
        for name in 'NTF':
            k,v = obs['K'],obs[name]
            show(f'{metric} {val} K earlier than '+name,k<v)
            print('K later',(k>v).sum(),'ties',(k==v).sum(),'both censored',(np.isinf(k)&np.isinf(v)).sum())


def contrasts(p,rep,show):
    print('Panel repeat and exploratory paired contrasts, pointwise')
    for t in [4096,8192,16384,65536]:
        for f in ['acc','order','flip','ce','tuned','R7','R9','share9','extra']:
            show(f'repeat K-N {t} {f}',rep.diff('K-N',t,f))
    for t, comparisons in [(4096,['K-N','K-T','T-N','F-N','W-F','K-Q','K-s','K-b','K-M','K-L',
                                  'K-C','C-L','D-L','C-D','A-L','B-L','K-A','K-B','B-A']),
                           (6144,['NK-NL','NB-NA','NK-NT','NA-NL','NB-NL','NL-N','NB-N','NK-N']),
                           (8192,['K-N','P-N','K-T','K-M','B-A','C-D','P-K','W-F']),
                           (16384,['K-N','P-N','K-T','K-F','W-F']),
                           (32768,['K-N','P-N','U-N','K-F']),
                           (65536,['K-N','P-N','U-N','U-K','P-K'])]:
        for pair in comparisons:
            for f in ['acc','order','flip','ce','tuned','R7','R9','H9','L9','share9','extra']:
                show(f'{pair} {t} {f}',p.diff(pair,t,f))
    print('Half as many updates and comparisons at equal updates')
    for t in (4096,8192):
        for f in ['acc','order','R7','R9','tuned']:
            show(f'K {t}-N {2*t} {f}',p('K',t,f)-p('N',2*t,f))
            show(f'T {t}-N {2*t} {f}',p('T',t,f)-p('N',2*t,f))
            if t==8192:
                for other in 'TF':
                    show(f'P-{other} {t} {f}',p.diff('P-'+other,t,f))
    print('N and K and returns by complete time course, then all controls')
    print('arm step',*p.fields)
    for i,arm in enumerate(p.arms):
        for j,t in enumerate(TIMES):
            if 1024<=t<=STOP[arm]:
                print(arm,t,*(f'{v:.7f}' for v in p.x[:,i,j].mean(0)))


def extremes(raw,p,seeds):
    print('Peak absolute logit on last pre-update batch at saved steps only. Count starts exceeding threshold.')
    print('arm median p95 max seed update >100 >1000 max_test_tie_frequency')
    offset = 0
    peak = raw['peak']
    for arm,stop in STOP.items():
        length = TIMES.searchsorted(stop)
        block = peak[:,offset:offset+length]
        offset += length
        high = block.max(1)
        i,j = np.unravel_index(block.argmax(),block.shape)
        tie = p(arm,TIMES[(TIMES>=1024)&(TIMES<=stop)],'tie')
        print(arm,*np.quantile(high,[.50,.95,1]),seeds[i],TIMES[j+1],
              (high>100).sum(),(high>1000).sum(),tie.max())
    assert offset==peak.shape[1]


def report(path=HERE):
    w,raw,s = load(path)
    n = len(s['seeds'])
    p,rep = [Panel(s,x) for x in s['scores']]
    show = Pairs(n).show
    print('Fresh starts',n,s['seeds'][[0,-1]], 'a',A,'truth mass',A+.1*(1-A))
    print('Paired 20000 bootstrap resamples PCG64',BOOT,'pointwise 95% conditional on panels')
    primary(p,show,False)
    primary(rep,show,True)
    secondary(p,show)
    field(w,raw['field'],show)
    timing(p,show)
    extremes(raw,p,s["seeds"])
    contrasts(p,rep,show)
    print('Per-seed primary and gate means (N,K,N,K...)')
    print('seed acc(N,K) order(N,K) R7(N,K) at 4096 R9(N,K) at 8192')
    for i,seed in enumerate(s['seeds']):
        print(seed, *(f'{p(a,8192 if f=="R9" else 4096,f)[i]:.7f}' for f in ('acc','order','R7','R9') for a in 'NK'))


if __name__=='__main__':
    report(CACHE if 'cache' in sys.argv else HERE)
