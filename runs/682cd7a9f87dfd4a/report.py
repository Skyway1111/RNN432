"""Report all registered inequalities, including failed bounds and weaker controls."""
import sys

import numpy as np
from scipy.stats import rankdata

from analytic import FIELDS
from resample import Draws
from score import FID, PAIR, SHIFTS
from spec import *


def show(vals):
    return ' '.join(f'{a:.6f}' for a in vals)


def line(label,x,samples,threshold=None,point=False,detail=''):
    lo,hi = np.quantile(samples,[.025,.975])
    status = ''
    if threshold is not None:
        part = 'point' if point else 'lo'
        passed = (x if point else lo)>threshold
        status = ('PASS' if passed else 'MISS')+f' {part}>{threshold:g}'
    print(f'{label:46} {x: .7f} [{lo: .7f},{hi: .7f}] {detail} {status}'.rstrip())


class Table:
    def __init__(self,data,arms,boot):
        self.data,self.arms,self.boot = data,arms,boot
        self.y = self.field('b')
        self.h = self.field('accH')
        self.s = self.field('accS')
        self.o = self.field('openH')
        self.e = self.field('e')
        self.i = self.field('acc')
        self.both = self.field('joint')

    def field(self,name):
        return dict(zip(self.arms,self.data['scores'][:,:,FID.index(name)].T))

    def trial(self,label,d,t=None,point=False):
        n = len(d)
        detail = f'+{np.sum(d>0)}/{n},0={np.sum(d==0)}'
        if n%32==0:
            b = d.reshape(-1,32).mean(1)
            detail+=f' block min,max {b.min():.5f} {b.max():.5f}'
        line(label,d.mean(),self.boot.means(d),t,point,detail)

    def effects(self):
        b,o,e,h = self.y,self.o,self.e,self.h
        trial = self.trial
        print('\nP2 rank and position')
        for left,right,threshold,point in [('B','A',.15,False),('N','A',.15,False),('D','C',.1,False),
                                          ('T','C',.1,False),('P8','C',.1,False),('B','N',0.,True)]:
            trial(f'b {left}-{right}',b[left]-b[right],threshold,point)
        trial('false opening A-B',o['A']-o['B'],.1)
        trial('H accuracy B-A',h['B']-h['A'],.15)
        print('\nP3 direct path and complement')
        trial('b N-U',b['N']-b['U'],.12)
        trial('b V-A',b['V']-b['A'],.10)
        for ctrl in ('sign','other'):
            trial('b '+ctrl+'-U',b[ctrl]-b['U'],.10)
        trial('e U-N',e['U']-e['N'],.004)
        trial('false opening U-N',o['U']-o['N'],.08)
        trial('false opening A-V',o['A']-o['V'],.08)
        trial('H accuracy N-U',h['N']-h['U'],.05)
        trial('H accuracy V-A',h['V']-h['A'],.03)
        trial('b direct main effect minus half total',.5*(b['V']-b['U']),0.,True)
        for name,metric in [('b',b),('openH',o),('H',h),('S',self.s),('both',self.both),('iid',self.i)]:
            trial(name+' direct avg',.5*(metric['N']-metric['U']+metric['V']-metric['A']))
            trial(name+' complement avg',.5*(metric['N']-metric['V']+metric['U']-metric['A']))
            trial(name+' direct x complement',metric['N']-metric['U']-metric['V']+metric['A'])
        rg = o['A']-o['V'],o['A']-o['N']
        rh = h['V']-h['A'],h['N']-h['A']
        def ratio(v):
            return v[0].mean()/v[1].mean(),self.boot.means(v[0])/self.boot.means(v[1])
        for name,v in [('gate',rg),('accuracy',rh)]:
            line(name+' restoration V from A vs N',*ratio(v))
        l,r = ratio(rg),ratio(rh)
        line('restoration fraction gate-accuracy',l[0]-r[0],l[1]-r[1],0.,True)
        print('\nP4 true CE')
        trial('b CEs-CEh',b['CEs']-b['CEh'],.05)
        trial('H accuracy CEs-CEh',h['CEs']-h['CEh'],.02)
        trial('b CEh-U',b['CEh']-b['U'],0.,True)
        for control in ['N','CE9','CEr','CEsign','CEother']:
            trial('b '+control+'-CEh',b[control]-b['CEh'])
            trial('H '+control+'-CEh',h[control]-h['CEh'])
        print('\nSecondary and diagnostic contrasts')
        for l,r in [('Pair8','AB'),('A8','A'),('B8','B'),('AL','AH'),('AH','A'),
                    ('C+A','C'),('C+H','C'),('C+dA','C'),('C+dC','C'),('C+dH','C'),
                    ('AB+dA','AB'),('C+B','C'),('A+self','V'),('A+read','A'),
                    ('A+row','A'),('A+col','A'),('A+early','A'),('A','U'),('N','V'),
                    ('N','sign'),('N','other'),('dL','dH'),('U','dH'),('N','veto'),
                    ('early','U'),('row','U'),('read','U'),('col','U'),('self','U'),('dB','U'),
                    ('dB','N'),('N','dH'),('N','dL'),('N','dC'),('N','dD'),('N','dAB'),
                    ('N','read'),('N','early'),('N','t9'),('N','self'),('N','row'),('N','col'),('A+early','V')]:
            for name,m in [('b',b),('H',h),('openH',o)]:
                trial(f'{name} {l}-{r}',m[l]-m[r])
        for l,r in [('N','U'),('V','A'),('N','A'),('B','A'),('N','C'),('N','T'),
                    ('C+dA','C'),('N','CEh'),('CEs','CEh'),('N','other'),('N','sign'),
                    ('A+read','A'),('N','read'),('A+early','V'),('N','dH'),('dB','N')]:
            for name in ['accS','joint','acc','CE','beta','b_adapt','strong','clean','selected','e_adapt','slopeSelf','slopeOther','slope']:
                y = self.field(name)
                trial(f'{name} {l}-{r}',y[l]-y[r])

    def means(self,label):
        scores = self.data['scores']
        print('\n'+label,'means, n=',len(scores))
        print('arm',' '.join(FID))
        for k,arm in enumerate(self.arms):
            print(arm,show(scores[:,k].mean(0)))
        print('arm beta min,median,max, n clipped below, above, n nonpositive input, n different assignment')
        for name in self.arms:
            v = self.field('beta')[name]
            print(name,show(np.quantile(v,[0,.5,1])),(v<-.5).sum(),(v>1.5).sum(),
                  (self.field('positive')[name]==0).sum(),(self.field('selected')[name]==0).sum())
        if 'log' in self.data:
            print('means per step. dA dAH CEH CES refer to projected position of that arm & its base loss. '
                  'Scalar delta fields for single-coordinate interventions only.')
            print('arm dA dAH CEH CES delta absdelta deltaSq G Gsq GnewSq step absStepSite grad absvNormalized signFlip')
            for k,arm in enumerate(self.arms):
                print(arm,show(self.data['log'][:,k].mean(0)/(STOP-CUT)))

    def trajectory(self,grid):
        history = self.data['history']
        print('mean clipped b at',' '.join(map(str,grid)))
        for k,arm in enumerate(self.arms):
            print(arm,show(history[:,k].clip(-.5,1.5).mean(0)))
        print('fractions beta>.75 at',' '.join(map(str,grid)))
        for k,arm in enumerate(self.arms):
            print(arm,show((history[:,k]>.75).mean(0)))


def forecasts(cut,table):
    boot = table.boot
    x = dict(zip(FIELDS,cut['forecast'].T))
    raw = table.data['history'].clip(-.5,1.5)
    target = raw[:,ARMS.index('N'),1]-raw[:,ARMS.index('U'),1]
    print('\nP1 N 8192. Six groups, exact conditional adjoints, ordered t=2..10. Final sum is over time.')
    terms = cut['terms']
    for name,row in zip(['AH','AL','BH','BL','DH','DL'],terms.mean(0)):
        print(name,show(row),row.sum())
    print('means per 16 sender/receiver indices in original physical order, final use A, not selected coordinates')
    print('row',show(cut['row'].mean(0)))
    print('col',show(cut['col'].mean(0)))
    for key in ['row','col']:
        others = cut[key].copy()
        others[np.arange(len(others)),cut['sites'][:,0]] = 0
        table.trial(key+' norm other sites',np.linalg.norm(others,axis=1))
    table.trial('d_A',x['dA'],0.)
    table.trial('AH direct minus d_A',terms[:,0,-1]-x['dA'],0.,True)
    table.trial('negative of B direct',-x['dB'],0.,True)
    table.trial('full C direct',x['dC'])
    table.trial('earlier A direct',x['dA_earlier'])
    table.trial('veto part A direct',x['dA_veto64']/x['gain'])
    table.trial('H CE direct',x['ce64']/x['gain'])
    print('response horizon 64; observed mean, median, positive, zero',target.mean(),np.median(target),
          (target>0).sum(),(target==0).sum())
    pred,rep = boot.rank(x['dA64'],target)
    line('Spearman predicted vs N-U b at +64',pred,rep,.20)
    print('Spearman alternatives. Orientation not selected from outcomes.')
    for key in ['dA','dA64_curve','veto','beta','dAall64','other64','dA_veto64','ce64','m','gain',
                'accuracy','j_gate','dB','dC','hess']:
        p,rr = boot.rank(x[key],target)
        line(key,p,rr)
        line('direct forecast minus '+key,pred-p,rep-rr)
    print('Predictions mean median RMSE correct_nonzero sign; target beta clipped, forecast not clipped')
    for name in ('dA64','dA64_curve','dAall64','other64','dA_veto64','ce64'):
        p = x[name]
        print(name,p.mean(),np.median(p),np.mean((p-target)**2)**.5,(p*target>0).sum())
    print('always-positive on nonzero',int((target>0).sum()),'zero forecast RMSE',np.sqrt((target**2).mean()))
    print('time, bN-U, rho with direct prediction, bN>U, bN=U')
    for i,t in enumerate(ACTIVE):
        v = raw[:,ARMS.index('N'),i]-raw[:,ARMS.index('U'),i]
        print(t,v.mean(),np.corrcoef(rankdata(v),rankdata(x['dA64']))[0,1],(v>0).sum(),(v==0).sum())
    print('cumulative N observed averages of dA,HdA,Hce,Sce and total gradient (all tied times) through t')
    for i,t in enumerate(ACTIVE):
        print(t,show(table.data['Nlog'][:,i].mean(0)[[0,1,2,3,7]]/(t-CUT)))


def release(a,r):
    print('\nP4 after release')
    for name,sign,key in [('H false open',-1,'o'),('H accuracy',1,'h')]:
        def diff(q):
            out = getattr(q,key)
            return sign*(out['N']-out['U'])
        a.trial('half initial minus late '+name,.5*diff(a)-diff(r),0.,True)
        print('initial and late',name,diff(a).mean(),diff(r).mean())
    for key in ['b','strong','clean','selected','accH','accS','joint','openH','e','acc']:
        u,v = a.field(key),r.field(key)
        for name in ('U','V','A','B','C','T','CEh','CEs','C+A','C+dA'):
            old,now = u['N']-u[name],v['N']-v[name]
            a.trial(f'release {key} N-{name}',now)
            a.trial(f'release shrink {key} N-{name}',old-now)


def patches(t):
    print('\nP5 direct deployment (target <- donor), changes vs unedited recipient')
    for ix,route in enumerate(['U<-N','N<-U','A<-V','V<-A']):
        z = t.data['graft'][:,ix]
        print(route,' '.join(PAIR))
        for name,row in zip(SHIFTS,z.mean(0)):
            print(name,show(row))
        x = dict(zip(SHIFTS,z.transpose(1,0,2)))
        for f in ('accH','accS','both','openH','closedS','acc'):
            delta = (x['transfer']-x['base'])[:,PAIR.index(f)]
            c = .04 if ix==0 and f=='accH' else None
            t.trial(route+' transfer '+f,delta,c)
            if ix==0 and f=='accS':
                t.trial('U<-N swap cost',-delta,0.,True)
            for name in ('opposite','shuffle','global','unit'):
                c = .02 if ix==0 and name=='opposite' and f=='accH' else None
                t.trial(route+' gain over '+name+' '+f,(x['transfer']-x[name])[:,PAIR.index(f)],c)


def repeat(main,r):
    print('\nIndependent stream through 32768. Same initialization and pre-intervention state.')
    for left,right in [('N','U'),('V','A'),('B','A'),('sign','U'),('other','U'),('CEs','CEh'),('C+dA','C'),('T','C')]:
        for metric in ('b','openH','accH','accS','acc','e'):
            other = r.field(metric)
            first = main.field(metric)
            effect = other[left]-other[right]
            old = (first[left]-first[right])[:len(effect)]
            r.trial(f'independent {metric} {left}-{right}',effect)
            r.trial(f'independent minus primary {metric} {left}-{right}',effect-old)
            print('sign repeat fraction',np.mean((effect*old)>0),'individual effect corr',np.corrcoef(effect,old)[0,1])


def moments(rep,data):
    from blocks import SUPPLEMENT
    Table(data,SUPPLEMENT,rep.boot).means('Independent moment and peer supplementary arms')
    print('signed contrasts below use N−U, V−A, N−CEh orientation even when comparing inputs m−v')
    print('\nSupplement. Moment-only interventions')
    for pos,(arm,base,sign,threshold) in enumerate([('U','N',-1,.08),('V','A',1,.06),('CEh','N',-1,.03)]):
        for key in ('b','accH','openH','e','acc','accS'):
            y = rep.field(key)
            lm,lv = data['scores'][:,2*pos:2*pos+2,FID.index(key)].T
            p = .0 if key=='accH' else threshold if key=='b' else None
            rep.trial(arm+' first minus second '+key,sign*(lm-lv),p,key=='accH')
            rep.trial(arm+' first vs base '+key,sign*(lm-y[base]))
            rep.trial(arm+' second vs base '+key,sign*(lv-y[base]))
            rep.trial(arm+' first vs both '+key,sign*(lm-y[arm]))
    print('Realized signed Adam decomposition, inherited m, raw, edited, dA, dH, Hce, Sce, decay.')
    print('Hce Sce use the base teacher here. other tracks runner-up, Hce and label terms omitted for it.')
    for a,row in zip(REPEAT+SUPPLEMENT,data['credit'].mean(0),strict=True):
        if a=='other':
            row[3:7] = np.nan
        print(a,show(row))
    c = data['credit'][:,0]
    actual = c[:,0]+c[:,2]+c[:,7]
    rep.trial('Hce−2x realized N beta gain',c[:,5]-2*actual,.0,True)
    rep.trial('negative of other N CE',c[:,5]-c[:,2],.0,True)
    rep.trial('net N beta gain',actual)
    rep.trial('N signed Hce',c[:,5])
    rep.trial('N signed Sce',c[:,6])
    print('max signed-sum error',data['err'].max())
    print('per arm maximum absolute residual',show(data['err'].max(0)))
    for i,k in zip(*np.where(data['err']>=.002)):
        print('absolute accumulation tolerance miss',FIRST+i,(REPEAT+SUPPLEMENT)[k],data['err'][i,k])
    print('Supplement. Yoked donor vs own signed signal, bootstrap by groups of eight.')
    blocks = Draws(len(data['scores'])//8)
    for i,arm in enumerate(('U','V')):
        np.testing.assert_array_equal(data['log'][:,6+i,4:7].reshape(-1,8,3),
                        np.roll(rep.data['log'][:,REPEAT.index(arm),4:7].reshape(-1,8,3),-1,1))
        for key in ('b','beta','absBeta','e','openH','accH','accS','joint','acc','clean','selected'):
            selected = key if key!='absBeta' else 'beta'
            own = rep.field(selected)[arm]
            other = data['scores'][:,6+i,FID.index(selected)]
            if key=='absBeta':
                own,other = abs(1.-own),abs(1.-other)
            delta = (other-own).reshape(-1,8).mean(1)
            line(arm+' peer−own '+key,delta.mean(),blocks.means(delta),
                 detail=f'own {own.mean():.5f}, peer {other.mean():.5f}')


def integrated(tab,measure):
    from intervals import METRICS,ROUTES
    print('\nIndependent PCG64 2015030 n=1024 prefixes conditional H or S. x10 integrated exactly.')
    print('recipient donor stratum',' '.join(METRICS))
    for k,(recipient,donor) in enumerate(ROUTES):
        for s,name in enumerate(('H','S')):
            z = measure[:,k,s]
            print(recipient,donor,name,show(z.mean(0)))
            tab.trial(f'exact {name} {recipient}<-{donor}',z[:,1]-z[:,0])
            if k==0 and s==0:
                tab.trial('transfer gain, positive to closed',z[:,4])
                tab.trial('transfer gain, positive to positive',z[:,5])
                tab.trial('transfer H errors with j off at 9',z[:,10])
    print('All donor and recipient states paired at the same physical site.')


def load(name):
    with np.load(HERE/f'{name}.npz') as f:
        return {k:f[k] for k in f.files if k not in ('w','x','probes')}


def individual(cut,active,late):
    print('\nEvery start, no exclusions. seed j k, forecast dA64, actual ∆b64, b(N,T,C,A,B,U,V,CEh,CEs), '
          'H accuracy(same), openH(N,U,A,V), e(N,U,A,V), release b(N,U), release accH(N,U)')
    affected = ('N','T','C','A','B','U','V','CEh','CEs')
    b = active.data['history'][:,:,1].clip(-.5,1.5)
    for i,(j,k) in enumerate(cut['sites']):
        row = [cut['forecast'][i,FIELDS.index('dA64')],b[i,0]-b[i,ARMS.index('U')]]
        row.extend(a[name][i] for a in (active.y,active.h) for name in affected)
        row.extend(a[name][i] for a in (active.o,active.e) for name in ('N','U','A','V'))
        row.extend(a[name][i] for a in (late.y,late.h) for name in ('N','U'))
        print(FIRST+i,j,k,show(row))


def main(stage):
    cut,active = load('cut'),load('active')
    b = Draws(len(active['scores']))
    a = Table(active,ARMS,b)
    forecasts(cut,a)
    a.effects()
    patches(a)
    if stage=='primary':
        return
    late = Table(load('late'),LATE,b)
    release(a,late)
    other = load('repeat')
    r = Table(other,REPEAT,Draws(len(other['scores'])))
    repeat(a,r)
    moments(r,load('moments'))
    integrated(a,np.load(HERE/'intervals.npy'))
    for table,name,grid in [(a,'Intervention',ACTIVE),(late,'Release',RETURN),(r,'Independent',ACTIVE)]:
        table.means(name)
        table.trajectory(grid)
    individual(cut,a,late)


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'all')
