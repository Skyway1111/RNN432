"""Paired pointwise inference. Ratios pool before division."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import time

import numpy as np
from metrics import PRIMARY, METHODS, PASSAGE, ACTIVE, metrics
from pulse import AGES,ROOT,CACHE,B

BOOT = 20000
SEED = 1906900


@lru_cache(maxsize=3)
def weights(n):
    idx = np.random.default_rng(SEED).integers(n,size=(BOOT,n))
    return np.vstack([np.ones(n),[np.bincount(j,minlength=n) for j in idx]])/n


def fmt(a):
    if not np.isfinite(a).all():
        return f'{a[0]:.6g} [undefined]'
    lo,hi = np.quantile(a[1:],[.025,.975])
    return f'{a[0]:.6g} [{lo:.6g},{hi:.6g}]'


class Study:
    def __init__(self,rows):
        self.d = {k:np.array([r[k] for r in rows],dtype=float) for k in rows[0]}
        self.w = weights(len(rows))
        self.status = Counter()
        self.counts = {}

    def avg(self,x):
        if isinstance(x,str):
            if x not in self.counts:
                self.counts[x] = self.w@self.d[x]
            return self.counts[x]
        return self.w@np.asarray(x,dtype=float)

    def ab(self,key):
        return self.avg(abs(self.d[key]))

    def total(self,names,tail):
        return self.avg(sum(self.d[key+tail] for key in names))

    def line(self,key,value,goal=None):
        suffix = ''
        if goal is not None:
            lo,hi = np.quantile(value[1:],[.025,.975])
            low,high = goal
            valid = np.isfinite(value).all()
            status = 'PASS' if valid and low<lo and hi<high else 'MISS' if valid else 'UNDEFINED'
            suffix = f' goal ({low},{high}) {status}'
            self.status[status] += 1
        print(key,fmt(value)+suffix)

    def corr(self,x,y):
        av = self.avg
        cov = av(x*y)-av(x)*av(y)
        return cov/np.sqrt((av(x*x)-av(x)**2)*(av(y*y)-av(y)**2))

    def compare(self,key,y,p):
        av = self.avg
        rmse = np.sqrt(av((p-y)**2))
        mae = av(abs(p-y))
        print(key,'y',fmt(av(y)),'pred',fmt(av(p)),'MAE',fmt(mae),'RMSE',fmt(rmse),
              'corr',fmt(self.corr(y,p)),'sign',fmt(av(.5+.5*np.sign(y)*np.sign(p))))

    def f1(self,arm,forecast):
        return 2*self.avg(arm+'.'+forecast+'.hit')/(self.avg(arm+'.chg')+self.avg(arm+'.'+forecast+'.ask'))


def gt(x):
    return x,np.inf


def lt(x):
    return -np.inf,x


def registered(s,age):
    a,d,ab,line,t = s.avg,s.d,s.ab,s.line,s.total
    print('REGISTERED',age)
    if age==2048:
        line('P1 positive',a(d['FP.y']>0),gt(.75))
        line('P1 peak/null',ab('FP.y')/ab('FQ.y'),gt(1.5))
        return
    for rate in 'FH':
        line('P1 '+rate+' tuned/mismatch',ab(rate+'P.y')/ab(rate+'X.y'),gt(1.5))
    line('P1 peak/null',ab('FP.y')/ab('FQ.y'),gt(2))
    line('P1 peak/slow',ab('FP.y')/ab('FL.y'),gt(1.5))
    line('P1 positive',a(d['FP.y']>0),gt(.85))
    line('P1 y/forecast',a('FP.y')/a('FP.p'),(.53,1.30))
    energy = t(PRIMARY,'.y2')
    h = t(PRIMARY,'.err')/energy
    line('P1 relative SSE',h,lt(.45))
    for method in ('common','none'):
        line('P1 gain vs '+method,t(PRIMARY,'.'+method+'.err')/energy-h,gt(.12))
    y,p = d['FA.y'],d['FA.p']
    line('P2 positive',a(y>0),gt(.8))
    line('P2 y/known',a(y)/a(p),(.55,1.35))
    line('P2 y/noise',a(y)/a('FE'),(.48,1.45))
    line('P2 aligned/native',ab('FA.y')/ab('FN.y'),gt(1.6))
    line('P2 aligned/balanced',ab('FA.y')/ab('FB.y'),gt(1.7))
    for label,x in [('shift',np.roll(p,-1)),('inertia',d['FA.none.end'])]:
        line('P2 MSE '+label+' minus known',a((y-x)**2-(y-p)**2),gt(0))
    for rate in 'FH':
        line('P2 '+rate+' aligned/other',a(rate+'A.y')/ab(rate+'W.y'),gt(1.5))
    line('P2 replica positive',a(d['rep.FA.y']>0),gt(.75))
    line('P2 replica aligned/native',ab('rep.FA.y')/ab('rep.FN.y'),gt(1.4))
    line('P3 peak choices',a('FP.chg'),gt(.035))
    line('P3 peak/null',a('FP.chg')/a('FQ.chg'),gt(1.7))
    line('P3 order choices',a('FA.chg'),gt(.015))
    line('P3 aligned/native',a('FA.chg')/a('FN.chg'),gt(1.15))
    line('P3 peak excess CE',a('FP.excess'),gt(0))
    line('P3 conditional F1',s.f1('FP','H'),gt(.45))
    line('P3 vs inertia',s.f1('FP','H')-s.f1('FP','none'),gt(.10))
    def e(key):
        return t(('FP','FQ'),'.'+key+'err')
    line('P4 joint SSE',e('joint.')/t(('FP','FQ'),'.y2'),lt(.23))
    for key,bound in [('',.66),('vonly.',.66),('nox.',.83)]:
        line('P4 joint versus '+(key[:-1] or 'linear'),e('joint.')/e(key),lt(bound))
    line('P4 phase ratio',ab('Ftune.y')/ab('Fzero.y'),gt(1.7))
    line('P4 signed retuned minus 1.25peak',a('Ftune.y')-1.25*a('FP.y'),gt(0))
    line('P4 choice ratio',a('Ftune.chg')/a('Fzero.chg'),gt(1.45))
    line('P5 C/S',e('C.')/e('S.'),lt(.75))
    line('P5 VC/VS',e('VC.')/e('VS.'),lt(.75))
    line('P5 VC/original',e('VC.')/e(''),lt(.60))
    line('P5 VC minus S',a('FP.VC.y')-a('FP.S.y'),gt(.0008))
    line('P5 |y| cut/sham',ab('Fcut.y')/ab('Fsham.y'),lt(.50))
    line('P5 choices cut/sham',a('Fcut.chg')/a('Fsham.chg'),lt(.80))


def dynamics(s,age):
    a,d,ab,line,t = s.avg,s.d,s.ab,s.line,s.total
    print('STATE',age)
    for key in ('a','lam','C','aK','qK','qShamDot','bShamDot','bShamQ','normB','radius','cubic'):
        v = d[key]
        print(key,'mean',fmt(a(key)),'min/median/max',*np.quantile(v,[0,.5,1]).round(8))
    print('a >= 38',sum(d['a']>=38),'ties k',sum(d['kF']==d['kH']))
    for key in ('kF','kH'):
        print(key,'counts',sorted(Counter(d[key].astype(int).tolist()).items()))
    line('projected C/Fisher',a('C')*B/a('lam'))
    line('known batch C / estimate',a('mean_batch_C')/a('C'))
    if age==4096:
        k = d['sweep.k']
        print('sweep k counts',sorted(Counter(k.astype(int).tolist()).items()))
        line('peak exact',a(k==d['kF']))
        line('peak within one',a(abs(k-d['kF'])<=1))
        line('peak exact minus modal bin (in-sample)',a((k==d['kF'])*1.-(k==Counter(k).most_common(1)[0][0])))
        line('amplitude at predicted k / maximum',a('sweep.ratio'))
        for j in range(1,16):
            peak,null = d[f'Fp{j}.y'],d[f'Fq{j}.y']
            print('k',j,'pred',fmt(a(f'Fp{j}.p')),'signed',fmt(a(peak)),'quad',fmt(a(null)),
                  'radius',fmt(a(np.hypot(peak,null))))
    print('ODD DISPLACEMENT: terminal q, frozen prediction, abs q, normalized trace error, share of terminal squared scaled length on q and q-weighted final Adam multiplier')
    for arm in (*PRIMARY,'FL','FZ','FR','Fsmall','Fbig','Ftune','Fzero','Ffixed','Ffixed0','Fgain','Fgain0',
                'FA','FW','FB','FN','FC','FI','FK','FM','Fcut','Fsham','HA','HW','HB','HN','HC','HI',
                'rep.FP','rep.FQ','rep.FA','rep.FN','rep.FB','rep.FW','rep.Fcut','rep.Fsham','rep.HA','rep.HW'):
        print(arm,fmt(a(arm+'.y')),fmt(a(arm+'.p')),fmt(ab(arm+'.y')),fmt(a(arm+'.err')/a(arm+'.y2')),
              fmt(a(d[arm+'.y']**2)/a(arm+'.z2')),fmt(a(arm+'.end_vratio')))
    print('BOTH RATE/PHASES: relative SSE in q, R signs all times and last, unscaled terminal relative SSE')
    for method in METHODS:
        tag = '.'+method+'.'
        print(method,fmt(t(PRIMARY,tag+'err')/t(PRIMARY,'.y2')),fmt(t(PRIMARY,tag+'R')/len(PRIMARY)),
              fmt(t(PRIMARY,tag+'R32')/len(PRIMARY)),fmt(t(PRIMARY,tag+'errW')/t(PRIMARY,'.w2')))
    print('ORDER: gain, rank, calibration, phase-specific transfer')
    for label in ('F','H','rep.F','rep.H'):
        y = d[label+'A.y']
        p = d[label+'A.p']
        s.compare(label+' known',y,p)
        s.compare(label+' C',y,d[label+'E'])
        s.compare(label+' Fisher',y,d[label+'Fisher'])
        line(label+' aligned vs opposite-rate winner',a(y>abs(d[label+'W.y'])))
        line(label+' positive',a(y>0))
        line(label+' known y/predicted',a(y)/a(p))
        line(label+' native variance / noise estimate',a(d[label+'N.y']**2)/a(label+'var'))
        line(label+' native variance / Fisher',a(d[label+'N.y']**2)/a(label+'Fvar'))
        line(label+' known MSE vs best constant (in-sample)',a((y-p)**2)/(a(y*y)-a(y)**2))
    for arm in ('FA','HA','FN','FP'):
        print(arm,'q relative SSE, R all, R final, W final relative SSE')
        for method in METHODS:
            tag = arm+'.'+method+'.'
            print(method,fmt(a(tag+'err')/a(arm+'.y2')),fmt(a(tag+'R')),fmt(a(tag+'R32')),
                  fmt(a(tag+'errW')/a(arm+'.w2')))
    for other in ('FC','FI','FM','FK','FW','FN','FB','Fcut','Fsham'):
        line('FA signed minus |'+other+'|',a('FA.y')-ab(other+'.y'))
    line('FA cross-stream corr',s.corr(d['FA.y'],d['rep.FA.y']))
    line('FP cross-stream corr',s.corr(d['FP.y'],d['rep.FP.y']))
    print('NONLINEAR: relative SSE pooled original FP,Q and each of P,Q,small,big,retuned,null')
    for label in ('','scalar.','vonly.','nox.','nocubic.','nov.','neither.','joint.'):
        e = '.'+label+'err'
        print(label[:-1] or 'linear',fmt(t(('FP','FQ'),e)/t(('FP','FQ'),'.y2')),
              *(fmt(a(k+e)/a(k+'.y2')) for k in ('FP','FQ','Fsmall','Fbig','Ftune','Fzero')))
    for arm in ('FP','FQ','Fsmall','Fbig','Ftune','Fzero'):
        s.compare(arm+' joint',d[arm+'.y'],d[arm+'.joint.end'])
        s.compare(arm+' scalar',d[arm+'.y'],d[arm+'.scalar.end'])
        print(arm,'outside observed/pred',fmt(a(arm+'.outside')),fmt(a(arm+'.poutside')),
              'midpoint scalar cosine',fmt(a(arm+'.dotmid')/np.sqrt(a(arm+'.m2')*a(arm+'.pm2'))),
              'rel SSE',fmt(a(arm+'.em2')/a(arm+'.m2')),
              'midpoint full relative SSE',fmt(a(arm+'.offerr')/a(arm+'.off2')))
    pq = ('FP','FQ')
    line('joint / fitted rho λ SSE',t(pq,'.joint.err')/t(pq,'.scalar.err'))
    for other in ('Ffixed','Fgain'):
        line('tuned minus '+other+' signed peak',a('Ftune.y')-a(other+'.y'))
        line('tuned minus '+other+' absolute null',ab('Fzero.y')-ab(other+'0.y'))
        line('tuned minus '+other+' choice contrast',a('Ftune.chg')-a('Fzero.chg')-a(other+'.chg')+a(other+'0.chg'))
    print('CLAMP: error vs linear divided by predicted energy, final FP and FQ, disagreements P and Q')
    for code in ('','C.','S.','V.','VC.','VS.'):
        print(code[:-1] or 'ordinary',fmt(t(pq,'.'+code+'err')/t(pq,'.base')),
              *(fmt(a(k+'.'+code+stat)) for stat in ('y','chg') for k in pq))
    print('max normalized midpoint residual',max(max(d[k+'.'+c+'.maxmid']) for k in pq for c in ('C','VC')))


def behavior(s):
    a,d,line = s.avg,s.d,s.line
    print('BEHAVIOR: disagreements, fix, break, both wrong, mean accuracy and CE, excess accuracy and CE over untouched at same rate')
    for k in ('F','H'):
        print(k,'untouched acc and CE',fmt(a(k+'N.untouched')),fmt(a(k+'N.untouched_ce')))
    from metrics import JUDGED,REPEAT
    for k in (*JUDGED,*('rep.'+x for x in REPEAT)):
        print(k,*(fmt(a(k+'.'+key)) for key in ('chg','fix','break','wrong','acc','ce','net','excess')))
    print('CONDITIONAL/BLIND: exact new answer F1, recall, precision, sign of true margin movement, relative margin SSE')
    for arm in ('FP','FA','FQ','Ftune'):
        for method in (*METHODS,'joint','jointN','measQ','measSham','batch','cut'):
            key = arm+'.'+method+'.'
            if key+'hit' not in d:
                continue
            hit = a(key+'hit')
            print(arm,method,fmt(s.f1(arm,method)),fmt(hit/a(arm+'.chg')),fmt(hit/a(key+'ask')),
                  fmt(a(key+'margin_sign')),fmt(a(key+'margin_sse')/a(arm+'.margin2')))
        print(arm,'minus/plus vs untouched disagreement',fmt(a(arm+'.vsN-.chg')),fmt(a(arm+'.vsN+.chg')))
    for arm in ('FP','FA','Ftune'):
        line(arm+' measured Q minus sham F1',s.f1(arm,'measQ')-s.f1(arm,'measSham'))
        line(arm+' choice corr with observed |q|',s.corr(d[arm+'.chg'],abs(d[arm+'.y'])))
        line(arm+' choice corr with predicted |q|',s.corr(d[arm+'.chg'],abs(d[arm+'.p' if arm=='FA' else arm+'.joint.end'])))
    print('RELEASE: off-drive updates, terminal |q|, disagreement, net accuracy and excess CE over paired native-order control FN')
    for name in ACTIVE:
        for delay in PASSAGE:
            k = f'{name}+{delay}'
            ref = f'FN+{delay}'
            print(k,fmt(s.ab(k+'.y')),fmt(a(k+'.chg')),fmt(a(k+'.acc')-a(ref+'.acc')),fmt(a(k+'.ce')-a(ref+'.ce')))


def summarize(rows):
    status = Counter()
    print('Bootstrap starts, PCG64',SEED,'draws',BOOT,'pointwise 95% percentile intervals. No multiplicity adjustment.')
    for age in AGES:
        group = [r for r in rows if r['age']==age]
        s = Study(group)
        print('AGE',age,'starts',len(group))
        with np.errstate(divide='ignore',invalid='ignore'):
            registered(s,age)
            dynamics(s,age)
            behavior(s)
            movement(s)
        status.update(s.status)
    print('Registered totals',dict(status))


def report(lo,hi):
    t = time.process_time()
    rows=[]
    for i in range(lo,hi):
        rows.extend(metrics(i,age) for age in AGES)
        if i==lo or (i+1)%8==0:
            print('score starts',lo,i+1,'CPU s',round(time.process_time()-t,2),flush=True)
    keys = sorted({k for r in rows for k in r} - {'age','seed'})
    keys = ['seed','age']+keys
    target = ROOT/'seeds.tsv' if lo==0 and hi==128 else CACHE/f'seeds_{lo}_{hi}.tsv'
    with target.open('w') as f:
        print(*keys,sep='\t',file=f)
        for r in rows:
            print(*(format(r[k],'.17g') if k in r else 'NA' for k in keys),sep='\t',file=f)
    print('per-start rows and columns',len(rows),len(keys),'sha256',sha256(target.read_bytes()).hexdigest())
    summarize(rows)
    print('score CPU s',time.process_time()-t)


def movement(s):
    print('REALIZED: mean trajectory total squared motion, odd squared motion, final local output energy')
    for arm in ('FP','FQ','FX','FL','FR','Fsmall','Fbig','Ftune','Fzero','FA','FN','FB','Fcut','Fsham'):
        print(arm,*(fmt(s.avg(arm+'.'+key)) for key in ('movement','oddstep','H2')))
    for arm,keys in [('FA',('H','K','none','measQ')),('FP',('H','joint','none','measQ')),('Ftune',('joint','measQ'))]:
        for code in keys:
            s.compare(arm+' '+code+' change rate',s.d[arm+'.chg'],s.d[arm+'.'+code+'.ask'])
            s.compare(arm+' '+code+' signed CE',s.d[arm+'.pmce'],s.d[arm+'.'+code+'.ce'])
