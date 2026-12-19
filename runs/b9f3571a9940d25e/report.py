"""Paired statistics and registered tests. Each net, including tied classifiers, counts once."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from core import CELLS, FIRST, RATES, STEPS, setup
from evaluate import load, scoring_pairs


@lru_cache
def bootstrap(count):
    items = np.random.default_rng(947300).integers(count,size=(20000,count))
    weight = np.zeros_like(items,dtype=float)
    np.add.at(weight,(np.arange(len(items))[:,None],items),1/count)
    return weight


def interval(v):
    v = np.asarray(v)
    assert v.ndim == 1 and np.isfinite(v).all()
    low,high = np.quantile(bootstrap(len(v))@v,(.025,.975))
    return v.mean(),low,high


def choose(data,d,n,t,p):
    if n==3 and p[0].upper()=='E':
        p = ('H' if p[0]=='E' else 'h')+p[1:]
    return data[d,n,t,p]


def pick(data, n, p, key, d=None, t=512, rate=None):
    if d is None:
        return (pick(data,n,p,key,4,t,rate)+pick(data,n,p,key,16,t,rate))/2
    if rate and rate!=RATES[d]:
        p=p.lower()
    return choose(data,d,n,t,p)[key]


def tests(data):
    family = []
    def m(n,p,key='sall',d=None,t=512,rate=None):
        return pick(data,n,p,key,d,t,rate)

    def effect(n, ab, key='sall', t=512):
        return m(n,ab[0],key,t=t)-m(n,ab[1],key,t=t)

    def show(name,v,thr=None,greater=True,primary=True):
        if not np.isfinite(v).all():
            print(f'{name:40} undefined denominator on {np.sum(~np.isfinite(v))} panel/start pairs')
            return
        a = v.mean(0)
        point,l,h = interval(a)
        marker = ''
        if thr is not None:
            if primary:
                family.append((name,(a-thr)*(1 if greater else -1)))
            ok = (l>thr if greater else h<thr) if primary else (point>thr if greater else point<thr)
            marker = ('>' if greater else '<')+f'{thr:.3f} '+('PASS' if ok else 'MISS')
        p0,p1 = v.mean(1)
        print(f'{name:40} {point: .6f} [{l: .6f},{h: .6f}] {p0: .5f} {p1: .5f}'
              f' pos={sum(a>0):2} {marker}'.rstrip())

    print('Primary. Point [paired start 95% percentile] panel1 panel2 positive starts. Strict CI thresholds.')
    for d in (4,16):
        for j,k in enumerate(('sall','c')):
            show(f'P1 H length effect d{d} {k}',m(10,'H',k,d)-m(3,'H',k,d),(.18,.08)[j])
    for d in (4,16):
        for j,k in enumerate(('sall','sr')):
            show(f'P2 E length effect d{d} {k}',m(10,'E',k,d)-m(3,'E',k,d),(.12,.10)[j])
    for rate in (.01,.02):
        show(f'P2 E length effect rate {rate} sall',m(10,'E',rate=rate)-m(3,'E',rate=rate),.12)
    show('P2 n10 H-E sall',effect(10,'HE'),.15,False)
    show('P2 n10 K minus n3 H sall',m(10,'K')-m(3,'H'),.08)
    for ab,k,limit in [('EX','sall',.25),('BX','sall',.20),('AX','sall',.15),('AB','c',.10)]:
        show(f'P3 n10 {ab[0]}-{ab[1]} {k}',effect(10,ab,k),limit)
    show('P4 n10 O-U c',effect(10,'OU','c'),.10)
    show('P4 n3 O-U sall',effect(3,'OU'),.08)

    if len(family)==18:
        x = np.stack([v for _,v in family],1)
        center = x.mean(0)
        replicate = bootstrap(len(x))@x
        se = replicate.std(0)
        limit = np.quantile(np.max(np.abs(replicate-center)/np.maximum(se,1e-12),1),.95)
        print('\nExploratory simultaneous sensitivity. Threshold clearance in predicted direction.')
        print(f'95% max absolute centered bootstrap deviation / bootstrap SE across 18 endpoints = {limit:.4f}.')
        for (name,_),mean,s in zip(family,center,se):
            print(f'{name:40} {mean:+.6f} [{mean-limit*s:+.6f},{mean+limit*s:+.6f}]')

    print('\nSecondary. Point thresholds only.')
    for k in ('si','sr','so'):
        show(f'n10 E {k}',m(10,'E',k),.75,primary=False)
    for ab,k,limit in [('EH','c',-.05),('ME','c',.04),('LH','sall',-.12),('AB','f',.08)]:
        show(f'n10 {ab[0]}-{ab[1]} {k}',effect(10,ab,k),limit,ab!='EH',False)
    for arm,lim in [('H',.70),('E',.50)]:
        show(f'n10 {arm} f',m(10,arm,'f'),lim,primary=False)
    for k in ('sall','Yy'):
        show(f'n10 E-H 2048 {k}',effect(10,'EH',k,2048),0,k=='sall',False)

    print('\nExploratory n3 common parity substitution. Matched order powers, predicted before scoring.')
    for k in ('sall','c'):
        show(f'n3 O-E {k}',effect(3,'OE',k),.05,True,False)
    for d in (4,16):
        for k in ('sall','si','sr','so','c','f','f2','move','new','Yscale','Yy','Zz'):
            show(f'n3 O-E d{d} {k}',m(3,'O',k,d)-m(3,'E',k,d))

    print('\nAdditional contrasts. Exploratory and conditional on test inputs.')
    for n in (3,10):
        for p in (('H' if n==3 else 'HE')+'ABXOU'+('KML' if n==10 else '')):
            for k in ('sall','si','sr','so','c','f','f2','strict'):
                show(f'n{n} {p} {k}',m(n,p,k))
            show(f'n{n} {p} c-loo', m(n,p,'c')-m(n,p,'loo'))
            show(f'n{n} {p} f-loof', m(n,p,'f')-m(n,p,'loof'))
        for k in ('sall','c','f','f2'):
            for ab in ('EB','EA','BX','AX','AB','OU','UB','OE')+(('HE','KE','LE','ME') if n==10 else ()):
                show(f'n{n} {ab[0]}-{ab[1]} {k}',effect(n,ab,k))
            show(f'n{n} (E-B)-(A-X) {k}',effect(n,'EB',k)-effect(n,'AX',k))
            for p in ('H' if n==3 else 'HE'):
                show(f'n{n} {p} ZR-YR {k}',m(n,p+'r',k)-m(n,p+'i',k))
                show(f'n{n} {p} YZ-YR {k}',m(n,p,k)-m(n,p+'i',k))
                show(f'n{n} {p} fast-slow {k}',m(n,p,k,rate=.02)-m(n,p,k,rate=.01))
    for p in 'HE':
        for n in (3,10):
            for rate in (.01,.02):
                for k in ('sall','c','f'):
                    show(f'n{n} {p} d16-d4 rate {rate} {k}',
                         m(n,p,k,16,rate=rate)-m(n,p,k,4,rate=rate))
    print('\nDo linear removal, entropy matching and random reflection close each gap?')
    for p in 'HEKML':
        for k in ('sall','si','sr','so','c','f','strict','newf'):
            show(f'n10 {p} minus n3 H {k}',m(10,p,k)-m(3,'H',k))
    print('\nTeacher preference in choices only. Positive gap means more Z than Y choices by the Z learner.')
    for t in STEPS:
        for n in (3,10):
            for p in ('H' if n==3 else 'HE'):
                show(f'n{n} {p} t{t} Zz-Zy',m(n,p,'Zz',t=t)-m(n,p,'Zy',t=t))
                show(f'n{n} {p} t{t} Z q',m(n,p,'Zq',t=t))
    print('\nFull two-by-two-by-two decomposition at t512. Average over the other factors with equal cell weights.')
    for p in 'HE':
        for k in ('sall','si','sr','so','c','f'):
            grid = np.array([[[m(n,p,k,d,rate=r) for r in (.01,.02)] for d in (4,16)] for n in (3,10)])
            for j,name in enumerate(('n10-3','d16-4','rate .02-.01')):
                show(f'{p} {name} {k}',np.diff(grid,axis=j).mean((0,1,2)))
            show(f'{p} n x width {k}',np.diff(np.diff(grid,axis=0),axis=1).mean((0,1,2)))
            show(f'{p} n x rate {k}',np.diff(np.diff(grid,axis=0),axis=2).mean((0,1,2)))
    for d in (4,16):
        for k in ('sall','si','sr','so','c','f'):
            show(f'E length effect d{d} {k}',m(10,'E',k,d)-m(3,'E',k,d))
            show(f'n10 H-E d{d} {k}',m(10,'H',k,d)-m(10,'E',k,d))


def tables(data):
    print('\nDescriptive means skip undefined conditional ratios only. Zero denominator counts below.')
    for key,cell in data.items():
        bad = {k:int((~np.isfinite(a)).sum()) for k,a in cell.items() if not np.isfinite(a).all()}
        if bad:
            print(key,bad)
    def table(title,cols,which=lambda p,t:True, pooled=False):
        print('\n'+title)
        print('   d  n    t   p',' '.join(f'{k:>9s}' for k in cols))
        for d,n in CELLS:
            if pooled and d==16:
                continue
            for t in STEPS:
                for p in scoring_pairs(n,t):
                    if which(p,t):
                        cell = choose(data,d,n,t,p)
                        v = []
                        for k in cols:
                            a = cell[k]
                            if pooled:
                                a = np.stack([a,choose(data,16,n,t,p)[k]])
                            v.append(np.nanmean(a) if np.isfinite(a).any() else np.nan)
                        print(f'{"both" if pooled else d:>4} {n:2} {t:4} {p:>3}', ' '.join(f'{q:9.5f}' for q in v))
    table('All rows. Zero earns half. Movement from initialization, then last interval. Pooled error conditional follows.',
          ['sall','si','sr','so','lateall','c','f','strict','f2','Yy','Zy','Zz','Ytied','Ztied'])
    table('Choices at 512. loo = other starts on same inputs, chance = independent class frequencies. move = Y changed from initial, new = agreement given that move.',
          ['c','chance','rankchance','loo','f','loof','move','moveZ','new','newf','bothstrict','Ymodal','Zmodal'],
          lambda p,t:t==512)
    table('Fixed initial versus latest movement and zero frequency by input, recurrent, output.',
          ['latei','later','lateo','zeroi','zeror','zeroo','cosall','cosi','cosr','coso'],
          lambda p,t:t==512 or p in 'HE')
    table('Step norms. an,bn = displacement, ab = distance, grad = last minibatch, ema and rms debiased, adam before decay.',
          ['an','bn','ab','grad','ema','rms','adam','sizei','sizer','sizeo','diffi','diffr','diffo'],
          lambda p,t:t==512 or p in 'HE')
    table('Pooled CE against native Y and wrong Z. q = mean sign of native minus Z logit. scale = RMS centered logits.',
          ['Yy','Yz','Zy','Zz','Ycey','Ycez','Zcey','Zcez','Yq','Zq','Yconf','Zconf','Yscale','Zscale'],
          lambda p,t:len(p)==1 and (t==512 or p in 'HE'),pooled=True)
    print('\nError conditioning. Ratio of pooled arm counts versus equal-weight conditional means.')
    for n in (3,10):
        for p in ('H' if n==3 else 'HE')+'ABXOU'+('KML' if n==10 else ''):
            pooled = pick(data,n,p,'wrong').mean()/pick(data,n,p,'errors').mean()
            print(f'n{n} {p} pooled {pooled:.6f} mean {pick(data,n,p,"f").mean():.6f}')
    print('\nIndividual 512. Full matched-panel averages. Each H,E block gives s,i,r,o,c,f,strict and native accuracy.')
    cols = ['sall','si','sr','so','c','f','strict','Yy']
    for d,n in CELLS:
        for i in range(next(iter(data.values()))['c'].shape[1]):
            out = [pick(data,n,p,k,d)[:,i].mean() for p in ('H' if n==3 else 'HE') for k in cols]
            print(f'{FIRST+i} {d:2} {n:2}',' '.join(f'{v:.5f}' for v in out))


def changes(data):
    print('\nPost hoc after observing X. Partition same choices into both unchanged and a shared new decision.')
    print('Label regime, length, step, same, unchanged, shared new, rate given Y changed, both changed.')
    def parts(cell):
        moved = cell['move']
        assert np.array_equal(moved==0,np.isnan(cell['new']))
        new = np.nan_to_num(cell['new'])*moved
        old = cell['c']-new
        both = old+moved+cell['moveZ']-1
        assert np.min(both-new)>-1e-12 and np.min(old)>-1e-12
        return np.array([cell['c'],old,new,moved,both])
    def summary(x):
        same,old,new,moved,both = x.mean((1,2))
        return ' '.join(f'{a:.6f}' for a in (same,old,new,new/moved,both))
    for n in (3,10):
        for t in STEPS:
            results = {}
            for p in ('H' if n==3 else 'HE')+('ABXOU' if t<=1024 else '')+('KML' if n==10 and t==512 else ''):
                q = np.mean([parts(data[d,n,t,p]) for d in (4,16)],0)
                results[p] = q[2].mean(0)
                print(p,n,t,summary(q))
            if t==512:
                for a,b in (('H','X'),('B','X'),('A','X'),('O','U'))+((('E','H'),('E','X'),('E','B')) if n==10 else ()):
                    point,low,high = interval(results[a]-results[b])
                    print(f'{a}-{b} n{n} shared new {point:.6f} [{low:.6f},{high:.6f}]')
            if n==10 and t in (512,2048):
                for d in (4,16):
                    for p in ('HEABX' if t==512 else 'HE'):
                        print(f'd{d}',p,n,t,summary(parts(data[d,n,t,p])))


if __name__ == '__main__':
    setup()
    data = load(Path(sys.argv[1]))
    tests(data)
    tables(data)
    changes(data)
