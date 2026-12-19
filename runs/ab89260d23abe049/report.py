"""Paired start-level uncertainty, conditional on the two prefix panels."""
import sys

import numpy as np

from base import CACHE, NAMES, STARTS, STATES

N = len(STARTS)
DRAW = np.random.default_rng(936109).multinomial(N,np.ones(N)/N,20000)/N


def load(state):
    with np.load(CACHE / f'{state}.npz') as f:
        return dict(zip(f['fields'].tolist(),np.moveaxis(f['data'],-1,0)))


def reduce(d, where=slice(None),panels=slice(None)):
    return {k:v[:,panels,where].reshape(len(v),-1).mean(1) for k,v in d.items()}


def estimate(label, a, b=None, limit=None, point=False):
    b = np.ones_like(a) if b is None else b
    theta = a.mean()/b.mean()
    lower,upper = np.quantile((DRAW@a)/(DRAW@b),[.025,.975])
    line = [label,f'{theta:.6f}',f'[{lower:.6f},{upper:.6f}]']
    if limit is not None:
        rule = theta if point else lower
        line += ['point' if point else 'lo','>', str(limit), 'PASS' if rule>limit else 'FAIL']
    print(*line)


def one(d, mark=True):
    r = d['D']
    estimate('G0',d['G0'])
    estimate('G1',d['G1'])
    for arm in ['T','U','R','B']:
        estimate(f'{arm} E',d[arm+'E'])
        estimate(f'{arm} E/D',d[arm+'E'],r,.45 if mark and arm=='T' else None)
        estimate(f'{arm} loss six',d[arm+'strict'])
    for sham in ['U','R']:
        estimate('T-'+sham+' E/D',d['TE']-d[sham+'E'],r,.10 if mark else None)
        estimate('T-'+sham+' loss six',d['Tstrict']-d[sham+'strict'],limit=.03 if mark else None)
    estimate('T loss early eligible',d['Told'])
    estimate('T loss both high',d['Tboth'])
    estimate('T old-both',d['Told']-d['Tboth'],limit=.04 if mark else None)
    estimate('T old false swaps from correct',d['Tfalse'])
    estimate('E/D rising',d['Er'],d['Dr'])
    estimate('E/D falling',d['TE']-d['Er'],r-d['Dr'])
    estimate('Natural norm B/L squared',d['norm1'],d['norm0'])
    estimate('Pred E',d['pred'])
    estimate('Pred MSE',d['mse'])
    for key in ['zero','mseU','mseO','mseD']:
        estimate('MSE improvement over '+key,d[key]-d['mse'],d[key],
                 .05 if mark and key in ['zero','mseU'] else None)
    estimate('MSE improvement T-U vs zero',d['cmp']-d['cmpErr'],d['cmp'])
    for key in ['six','Tstrict','Ustrict','Rstrict','Bstrict','sign','alive','posE','radius0','radius1']:
        estimate(key,d[key])
    print('ALL branch metrics, 00 01 10 11: start acc, loss and fraction changed for T U R half B')
    for key in ['acc','TL','TX','UL','UX','RL','RX','BL','BX']:
        print(key,*(f"{d[key+b].mean():.6f}" for b in ['00','01','10','11']))
    print('Nonpositive D',int((r<=0).sum()),'negative E',int((d['TE']<0).sum()))


def show(d, keys, names):
    print('name', *keys)
    for i,name in enumerate(names):
        def value(key):
            a,_,b = key.partition('/')
            return d[a][i]/d[b][i] if b and d[b][i]!=0 else d[a][i] if not b else float('nan')
        print(name,*(f'{value(key):.6f}' for key in keys))


def effects():
    raw = load('N64')
    print('N65536: T equal, U uniform, R random, B half. P1, P2, P3 thresholds use bootstrap lower.')
    result = reduce(raw)
    one(result)
    print('Delayed only t=7,8')
    early = reduce(raw,slice(2))
    estimate('T E/D',early['TE'],early['D'],.4,True)
    estimate('T-U E/D',early['TE']-early['UE'],early['D'])
    estimate('T-R E/D',early['TE']-early['RE'],early['D'])
    parts = [reduce(raw,panels=j) for j in range(2)]+[reduce(raw,j) for j in range(3)]
    names = ['936100','936101',7,8,9]
    vals = {k:np.array([s[k].mean() for s in parts]) for k in raw}
    show(vals, 'G0 G1 D TE UE RE TE/D UE/D RE/D Ta0 Ta1 six Tstrict Ustrict Rstrict Told Tboth pred mse mseU mseO zero'.split(),names)
    print('Paired starts, before bootstrap')
    show(result,'D TE UE RE six Tstrict Ustrict Rstrict Told Tboth pred mse mseU mseO zero'.split(),STARTS)


def growth():
    series = {state:reduce(load(state)) for state in STATES}
    means = {k:np.array([series[s][k].mean() for s in series]) for k in series['N4']}
    print('Training, units 1024 updates (NN,NT,NC switches +16384 and TN,CN,TT +65536).')
    show(means,'G0 G1 D TE TE/D UE/D TE/F pred/mag Ta0 Ta1 Tstrict Told Tboth pred mse mseU'.split(),STATES)
    for a,b,cut in [('N64','N4',.15),('NC','NT',0)]:
        for num,den in [('TE','F'),('pred','mag')]:
            def difference(pool):
                def ratio(s):
                    return pool(series[s][num])/pool(series[s][den])
                return ratio(a)-ratio(b)
            d = difference(np.mean)
            ci = np.quantile(difference(lambda v:DRAW@v),[.025,.975])
            print(f'{a}-{b} {num}/{den} {d:.6f} [{ci[0]:.6f},{ci[1]:.6f}] point > {cut}',
                  'PASS' if d>cut else 'FAIL')
    print('Development endpoints and late transition')
    z = load('zoo')
    names = [*NAMES,'s2_65536','s2_131072']
    show(reduce(z),'G0 G1 D TE TE/D UE/D RE/D Ta0 Ta1 six Tstrict Ustrict Rstrict Told Tboth pred mse mseU'.split(),names)
    print('t9 alone, k=6')
    show(reduce(z,2),'D TE/D UE/D RE/D Ta0 Ta1 Tstrict Told Tboth'.split(),names)


def pooled(d):
    return {k:np.r_[x[:6],x[6:].mean()] for k,x in d.items()}


def histories():
    with np.load(CACHE/'hist.npz') as f:
        gap = dict(zip(f['middle'],np.moveaxis(f['gap'],-1,0)))
        hi = dict(zip(f['high'],np.moveaxis(f['hi'],-1,0)))
        order = list(f['order'])
    print('Middle rivals, 2 or 3 slots, equally weighted within count. MSE except last five means')
    for j in [0,1,slice(None)]:
        avg = reduce(gap,j)
        show(pooled(avg),list(gap),[*NAMES,'N64'])
        t = avg['top'][6:]
        for key in ['clip','forget','mean','minone','fitBoth','maxgap']:
            x = avg[key][6:]
            limit = .10 if key in ['clip','forget'] else 0 if key=='mean' else None
            estimate(f'middle {j} gain vs {key}',x-t,x,limit,True)
    for j in range(2):
        avg = reduce(gap,panels=j)
        print('Middle panel',936100+j,'top clip forget mean', *(f'{avg[k][6:].mean():.6f}' for k in ['top','clip','forget','mean']))
    print('Later highs, X=10. Order from low to high, e.g. X79 = 10th is smallest.')
    def combine(selected):
        grouped = {k:v[:,:,selected].sum(2).mean(1) for k,v in hi.items()}
        return {k:v/grouped['mass'] for k,v in grouped.items()}
    for count in (2,3,4):
        for label in ('all','rising','falling'):
            mask = [len(s)==count and (label=='all' or sorted(s,reverse=label=='falling')==list(s)) for s in order]
            d = combine(mask)
            print(count,label,'MSE and F0 F1 Fk')
            show(pooled(d),list(d)[:-1],[*NAMES,'N64'])
            for key in ['additive','zero','first','largest']:
                x = d[key][6:]
                estimate(f'{count} {label} gain vs {key}',x-d['mean'][6:],x,
                         0 if count>=3 and label=='all' and key in ('additive','zero') else None,True)
    print('N64 per ordering, mean, additive, zero, first, last, largest, max-single MSE and F0 F1 Fk, weighted mass')
    for i,s in enumerate(order):
        d = combine([i])
        print(s,*(f'{v[6:].mean():.6f}' for v in list(d.values())[:-1]),f"{hi['mass'][6:,:,i].mean():.6f}")


def controls():
    for k in [6,8]:
        rows = reduce(load(f'controls{k}'))
        print('Independent k',k,'T true equalization, S sign-only, W weight product, F fitted, Q shuffled, P inverse boost, M mirror, C matched norm center, A matched center.')
        names = [*NAMES,'s2_65536','s2_131072','N64']
        d = {f:np.r_[x[:8],x[8:].mean()] for f,x in rows.items()}
        show(d, ['D']+[a+'E/D' for a in 'TSWFQPMCA'],names)
        show(d,['six']+[a+'strict' for a in 'TSWFQPMCA'],names)
        show(d,[a+'old' for a in 'TWFPMCA']+[a+'both' for a in 'TWFPMCA'],names)
        s = {f:x[8:] for f,x in rows.items()}
        for arm in 'SWFQ':
            estimate('T-'+arm+' normalized',s['TE']-s[arm+'E'],s['D'])
            estimate('T-'+arm+' six loss',s['Tstrict']-s[arm+'strict'])
            estimate(arm+' mean squared error of E vs T',s[arm+'err'])
        estimate('P boost/D',s['PE'],s['D'])
        for other in ['M','C','A']:
            estimate('P-'+other+' boost/D',s['PE']-s[other+'E'],s['D'])
        print('Reversal of the direction in each branch, P and mirrored M')
        show(d,'Pa0 Pa1 Ma0 Ma1 PL00 PL10 ML00 ML10 PX11 MX11'.split(),names)


def veto():
    from scipy.stats import spearmanr
    with np.load(CACHE/'veto.npz') as f:
        raw = dict(zip(f['fields'],np.moveaxis(f['data'],-1,0)))
        extra = dict(zip(f['keys'],np.moveaxis(f['extra'],-1,0)))
        names = f['models']
    print('Source gain A; restored G1 as fraction of unedited D, with and without the gate patch')
    d = {k:v.mean(1) for k,v in raw.items()}
    for key in ['P0','M0','Zgate','Pgate','Mgate','Cgate','Agate','Psham','Pall']:
        d[key] = d[key]-d['G1']
    d['syn'] = d['Pgate']-d['Zgate']-d['P0']
    d['on'] = (d['P0']-d['M0'])/2
    d['off'] = (d['Pgate']-d['Mgate'])/2
    d['joint'] = d['off']-d['on']
    v = {k:x[8:] for k,x in d.items()}
    big = v['gain']>10
    for field in ['on','joint','syn','P0','Pgate','Zgate']:
        rho = spearmanr(v['gain'],v[field]/v['D']).statistic
        print('A vs',field,'/D Spearman',f'{rho:.5f}')
    grouped = {name:np.r_[arr[:8],arr[8:].mean(),*[arr[8:][mask].mean() for mask in [big,~big] if mask.any()]]
               for name,arr in d.items()}
    labels = [*names[:8],'N64']+[f'{tag}_{mask.sum()}' for tag,mask in zip(['gt10','le10'],[big,~big]) if mask.any()]
    show(grouped,'gain active quiet D G1 P0/D M0/D Zgate/D Pgate/D Mgate/D Cgate/D Agate/D Psham/D Pall/D syn/D joint/D'.split(),labels)
    show(grouped,'Zopen Popen ZL ZH PL PH ML MH CL CH AL AH PX'.split(),labels)
    for key in ['P0','Zgate','Pgate','Mgate','syn','joint']:
        estimate(key+'/D',v[key],v['D'])
    print('Individual source, amplification and relative effects, normalized per model')
    show(d,'j gain D G1 P0/D M0/D Zgate/D Pgate/D Mgate/D Cgate/D Psham/D syn/D on/D off/D joint/D'.split(),names)
    for i in [1+2,6,7,0]:
        print('Dose',names[i],'Z natural, P restored: replacement fraction, G1, fraction open on final low')
        for t in [0,.5,.8,.9,.95,.98,.99,.995,1]:
            print(t,*(f'{extra[a+f"{t:.3f}"+b][i].mean():.7f}' for a in 'ZP' for b in ['G','open']))


def iid():
    natural('natural')
    natural('repeat')


def natural(key):
    print(key)
    with np.load(CACHE/f'{key}.npz') as f:
        data = f['data'].sum(1)
        events = f['events']
        fields = list(f['fields'])
        names = f['models']
    print('IID. Exact event counts, argmax accuracy, fraction above calibration 99th percentile, T,U,W losses vs natural labels, choice changes and outlier rate.')
    for j,mask in [('N64',slice(8,None)),('s2',3),('example',0)]:
        print(j)
        s = data[mask].reshape(-1,*data.shape[1:]).mean(0)
        counts = s[:,0].copy()
        s /= counts[:,None]
        s[:,0] = counts
        show(dict(zip(fields,s.T)),fields,events)
    d = data[8:,:,3]/data[8:,:,0]
    for j in range(len(events)):
        estimate('T iid loss '+events[j],d[:,j])
    estimate('T iid loss old-other',d[:,2]-d[:,3])


if __name__ == '__main__':
    for key in sys.argv[1:] or ['effects','growth','histories','controls','veto','iid']:
        globals()[key]()
