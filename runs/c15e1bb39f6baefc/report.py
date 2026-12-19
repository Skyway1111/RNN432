"""Registered contrasts, controls and timing. One paired sampling unit per seed."""
from pathlib import Path
import sys

import numpy as np

from core import FIRST, KEY, LAST, ROOT, WIDTH, arms, setup, times


def load(folder, n, offset=0):
    with np.load(folder/f'scores{n}_{offset}.npz') as data:
        return dict(data)


def at(data, t):
    return {k[len(str(t))+1:]: v for k, v in data.items() if k.startswith(f'{t}.')}


def summary(name, x, op='', threshold=0, primary=False):
    lo, hi = np.quantile(x[draws].mean(1), [.025, .975])
    verdict = ''
    if op:
        good = (lo if primary else x.mean()) > threshold if op == '>' else (hi if primary else x.mean()) < threshold
        verdict = f' {op}{threshold:g} '+('PASS' if good else 'MISS')
    print(f'{name:42} {x.mean(): .6f} [{lo: .6f},{hi: .6f}] pos={(x>0).sum():2}'+verdict)


def primary(data, offset):
    print('PRIMARY panel offset', offset, 'paired seed mean [pointwise 95%] count above zero, pass by interval')
    def test(label, x, threshold, op='>'):
        summary(label, x, op, threshold, True)
    a = at(data[10], 512)
    if not offset:
        test('P1 NZ sign', a['eNZ'], .90)
        test('P1 NZ-NC sign', a['eNZ']-a['eNC'], .015)
        test('P1 NZ sign n10-n3', a['eNZ']-at(data[3], 512)['eNZ'], .10)
    test('P1 NZ choice', a['sameNZ'], .75)
    test('P1 NZ-NC choice', a['sameNZ']-a['sameNC'], .04)
    for n, rows in data.items():
        b = at(rows, LAST[n])
        test(f'P2 n{n} Z own-native', b['Z.aZ']-b['Z.aN'], .10)
        test(f'P2 n{n} q N', b['N.q'], .20)
        test(f'P2 n{n} q Z', b['Z.q'], -.10, '<')
        test(f'P2 n{n} q C-Z', b['C.q']-b['Z.q'], .05)
        if n==10:
            test('P3 g Z-H', b['Z.g']-b['H.g'], .025)
            test('P3 accuracy own-rival DID', b['Z.aZ']-b['Z.aH']+b['H.aH']-b['H.aZ'], .01)
            summary('P3 g raw Z-H', b['Z.g.raw']-b['H.g.raw'])
            summary('P3 g strict Z exceeds H (+)', b['Z.g.plus']-b['H.g.plus'])
            summary('P3 g strict H exceeds Z (-)', b['H.g.minus']-b['Z.g.minus'])
            summary('P3 losses rival-own DID', b['Z.ceH']-b['Z.ceZ']+b['H.ceZ']-b['H.ceH'])
            summary('P3 g normalized Z-H', b['Z.g.norm']-b['H.g.norm'])


def table(n, rows):
    def values(a, fields):
        return ' '.join(f'{a[k].mean(): .5f}' if k in a else '       .' for k in fields)
    print('n', n, 'trajectory: means across starts, dot unavailable')
    for text in ('eNZ eNC eNJ eND eZD eZH sameNZ sameNC sameNJ sameND sameZD sameZH errNZ errNC errNJ errND sameF',
                 'N.aN N.aZ Z.aN Z.aZ Z.aC C.aN C.aC N.q Z.q C.q H.q Z.g H.g U.aN B.aN U.q B.q',
                 'eN eZ eZ.init eZ.other eZ.wrong dc dc.init dc.other dc.repeat dc.cosine dc.rel dc.q4 dc.in dc.recur dc.out',
                 'N.p.F N.p.loo N.p.init N.p.teacher Z.p.F Z.p.loo Z.p.init Z.p.teacher N.q.F N.q.loo Z.q.F Z.q.loo Z.p.repeat'):
        print('step', text)
        for t in times(n):
            print(f'{t:5}', values(at(rows, t), text.split()))
    print('I denotes initialization, f denotes forecast, a=accuracy by target, first/third=chosen rank frequency')
    fields = 'aN aZ aC aH first third ceN ceZ ceC ceH p tie ptie'
    print('step arm', fields)
    for t in [0, *KEY, LAST[n]]:
        for k in (['I'] if not t else [*arms(n), 'J','D','U','B','fN','fZ']):
            a = rows if not t else at(rows, t)
            if k+'.aN' in a:
                print(f'{t:5} {k:3}', values(a, [k+'.'+f for f in fields.split()]))
    print('quartets +native/-Z for q, +Z/-H for g. plus/minus strict all four pair, allplus/allminus strict full decision')
    print('step arm test sign raw normalized ties plus minus allplus allminus')
    for t in (*KEY, LAST[n]):
        a = at(rows, t)
        for k in [*arms(n), 'J','D','U','B','fN','fZ']:
            for q in ('q','g'):
                key = k+'.'+q
                if key in a:
                    print(f'{t:5} {k:3} {q}', values(a, [key+s for s in ('','.raw','.norm','.zero','.plus','.minus','.allplus','.allminus')]))


def first(ts, predicate):
    """First of two consecutive successes, or infinity on censoring."""
    z = np.stack([predicate(t) for t in ts])
    return np.min(np.where(z[:-1] & z[1:], np.asarray(ts[:-1])[:, None], np.inf), axis=0)


def timing(n, rows):
    grid, end = [0, *times(n)], LAST[n]
    a = {t: at(rows, t) for t in grid[1:]}
    a[0] = {arm+k[1:]: v for k,v in rows.items() if k.startswith('I.') for arm in ('N','Z','fZ')}
    a[0]['sameNZ'] = np.ones_like(a[0]['N.q'])
    def hit(label, fn, subset=grid):
        onset = first(subset, fn)
        observed = onset[np.isfinite(onset)]
        print(label, 'reached', len(observed), '/', len(onset),
              'median if reached', np.median(observed) if len(observed) else 'NA',
              'timeline', *(f'{int(t)}={int((onset==t).sum())}' for t in np.unique(observed)))
        return onset
    print('TIMING n', n, 'first of two consecutive, censored = infinity')
    lo = hit('NZ agreement <.55 after 512', lambda t: a[t]['sameNZ']<.55, [t for t in grid if t>512])
    qneg = hit('Z q<−.10', lambda t: a[t]['Z.q']<-.1)
    own = hit('Z own-native >.10', lambda t: a[t]['Z.aZ']-a[t]['Z.aN']>.1)
    up = hit('U q>0 after switch', lambda t: a[t]['U.q']>0, [t for t in grid if t>end-4096])
    hit('N q>.20', lambda t: a[t]['N.q']>.2)
    pred = hit('fZ q<−.10', lambda t: a[t]['fZ.q']<-.1)
    # One extra step after the horizon as an explicit penalty for censoring.
    obs = np.minimum(qneg, end+1024)
    fc = np.minimum(pred, end+1024)
    loo = np.median([np.delete(obs, j) for j in range(len(obs))], axis=1)
    summary('q onset forecast absolute error', abs(fc-obs))
    summary('q onset LOO median absolute error', abs(loo-obs))
    e, b = a[512], a[end]
    if n == 10:
        summary('NZ choices >.75 then <.55 by 4096', (e['sameNZ']>.75) & (lo<=4096), '>', .70)
        summary('Z native accuracy 512', e['Z.aN'], '>', .15)
        summary('Z own-native 8192', a[8192]['Z.aZ']-a[8192]['Z.aN'], '>', .10)
        summary('Z own-native >.10 onset by 8192', own<=8192)
        summary('NZ high then two lows confirmed by 4096', (e['sameNZ']>.75) & (lo<4096))
        summary('ND-NZ absolute mean gap bound (signed)', e['sameND']-e['sameNZ'])
        print('ND-NZ |mean| <.06', abs(np.mean(e['sameND']-e['sameNZ']))<.06)
        print('POST HOC at 1536, largest observed mean Z own-native gap')
        peak = a[1536]
        for k in 'NZCHJ':
            summary(k+' first rank at 1536', peak[k+'.first'])
            summary(k+' Z-native at 1536', peak[k+'.aZ']-peak[k+'.aN'])
        peak_gap = peak['Z.aZ']-peak['Z.aN']
        last_gap = b['Z.aZ']-b['Z.aN']
        summary('Z own-native 1536 minus L', peak_gap-last_gap)
        summary('Z own-native >.10 at 1536 then <=.10', (peak_gap>.10)&(last_gap<=.10))
        summary('Z q shifts between 1536 and L', b['Z.q']-peak['Z.q'])
    else:
        summary('NZ agreement 512', e['sameNZ'], '<', .65)
        early = hit('NZ agreement <.65', lambda t: a[t]['sameNZ']<.65)
        summary('NZ agreement <.65 by 512', early<=512)
        summary('ND agreement 512', e['sameND'], '<', .60)
        summary('Z q<−.10 by 2048', qneg<=2048, '>', .60)
        summary('Z q<−.10 confirmed twice by 2048', qneg<2048)
        print('POST HOC matched wrong rank shuffle at 4096')
        summary('Z minus J, q', a[4096]['Z.q']-a[4096]['J.q'])
        summary('Z minus J, all four Z choices', a[4096]['Z.q.allminus']-a[4096]['J.q.allminus'])
        summary('Z minus J, Z accuracy', a[4096]['Z.aZ']-a[4096]['J.aZ'])
    summary('NZ sign at L', b['eNZ'], '<', .80)
    summary('NZ-NJ agreement 512', e['sameNZ']-e['sameNJ'], '>', 0)
    summary('NZ-NC agreement 512', e['sameNZ']-e['sameNC'])
    summary('NZ minus repeat ZD agreement 512', e['sameNZ']-e['sameZD'])
    summary('NZ-NC same on N mistakes 512', e['errNZ']-e['errNC'])
    for c in 'BZ':
        summary(f'U-{c} native accuracy L', b['U.aN']-b[c+'.aN'], '>', .12)
        summary(f'U-{c} q L', b['U.q']-b[c+'.q'], '>', .20)
    summary('U exceeds halfway Z to N, accuracy', b['U.aN']-(b['N.aN']+b['Z.aN'])/2, '>', 0)
    print('fraction of mean gap closed', (b['U.aN']-b['Z.aN']).mean()/(b['N.aN']-b['Z.aN']).mean())
    summary('U positive q twice by L', np.isfinite(up), '>', .70)
    for k in 'NZ':
        summary(k+' q raw L', b[k+'.q.raw'])
        summary(k+' accuracy on own target L', b[k+'.a'+k])
        summary(k+' strict quartet own choice L', b[k+'.q.all'+('plus' if k=='N' else 'minus')])
    summary('Z accuracy minus rank-only L', b['Z.aZ']-.5)
    for part in ('in','recur','out'):
        summary('NZ early signs '+part, e['eNZ.'+part])
    print('per seed: id, eNZ512 sameNZ512 errNZ512 dc4096 dcL Z.aN512 Z.aZ512 Z.aNend Z.aZend N.aNend N.qend Z.qend C.qend U.aNend B.aNend U.qend',
          'Z.gend H.gend' if n==10 else '', 'qneg pred up')
    for j in range(len(obs)):
        row = [e[k][j] for k in ('eNZ','sameNZ','errNZ')] + [a[4096]['dc'][j],b['dc'][j],e['Z.aN'][j],e['Z.aZ'][j]]
        row.extend(b[k][j] for k in 'Z.aN Z.aZ N.aN N.q Z.q C.q U.aN B.aN U.q Z.g H.g'.split() if k in b)
        print(FIRST+j, *(f'{v:.5f}' for v in row), *(f'{v[j]:.0f}' for v in (qneg,pred,up)))


def forecasts(n, rows):
    print('FORECAST n', n, 'sign hit, zeros half. LOO intervals condition on other-start controls.')
    for t, level in zip((*KEY, LAST[n]), (.72,.55,.52)):
        a = at(rows, t)
        print('step', t)
        summary('Z-N edge sign', a['dc'], '>', level)
        for control in ('init','other'):
            summary('edge sign minus '+control, a['dc']-a['dc.'+control], '>' if t==4096 else '', .025)
        if t==4096:
            summary('Z cumulative sign', a['eZ'], '>', .75 if n==3 else .65)
        for k in 'NZ':
            summary(k+' same choice', a[k+'.pred.c'])
            summary(k+' same choice on own errors', a[k+'.pred.err'])
        for key in ('p','q'):
            def values(ctrl):
                return (a['N.'+key+'.'+ctrl]+a['Z.'+key+'.'+ctrl])/2
            f = values('F')
            summary(key+' average hit', f)
            for ctrl in ('loo','init','flip','teacher'):
                op, level = ('',0)
                if key=='p':
                    if ctrl=='loo':
                        op, level = ('<',.05) if t==LAST[n] else ('>', .06 if t==512 else .015)
                    if ctrl=='init' and t==512:
                        op, level = '>', .05
                summary(key+' minus '+ctrl, f-values(ctrl), op, level)
            if key=='p' and t==LAST[n]:
                print('absolute gap check |p mean gain vs LOO| <.05',
                      'PASS' if abs((f-values('loo')).mean())<.05 else 'MISS')
            print('exploratory same-input specificity; flag = strict split by teacher')
            summary(key+' sign gain vs permuted starts', values('pair'))
            base, flag, match, other = (a[key+'.'+k] for k in ('base','flag','match','mismatch'))
            print(key, 'split observed, flagged, seeds with flags', base.mean(), flag.mean(), (flag>0).sum())
            if flag.sum():
                delta = match-other
                numer = delta[draws].sum(1)
                denom = flag[draws].sum(1)
                limits = np.quantile(numer[denom>0]/denom[denom>0], [.025,.975])
                print(key, 'pooled precision, other-seed precision, gain, conditional 95%, undefined draws',
                      match.sum()/flag.sum(), other.sum()/flag.sum(), delta.sum()/flag.sum(),
                      limits, (denom==0).sum())


if __name__ == '__main__':
    setup()
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    data = {n: load(folder, n) for n in WIDTH}
    count = len(data[3]['512.eNZ'])
    draws = np.random.default_rng(929400).integers(count, size=(20000, count))
    print('Seeds', FIRST, 'through', FIRST+count-1, 'PCG64 929400 seed resamples', len(draws))
    primary(data, 0)
    primary({n: load(folder, n, 20) for n in WIDTH}, 20)
    print('SECONDARY point thresholds. All intervals conditional on evaluation designs.')
    for n, rows in data.items():
        table(n, rows)
        timing(n, rows)
        forecasts(n, rows)
