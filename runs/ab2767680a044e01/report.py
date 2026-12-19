"""Paired, pointwise seed uncertainty, conditional on the fixed numerical panels."""
from functools import lru_cache

import numpy as np

from experiment import ARMS, COUNT, EXTEND, ROOT, digest
from modes import METHODS

PANEL = 16384


def bootstrap(n):
    draws = np.random.default_rng(1805900).integers(n, size=(20000, n))
    return np.vstack([np.ones(n), [np.bincount(row, minlength=n) for row in draws]])/n


def interval(v):
    if not np.isfinite(v).all():
        return f'{v[0]:.6g}[undefined draws {(~np.isfinite(v[1:])).sum()}]'
    lo, hi = np.quantile(v[1:], [.025, .975])
    return f'{v[0]:.6g}[{lo:.6g},{hi:.6g}]'


def row(label, *columns):
    print(label, *map(interval, columns))


@np.errstate(divide='ignore', invalid='ignore')
def transition(v):
    did, called, hit, wrong, errhit, fixed, repair, lost, damage, keep, agree, errors, matched = v
    return (did/PANEL, called/PANEL, hit/did, hit/called, 2*hit/(did+called),
            errhit/wrong, repair/fixed, damage/lost, keep/(PANEL-did), matched/errors)


@np.errstate(divide='ignore', invalid='ignore')
def alignment(v):
    sign, a, b, c, err = v
    return sign, c/np.sqrt(a*b), err/b, np.sqrt(a/b)


def report(data):
    print('ARC Gaussian second-largest, d16 n10, FP32 AdamW, 432 parameters. '
          '128 starts 1800000..1800127. Torch B1024 prefix +1000, suffix +2000, independent repeat +3000.')
    print('Step 4096. AdamW .9/.999 eps 1e-8 decay .001, lr=.01 min(1,t/16384) max(.01,.01^(2t/2^20)).')
    print('s=(sqrt(vhat)+1e-8)^(-1/2), u=s*m, z=(W_N-W0)/s. H=E J^T(diag p-pp^T)J. '
          'F projects on λ sum(next 64 rates)>=1 in sHs. S=I-F. dX=(N-cutX)/s.')
    print('N normal, Z zero m, cut/rev remove/reverse Fu or Su once. D,C frozen-probability '
          'distillation with inherited/zero m. Only D arms and C use copy targets.')
    print('haar equal rank, cond equal rank+removed and retained u norms, stepF matches ||s*Su||, '
          'energyF matches ||Su||. uniform K trace matched in s coordinates, diagonal, sign scrambled, top rank k.')
    print('Forecast uses initial state only. Sobol 8192 seed 1805000. mean also uses labels '
          'on 32768 Sobol 1805200. Controls PCG64 1804000+i. Choices FP64 iid 2x8192 PCG64 1805100/1.')
    print('Pointwise 95% percentile intervals, bootstrap 20000 paired starts PCG64 1805900. '
          'Fixed panels, other-start controls cyclically paired. Pooled ratios, ties half on 256 R signs.')
    print('No exclusions. Sufficient statistics SHA256', digest(data))
    w = bootstrap(COUNT)

    @lru_cache(maxsize=32)
    def mean(name):
        return (w @ data[name]).T

    def drift(tag, arm):
        d2, z2, dot, w2, n2, retained, sign = mean(f'move {tag} {arm}')
        return d2/z2, dot/z2, dot/np.sqrt(d2*z2), w2/n2, retained, sign

    def changed(t, arm):
        return mean(f'task {t} {arm}')[3]/PANEL

    def sign(a, t='N'):
        return mean('record '+t+' '+a)[0]

    def ef(a, t='4', cut='cutF'):
        return mean('effect '+t+' '+cut+' '+a)[0]

    def f1(method):
        return transition(mean('given 4 cutF '+method))[4]

    def recall(key):
        return transition(mean(key))[2]

    tests = []

    def gate(label, series, a, b=np.inf):
        lo, hi = np.quantile(series[1:], [.025, .975])
        tests.append(a < lo and hi < b)
        print('PASS' if tests[-1] else 'MISS', label, interval(series), 'required', a, b)

    k, uF, u2, ds, uS, zs, df, zf, z2, high = mean('geometry')
    f, s = [drift('64', a) for a in ('cutF', 'cutS')]
    print('\nRegistered endpoints, strict CI limits')
    gate('P1 uF²/u²', uF/u2, .90)
    gate('P1 cos(-Su,Sz)', ds/np.sqrt(uS*zs), .70)
    gate('P1 slow sign N', sign('cutF'), .69)
    for a in ('N', 'cutS', 'haarF', 'other'):
        gate('P1 slow sign gain over '+a, sign('cutF')-sign(a), .12)
    gate('P1 slow sign Z', sign('cutF', 'Z'), .68)
    gate('P1 dS²/dF²', s[0]/f[0], 2.)
    gate('P1 dS.z/z²', s[1], .045, .20)
    gate('P1 (dS-dF).z/z²', s[1]-f[1], .04)
    gate('P2 disagreements cutF +4', changed(4, 'cutF'), .025)
    gate('P2 cutF/cutS +4', changed(4, 'cutF')/changed(4, 'cutS'), 4.)
    gate('P2 cutF/cutS +64', changed(64, 'cutF')/changed(64, 'cutS'), 2.)
    gate('P2 stepF/cutS +4', changed(4, 'stepF')/changed(4, 'cutS'), 2.)
    gate('P2 matched final length F/S +64', mean('shrunk 64 cutF')[0]/mean('shrunk 64 cutS')[0], 2.)
    gate('P2 cutS recall N vs Z', recall('reset 64 cutS'), .55)
    gate('P2 recall advantage cutS vs cutF', recall('reset 64 cutS')-recall('reset 64 cutF'), .25)
    gate('P2 cutF recall N vs fork', recall('natural 64 cutF'), .85)
    gate('P3 fast R sign H +4', ef('H'), .82)
    gate('P3 gain vs inertia', ef('H')-ef('inertia'), .07)
    gate('P3 gain vs uniform', ef('H')-ef('uniform'), .04)
    gate('P3 given cutF H F1 +4', f1('H'), .60)
    gate('P3 F1 gain vs inertia', f1('H')-f1('inertia'), .06)
    gate('P3 slow R sign H +64', ef('H', '64', 'cutS'), .76)
    print('Passed', sum(tests), 'of', len(tests))

    print('\nGeometry at +64. Fraction of dimensions, fast u², fast z², cos(-Fu,Fz), cos(-Su,Sz), λmax ηmax')
    row('H', k, uF/u2, zf/z2, df/np.sqrt(uF*zf), ds/np.sqrt(uS*zs), high)
    for name in ('D-C', 'N-Z'):
        part, whole = mean('copy share '+name)
        row('Fast fraction of squared scaled displacement '+name, part/whole)
    row('D-C vs N-Z R sign cosine relSSE rmsRatio', *alignment(mean('copy effect')))
    print('Largest λmax ηmax over starts', data['geometry'][:, -1].max())
    print('Actual ||N-stepF||/||N-cutS|| at +1 vs frozen target 1, post hoc matched disagreement rates +64')
    row('lengths', np.sqrt(drift('1','stepF')[3]/drift('1','cutS')[3]),
        mean('shrunk 64 cutF')[0]/PANEL, mean('shrunk 64 cutS')[0]/PANEL)
    print('\nRecord at +64. Raw directions -s times retained u, N=all, cutF=slow, cutS=fast. '
          'R sign physical cosine relSSE rmsRatio. copy=frozen H + decay, slow=-s*Su sum(η), '
          'signal=copy + constant Su forcing, mean=copy + labeled forcing. D and repeatN are actual runs.')
    for key in data:
        if key.startswith('record '):
            row(key, *alignment(mean(key)))
    print('\nCausal movement relative to N-start. d²/z² d.z/z² cos(d,z) '
          'Euclidean squared ratio retained-R-sign-vs-N effect-R-sign-vs-N. r=independent suffix.')
    for t in ('1', '4', '16', '64', '256', 'r4', 'r64'):
        arms = ARMS[1:15] if t in ('4', '64') else (('Z', 'cutF', 'cutS') if t.startswith('r') else EXTEND[1:])
        for a in arms:
            row(t+' '+a, *drift(t, a))
        h, z, dot, d, e = mean('interaction '+t)
        row(t+' ||dF+dS-dZ||²/||dZ||² and cos(dF,dS)', h/z, dot/np.sqrt(d*e))
        if not t.startswith('r'):
            for a in 'FS':
                row(t+' reverse '+a+' vs twice cut (sign cosine relSSE rmsRatio)', *alignment(mean('reverse '+t+' '+a)))

    print('\nTask at fixed steps. Accuracy, CE, KL(N||arm), disagree N, arm fixes N, arm damages N, '
          'accuracy minus N, CE minus N. Fix and damage use all examples as denominator.')
    for t in (1, 4, 16, 64, 256):
        ref = mean(f'task {t} N')
        for a in ARMS if t in (4, 64) else EXTEND:
            acc, ce, kl, ch, bad, good = mean(f'task {t} {a}')
            row(str(t)+' '+a, acc, ce, kl, ch/PANEL, good/PANEL, bad/PANEL, acc-ref[0], ce-ref[1])

    print('\nEffect forecasts N-cut. R sign physical cosine relSSE rmsRatio. '
          'other=next start, D=actual copy contrast. r repeats independent suffix.')
    for t in ('1','2','4','8','16','32','64','r4','r64'):
        for a in ('cutF', 'cutS'):
            for method in ((*METHODS, 'other', 'D') if t in ('4','16','64') else ('H',)):
                key = f'effect {t} {a} {method}'
                row(key, *alignment(mean(key)))

    print('\nExact transitions. Columns actualRate calledRate recall precision F1 wrongNewRecall '
          'fixRecall damageRecall unchangedPreserved targetErrorsMatched.')
    print('natural=fork to N, reset=Z to N (D-C added to actual Z), repeat=Z to N on second stream. '
          'given=actual cut plus predicted effect, Length rescales to actual norm. '
          'joint=neither endpoint supplied, must match ordered pair. D and repeat measured.')
    for key in data:
        cols = key.split()
        if cols[0] in ('natural', 'reset', 'repeat', 'given', 'joint') and cols[1] in ('4','64','256'):
            row(key, *transition(mean(key)))
    print('\nUsing actual endpoints, project (N-base)/s on F or S at fork, then add to base. '
          'Sham uses same rank, fraction of squared length and angle. PCG64 1805300+i.')
    print('Fast energy fraction, exact new N answer F1 for F S shamF shamS.')
    for t in (4, 64, 256):
        for base in ('fork', 'Z', 'cutF', 'cutS'):
            tag = f'{t} {base}'
            part, whole = mean('point '+tag)
            row(tag, part/whole, *(transition(mean('project '+tag+' '+key))[4]
                                   for key in ('F', 'S', 'shamF', 'shamS')))
    print('\nPer-start denominators and heterogeneity')
    for t in ('4','64','256'):
        f = data[f'task {t} cutF'][:, 3]
        s = data[f'task {t} cutS'][:, 3]
        F = data[f'move {t} cutF'][:, 0]
        S = data[f'move {t} cutS'][:, 0]
        print(t, 'S larger weight energy, F more choices, both, counts F/S, zero-change starts F/S',
              (S>F).sum(), (f>s).sum(), ((S>F)&(f>s)).sum(), int(f.sum()), int(s.sum()), (f==0).sum(), (s==0).sum())
    columns = {'geometry': 'rankFractionF uF2 u2 sDot uS2 zS2 fDot zF2 z2 etaLambdaMax'}
    for a in ('cutF','cutS','N','haarF','other'):
        columns['record N '+a] = 'sign'
    columns['record Z cutF'] = 'sign'
    for a in ('cutF','cutS'):
        columns['move 64 '+a] = 'effect2 total2 dot'
        columns['shrunk 64 '+a] = 'changed'
        columns['reset 64 '+a] = 'actual called hits'
    for key in ('task 4 cutF', 'task 4 cutS', 'task 4 stepF', 'task 64 cutF', 'task 64 cutS'):
        columns[key] = 'accuracy CE KL changed damage fix'
    columns['natural 64 cutF'] = 'actual called hits'
    for method in ('H','inertia','uniform'):
        columns['effect 4 cutF '+method] = 'sign'
    columns['effect 64 cutS H'] = 'sign'
    for method in ('H','inertia'):
        columns['given 4 cutF '+method] = 'actual called hits'
    header = ['seed']
    rows = [np.arange(1800000, 1800000+COUNT)[:, None]]
    for key, fields in columns.items():
        header.extend(key.replace(' ', '.')+'.'+a for a in fields.split())
        rows.append(data[key][:, :len(fields.split())])
    np.savetxt(ROOT/'seeds.tsv', np.hstack(rows), fmt='%.17g', delimiter='\t',
               header='\t'.join(header), comments='')
