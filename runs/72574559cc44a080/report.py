"""Read the start tables and print preregistered familywise and supplementary comparisons."""
import sys
import numpy as np
from panel import HERE, BASE, rng

GROUPS = {'A': slice(0, 176), 'B': slice(176, 304)}
ARMS = 'CQUXJPGVR'


def load(name):
    with np.load(HERE/f'{name}.npz') as z:
        if 'keys' in z:
            assert np.array_equal(z['seeds'], np.r_[2160016:2160192, 2322000:2322128])
            return dict(zip(z['keys'], z['data'].T))
        return dict(z)


def means(n, r):
    count = r.multinomial(n, np.full(n, 1/n), 20000)
    return np.vstack((np.full(n, 1/n), count/n))


def primary(z, w):
    score = {}
    def add(key, val, sign, target, denom=None):
        x = w@val
        score[key] = (x if denom is None else x/(w@denom), sign, target)
    g = z['WF.gain']
    add('P1 sign', z['W.pos'], '>', .85)
    add('P1 joint', z['W.Y'], '<', .25)
    add('P1 gain', g, '>', .30)
    for age, threshold in [('WF', .5), ('MF', .25)]:
        for q in BASE:
            add('P2 '+age+q, z[age+'.'+q+'.part'], '<', threshold, z[age+'.gain'])
    add('P3 starts', (g > 0) & (2*z['WF.C.part'] < g), '>', .6)
    add('P4 X-C', z['WF.X.part']-z['WF.C.part'], '>', .15, g)
    add('P5 boost', z['W.boost.predicted']-z['W.Y'], '>', .02)
    add('P5 gap', z['W.boost.predicted']-z['W.boost.actual'], '>', .01)
    return score


def family(z, weights):
    scores = {}
    for k, group in GROUPS.items():
        values = primary({name: v[group] for name, v in z.items()}, weights[k])
        scores.update({k+' '+name: val for name, val in values.items()})
    x = np.array([v for v, _, _ in scores.values()])
    assert len(x) == 26
    sd = x[:, 1:].std(1, ddof=1)
    critical = np.quantile(np.max(abs(x[:, 1:]-x[:, :1])/sd[:, None], 0), .95)
    print(f'Joint 95% over 26 endpoints, bootstrap max abs standardized deviation {critical:.5f}')
    for (key, (v, sign, t)), width in zip(scores.items(), sd*critical):
        lo, hi = v[0]-width, v[0]+width
        diff = np.array([lo-t, hi-t])*(1 if sign == '>' else -1)
        result = 'pass' if min(diff) > 0 else 'fail' if max(diff) < 0 else 'unresolved'
        print(f'{key:<14} {sign}{t:.2f} {v[0]: .6f} [{lo: .6f}, {hi: .6f}] {result}')
    target = [.9178, .1766, .6467, .291, .410, .349, -.084, -.174, -.300]
    measured = [x[0, 0], x[1, 0], x[1, 0]+x[2, 0], *x[3:9, 0]]
    dif = np.abs(np.array(target)-measured)
    print('A numeric errors', np.round(dif, 6), 'within .01/.04', (dif < [.01]*3+[.04]*6).all())


def fmt(x):
    return ' '.join(f'{v: .6f}' for v in x)


def interval(w):
    def ci(v, den=None):
        x = w@v
        if den is not None:
            x /= w@den
        lo, hi = np.quantile(x[1:], [.025, .975])
        return f'{x[0]: .5f} [{lo: .5f},{hi: .5f}]'
    return ci


def point(z, w):
    ci = interval(w)
    def row(key, names):
        print(key, fmt([z[key+'.'+k].mean() for k in names.split()]))
    print('mean min-mass, effective n', fmt([z['mass'].mean(), z['effective'].mean()]))
    for keys in ['pos rawpos noSpan faux tiny pair access Y product prodAccess',
                 'bestGate bestJoint posCap half twice meanDQ meanTQ C Q U X J']:
        print(keys)
        for lab in 'EWMF':
            row(lab, keys)
    counts = 'zeros fakeCount extraCount tinyDiff ties'
    print('raw counts', counts, 'max relative error, zero C Q X T mass')
    for lab in 'EWMF':
        pre = lab+'.'
        print(lab, *(int(z[pre+k].sum()) for k in counts.split()), f'{max(z[pre+"rawError"]):.2g}',
              *(f'{z[pre+"zero"+k].mean():.3g}' for k in 'CQXT'))
    for age in ('WF', 'MF'):
        pre = age+'.'
        g = z[pre+'gain']
        print(age, 'delta Y', ci(g), 'positive starts', sum(g > 0), 'new / lost', fmt(
            [z[pre+k].mean() for k in ['fixOnly', 'breakOnly']]))
        print('share signed support', ci(z[pre+'support'], g), 'pair vs access', ci(z[pre+'pairPart'], g))
        print('four-hit product, pair-access product / joint gain',
              *(ci(z['F.'+k]-z[age[0]+'.'+k], g) for k in ['product', 'prodAccess']))
        print('scale, D part, D share [pointwise 95%], D-first D-last change, own below half, below in both panels')
        for q in ARMS:
            p = pre+q+'.'
            v = z[p+'part']
            below = (g > 0) & (2*v < g)
            bg = z['r.'+pre+'gain']
            repeat = (bg > 0) & (2*z['r.'+p+'part'] < bg)
            print(q, f'{v.mean(): .6f}', ci(v, g),
                  fmt([(z[p+'y10']-z[age[0]+'.Y']).mean(), (z['F.Y']-z[p+'y01']).mean()]),
                  sum(below), sum(below & repeat), 'flip', sum(below != repeat))
        print('scale, D share across pairings: fresh H,L / independent [95%] / same,opposite d-t quantiles')
        for q in 'CQUXJ':
            p = pre+q+'.'
            print(q, f"{z[p+'redraw'].mean()/z[pre+'redrawGain'].mean(): .5f}", ci(z[p+'indep'], g),
                  fmt([z[p+k].mean()/g.mean() for k in ['same', 'opp']]))
        print('D share for C^(1-f) X^f at f=.25,.5,.75',
              fmt([z[pre+f'blend{f}'].mean()/g.mean() for f in (.25, .5, .75)]))
        print('D share with F scale multiplied by .8 .9 .95 1.05 1.1 1.25')
        for q in 'CQUXJ':
            print(q, fmt([z[pre+q+f'.temp{f}'].mean()/g.mean() for f in (.8, .9, .95, 1.05, 1.1, 1.25)]))
        print('five Shapley contributions in probability units: D bias order high rival')
        for q in 'CQUXJ':
            row(pre+q+'.five', 'D bias order high rival')
    print('edit, predicted change | actual change [95%] | disagreement, rescues, losses, D increase rate, mean dD/Q, dose if readout')
    for a in 'WMF':
        y = z[a+'.Y']
        print(a, 'K-only ceiling', ci(z[a+'.bestGate']), 'attaining K actual', ci(z[a+'.oracle']),
              'mismatch, rescued, harmed, receiver fraction moved',
              fmt([z[a+'.'+k].mean() for k in ('mismatch', 'rescued', 'harmed', 'moved')]))
        for key in ['boost', 'damp', 'sham', 'up', 'down', 'perm']:
            p = a+'.'+key+'.'
            print(p, f"{(z[p+'predicted']-y).mean(): .6f}", ci(z[p+'actual']-y),
                  fmt([z[p+k].mean() for k in ['disagree', 'plus', 'minus', 'inc', 'meanDelta', 'dose'] if p+k in z]))


def supplemental(s, t, damage, w):
    from edit import DOSES, NAMES

    ci = interval(w)
    print('Supplementary scale, W→F and M→F D shares, scale W M F')
    for k in ['tight', 'G', 'G3', 'calRMS', 'calMedian', 'iidRMS', 'iidMedian', 'flip10', 'flip50']:
        print(k, *(ci(s[a+'F.'+k], s[a+'F.gain']) for a in 'WM'),
              fmt([s[a+'.scale.'+k].mean() for a in 'WMF']))
    print('gate edit joint, loss vs factual [95%], changed, beyond achievable interval, success beyond K')
    for a in 'WMF':
        p = a+'.'
        print(a, 'Y', ci(s[p+'Y']), 'tight zero mass', s[p+'zeroBound'].mean())
        for key in ['avg', 'perm', 'weighted', 'sat']:
            j = p+key+'.'
            print(key, f"{s[j+'joint'].mean():.6f}", ci(s[p+'Y']-s[j+'joint']),
                  fmt([s[j+k].mean() for k in ('changed', 'outside', 'impossible')]))
        print('avg minus perm and weighted', *(ci(s[p+'avg.joint']-s[p+k+'.joint']) for k in ('perm', 'weighted')))
        print('boost actual, score, both D and T rise', fmt([s[p+k].mean() for k in ('actual', 'score', 'both')]))
        for k in ('D', 'bias', 'order', 'high', 'rival'):
            print('boost '+k, 'part', ci(s[p+'boost.five.'+k]), 'restore delta', ci(s[p+'restore.'+k]-s[p+'actual']))
    print('Fixed readout, smoothed bottleneck. Calibration cosine, normD/norm−T, within-pair binding.')
    print('Held changes [95%], half-difference ±, D-only, T-only, decision changes. Gradients per unit RMS dose.')
    for a in 'WF':
        p = a+'.'
        print(a, 'Y', ci(t[p+'Y']), *(ci(t[p+k]) for k in ['cosine', 'normRatio', 'pairBind']))
        for key in NAMES:
            j = p+key+'.'
            print(key, 'grad D,−T and held dose / calibration', fmt([t[j+k].mean() for k in ['gradD', 'gradT', 'rms']]))
            for dose in DOSES:
                u = j+str(dose)+'.'
                print(dose, ci(t[u+'actual']), fmt([t[u+k].mean() for k in ['odd', 'D', 'T', 'flip']]))
        for k, l in [('margin', 'D'), ('margin', 'lowerT'), ('pureD', 'pureT'), ('margin', 'sham')]:
            print('2% paired', k, 'minus', l, ci(t[p+k+'.0.02.actual']-t[p+l+'.0.02.actual']))
    print('5% damage calibration. Skips, median dose, fit and held losses / baseline success, rescue and net [95%], D-only')
    for a in 'WF':
        p = a+'.'
        print(a, 'baseline', ci(damage[p+'Y']))
        for k in NAMES:
            j = p+k+'.'
            print(k, int(sum(damage[j+'skipped'])), f"{np.median(damage[j+'dose']):.6f}",
                  fmt([damage[j+'fitHarm'].mean()/damage[p+'calibration'].mean(),
                       damage[j+'lost'].mean()/damage[p+'Y'].mean()]),
                  ci(damage[j+'rescued']), ci(damage[j+'delta']), f"{damage[j+'score'].mean():.6f}")
        for k, l in [('margin', 'D'), ('margin', 'lowerT'), ('pureD', 'pureT'), ('margin', 'sham')]:
            print('paired', k, 'minus', l, ci(damage[p+k+'.delta']-damage[p+l+'.delta']))


def report():
    z, repeat = load('main'), load('repeat')
    r = rng(5189000)
    weights = {k: means(len(z['W.Y'][s]), r) for k, s in GROUPS.items()}
    print('Primary (main)')
    family(z, weights)
    print('Repeat (fresh audit within the same starts, same bootstrap counts)')
    family(repeat, weights)
    if 'primary' in sys.argv:
        return
    z.update({'r.'+k: v for k, v in repeat.items()})
    z.update(load('oracle'))
    stress, edits, damage = load('stress'), load('edits'), load('damage')
    for k, s in GROUPS.items():
        print('\nDescriptive, exploratory and pointwise percentile 95%, group', k)
        point({name: v[s] for name, v in z.items()}, weights[k])
        supplemental({name: v[s] for name, v in stress.items()},
                     {name: v[s] for name, v in edits.items()},
                     {name: v[s] for name, v in damage.items()}, weights[k])


if __name__ == '__main__':
    report()
