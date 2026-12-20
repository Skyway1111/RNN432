"""Paired inference by start. Confidence bands over the pre-registered predictions only."""
import sys
import numpy as np

from cases import HERE, GROUPS, rng
from learn import ARMS
from score import META, METRICS, NAMES


def load(kind, groups):
    data = []
    for g in groups:
        with np.load(HERE/f'{kind}_{g}.npz') as z:
            data.append(dict(z))
    return {k: np.concatenate([a[k] for a in data]) for k in data[0]}


class Panel:
    def __init__(self, data, rep):
        self.values = data['metrics'][:, rep]
        self.bins = data['bins'][:, rep]
        self.ranks = data['ranks'][:, rep]
        self.meta = dict(zip(META, data['meta'][:, rep].T))
        self.ids = data['ids']
        self.q, self.i, self.j = (self.meta[k] for k in 'qij')
        self.G = self.meta['G']
        self.n = len(self.q)
        np.testing.assert_array_equal(self.bins.sum(2), self.values[:, :, METRICS.index('I')])
        np.testing.assert_array_equal(self.ranks.sum(1), self.i)
        masks = np.unpackbits(data['joint'][:, rep], axis=-1).astype(bool)
        gains = ~masks[:, 0] & masks[:, -1]
        np.testing.assert_array_equal(gains.sum(1), self.G)
        for name, m in zip(('W', 'P', 'rank', 'tied', 'U', 'F'), masks.swapaxes(0, 1)):
            np.testing.assert_array_equal(self.val(name, 'Y'), m.sum(1))
            np.testing.assert_array_equal(self.val(name, 'Ghit'), (gains & m).sum(1))
        for name in NAMES:
            np.testing.assert_array_equal(self.val(name, 'gain')-self.val(name, 'loss'),
                                          self.val(name, 'Y')-self.val('W', 'Y'))
            np.testing.assert_array_equal(self.val(name, 'Iplus')-self.val(name, 'Iminus'),
                                          self.val(name, 'I')-self.val('W', 'I'))

    def val(self, arm, key):
        return self.values[:, NAMES.index(arm), METRICS.index(key)]

    def diff(self, arm, other, key):
        return self.val(arm, key)-self.val(other, key), dict(Y=self.q, I=self.i, J=self.j)[key]

    def byrank(self, arm, k):
        return self.bins[:, NAMES.index(arm), k-1], self.ranks[:, k-1]

    def describe(self, arms, diagnostic=False):
        v = self.val
        r = lambda a, b: np.sum(a)/np.sum(b) if np.sum(b) else np.nan
        print('seeds', self.ids[0], '..', self.ids[-1], 'starts', self.n,
              'totals q/i/j/G', *(int(np.sum(k)) for k in (self.q, self.i, self.j, self.G)))
        print('arm             Y         I         J     last1     iidJ    last3+       Y+        Y-        I+        I-      WWsw     G hit')
        for a in arms:
            values = [r(v(a, k), b) for k,b in zip('YIJ', (self.q, self.i, self.j))]
            values += [r(*self.byrank(a, k)) for k in (1, 2)]
            values += [r(self.bins[:, NAMES.index(a), 2:], self.ranks[:, 2:])]
            values += [r(v(a, k), self.q) for k in ('gain', 'loss')]
            values += [r(v(a, k), self.i) for k in ('Iplus', 'Iminus', 'wrongwrong')]
            values += [r(v(a, 'Ghit'), self.G)]
            print(f'{a:10}', *(f'{m:9.6f}' for m in values))
        print('G raw counts [G, simple necessary, margin+order support, uncertain, U, locked, P, P certified stable, P numerically same D]')
        print(*(int(a.sum()) for a in (self.G, self.meta['simpleG'], self.meta['supportG'],
              self.meta['Gunknown'], v('U', 'Ghit'), v('locked', 'Ghit'), v('P', 'Ghit'),
              v('P', 'stableG'), v('P', 'fixedG'))))
        print('max numerical guard of any score and drive, max D error for U or locked',
              *(self.meta[k].max() for k in ('maxError', 'driveError', 'protectedDelta')))
        if not diagnostic:
            return
        print('arm           bothH    bothL   fourPair  wrongLast  lastcall      tieI   anyTieQ     sameD')
        for a in arms:
            vals = [r(v(a, k), self.q) for k in ('high','low','Ypair')]
            vals += [r(v(a, k), self.i) for k in ('wrongLast','nLast','tie')]
            vals += [r(v(a,k), self.q) for k in ('Ytie','sameD')]
            print(f'{a:10}', *(f'{m:9.6f}' for m in vals))
        print('actual preactivation RMS in warm iid recurrent-drive units, RMS of order-opposed piece, fraction within d=1 if common')
        for a in arms:
            if a in ('drop','readout','M','F','W','iidR'):
                continue
            vals = [np.sqrt(v(a,k).mean()) for k in ('doseQ','doseI','doseDiff')]
            box = r(v(a,'boxQ'), self.q) if a not in ('tied','single','tiedDiff') else np.nan
            print(f'{a:10}', *(f'{m:9.6f}' for m in (*vals,box)))
        print('rank distribution', self.ranks.sum(0))
        for a in ('W','P','U','rank','phase','single','tied','iidR','readout','F'):
            if a in arms:
                print(f'{a:10}', (self.bins[:, NAMES.index(a)].sum(0)/self.ranks.sum(0)).round(6))
        for a in ('P','tied','single','rank'):
            dy = self.diff(a,'W','Y')[0]
            di = self.diff(a,'W','I')[0]
            dj = self.diff(a,'W','J')[0]
            print('positive starts', a, 'Y,I,J,both,all', *((x>0).sum() for x in (dy,di,dj)),
                  ((dy>0)&(di>0)).sum(), ((dy>0)&(di>0)&(dj>0)).sum(),
                  'Y,I 10/50/90%', np.quantile(np.c_[dy/self.q,di/self.i], [.1,.5,.9], axis=0).round(5))


def boot(groups, seed):
    g = rng(seed, 91)
    sizes = [GROUPS[k][1]-GROUPS[k][0] for k in groups]
    return np.concatenate([g.multinomial(n, np.full(n, 1/n), 20000) for n in sizes], 1).astype(float)


def estimates(rows, weights):
    num, den = np.array(rows).transpose(1,2,0)
    assert np.all(den.sum(0)>0)
    return num.sum(0)/den.sum(0), (weights@num)/(weights@den)


def predictions(a, c, weights, other):
    specs = [
        ('universal support / G', (a.meta['supportG'], a.G), '<', .25),
        ('U / G', (a.val('U','Ghit'), a.G), '<', .10),
        ('P-W Y', a.diff('P','W','Y'), '>', .025),
        ('P-W I', a.diff('P','W','I'), '>', .002),
        ('P-W J', a.diff('P','W','J'), '>', -.005),
        ('P-constant Y', a.diff('P','constant','Y'), '>', .01),
        ('P-fraction Y', a.diff('P','fraction','Y'), '>', .01),
        ('P-sign Y', a.diff('P','sign','Y'), '>', .02),
        ('P / G', (a.val('P','Ghit'), a.G), '>', .08),
        ('P / G', (a.val('P','Ghit'), a.G), '<', .30),
        ('P lost / W', (a.val('P','loss'), a.val('W','Y')), '<', .15),
        ('P-phase Y', a.diff('P','phase','Y'), '>', .005),
        ('P-readout Y', a.diff('P','readout','Y'), '>', 0.),
        ('tied-W Y', a.diff('tied','W','Y'), '>', 0.),
        ('tied-W I', a.diff('tied','W','I'), '>', 0.),
        ('C P-W Y', c.diff('P','W','Y'), '>', 0.),
        ('C P-W I', c.diff('P','W','I'), '>', 0.)]
    t, b = estimates([r[1] for r in specs[:-2]], weights)
    u, d = estimates([r[1] for r in specs[-2:]], other)
    theta, dist = np.r_[t,u], np.c_[b,d]
    se = dist.std(0, ddof=1)
    live = np.ptp(dist, axis=0)>0
    k = np.quantile(abs((dist[:, live]-theta[live])/se[live]).max(1), .95)
    print('paired 95% simultaneous max-absolute-standardized bands, 20000 stratified start bootstraps, multiplier', k)
    verdicts = []
    for (name, _, direction, goal), mean, sd, ok in zip(specs, theta, se, live):
        l,h = mean-k*sd, mean+k*sd
        sign = 1 if direction=='>' else -1
        marks = np.array([l-goal,h-goal])*sign
        v = 'unresolved' if not ok or marks.min()<=0<=marks.max() else ('pass' if marks.min()>0 else 'refuted')
        print(f'{name:24} {direction}{goal: .4f}  {mean: .7f} [{l: .7f}, {h: .7f}] {v}')
        verdicts.append(v)
    print('tally', {k:verdicts.count(k) for k in ('pass','refuted','unresolved')})
    return theta


def more(a, weights):
    rows = {}
    v = a.val
    if a.G.sum():
        for arm in ('U','locked','P','tied','rank','readout','single'):
            rows[f'{arm} recovered G'] = v(arm,'Ghit'), a.G
        for k in ('simpleG','supportG'):
            rows[k] = a.meta[k], a.G
        for k in ('stableG', 'fixedG'):
            rows[f'{k} P'] = v('P',k), a.G
        rows['P net / F net'] = v('P','Y')-v('W','Y'),v('F','Y')-v('W','Y')
    for arm in ('P','U','locked','mean','rank','MS','phase','fraction','constant','readout',
                'single','tied','iidR','tiedMean','tiedDiff','tiedBox','singleMean','perm','drop'):
        for key in 'YIJ':
            rows[f'{arm}-W {key}'] = a.diff(arm, 'W', key)
    for arm, other in [('P','phase'),('P','rank'),('P','mean'),('P','tied'),('P','perm'),
                       ('tied','iidR'),('tied','single'),('tied','readout'),('tiedMean','singleMean')]:
        for key in 'YIJ':
            rows[f'{arm}-{other} {key}'] = a.diff(arm,other,key)
    for k in 'YIJ':
        whole, den = a.diff('tied','W',k)
        mean, _ = a.diff('tiedMean','W',k)
        opposed, _ = a.diff('tiedDiff','W',k)
        rows[f'tied common Shapley {k}'] = (mean+whole-opposed)/2, den
        rows[f'tied opposed Shapley {k}'] = (opposed+whole-mean)/2, den
    for name in ('P','tied','rank','U'):
        for rank in (1,2,3):
            m, den = a.byrank(name,rank)
            rows[f'{name}-W last rank {rank}'] = m-a.byrank('W',rank)[0], den
    for k in ('P','tied'):
        rows[f'{k} lost / W'] = v(k,'loss'), v('W','Y')
    rows['mean-square tied drive share common'] = v('tiedMean','doseQ'), v('tied','doseQ')
    theta, dist = estimates(list(rows.values()), weights)
    print('Exploratory paired estimates and pointwise 95% intervals')
    for name, value, (l,h) in zip(rows, theta, np.quantile(dist, [.025,.975], axis=0).T):
        print(f'{name:32} {value: .7f} [{l: .7f}, {h: .7f}]')


def validation(groups):
    z = load('fit', groups)
    print('validation choices. arm, checkpoints 64/144/256 (including zero-dose fallback at 256), dose 0/.5/1')
    for name, v in zip(ARMS, z['valid'].transpose(1,0,2)):
        print(f'{name:10}',*((v[:,0]==s).sum() for s in (64,144,256)),
              'dose',*((v[:,1]==d).sum() for d in (0.,.5,1.)))
    print('temperature .2 training RMS winner gap quantiles', np.quantile(z['tau'], [0,.1,.5,.9,1]))


def report(groups):
    data = load('test', groups)
    print('cohort',groups,'subset distinct pairs',np.unique(data['pairs'],return_counts=True))
    print('exact full rank witness count by panel', data['span'].sum(0))
    validation(groups)
    arm = [a for a in NAMES if not (groups in ('C','S') and a == 'M' or groups == 'C' and a == 'F')]
    for rep in (0,1):
        print('cohort', groups, 'rep', rep)
        Panel(data,rep).describe(arm, diagnostic=rep==0 and groups in ('AB','S'))


def confirm():
    primary, independent = load('test','AB'), load('test','C')
    x, c = boot('AB',5509000), boot('C',5509001)
    for rep in (0,1):
        print('registered panel',rep)
        a = Panel(primary,rep)
        predictions(a, Panel(independent,rep), x, c)
        if rep == 0:
            more(a,x)
    more(Panel(load('test','S'),0),boot('S',5509002))


if __name__ == '__main__':
    for group in sys.argv[1:] or ('A','B','C','S','AB','confirm'):
        if group == 'confirm':
            confirm()
        else:
            report(group)
