"""Predeclared start-level tests, with the two numerical panels held fixed."""
import sys

import numpy as np

from archive import load, SEEDS
from arms import interventions, online, RELEASE, SIMPLE
from base import data, OBS, PILOT, R
from score import CRITERIA, EVAL, PANEL, RIVALS
from train import weights


def inner(x, y):
    return np.einsum('ij,ij->i', x, y)


def sq(x):
    return inner(x, x)


def gain(pred, obs):
    err, base = (pred-obs)**2, obs**2
    if err.ndim > 1:
        err, base = map(lambda a: a.sum(1), (err, base))
    return base-err, base


def sign(a, b):
    return .5+.5*np.sign(a)*np.sign(b)


def pick(a, ids):
    return np.take_along_axis(a, ids, axis=1)


def cols(a):
    return ' '.join(f'{x:.7f}' for x in a)


def ratio(a, b):
    return a.sum()/b.sum() if b.sum() else np.nan


class Report:
    def __init__(self, seeds):
        self.seeds = seeds
        self.m = load('pred', seeds)
        self.raw = load('trial', seeds)
        self.alt = load('repeat', seeds)
        self.pred = load('guess', seeds)
        self.val = load('score', seeds)
        self.o = self.m['M_O']
        self.guide = data('pred', seeds[0])
        self.g = self.m['g'].mean(1)
        self.d = self.m['d'][:, -1]
        self.actual = {k: a[:, -1].astype(float) for k, a in weights(self.raw).items()}
        self.actual['A'] = self.actual['Z'].copy()
        self.rows = np.arange(len(seeds))[:, None]
        self.actual['A'][self.rows, self.o] = pick(self.actual['N'], self.o)
        self.diff = self.actual['Z']-self.actual['N']
        self.y = self.actual['C']-self.actual['A']
        self.mask = np.ones_like(self.y, bool)
        self.mask[self.rows, self.o] = False
        self.mask = self.mask[:, R]
        self.passed, self.failed = [], []
        rng = np.random.default_rng(1725100)
        n = len(seeds)
        idx = rng.integers(n, size=(20000, n))
        self.boot = np.bincount((idx+np.arange(len(idx))[:, None]*n).ravel(),
                                minlength=len(idx)*n).reshape(-1, n).astype(float)/n

    def ci(self, key, x, denominator=None, bounds=None):
        def sample(v):
            assert v.shape == (len(self.seeds),)
            return np.r_[v.mean(), self.boot @ v]
        t = sample(x)
        if denominator is not None:
            if isinstance(denominator, tuple):
                a, b = denominator
                den = np.sqrt(sample(a)*sample(b))
            else:
                den = sample(denominator)
            t = np.divide(t, den, out=np.full_like(t, np.nan), where=den > 0)
        lo, hi = np.nanquantile(t[1:], [.025, .975])
        missing = np.isnan(t).sum()
        tail = f' missing={missing}' if missing else ''
        if bounds is not None:
            left, right = bounds if isinstance(bounds, tuple) else (bounds, np.inf)
            ok = (lo > left and hi < right and not missing)
            (self.passed if ok else self.failed).append(key)
            tail += f' in ({left:g},{right:g}) '+('PASS' if ok else 'FAIL')
        print(f'{key:43} {t[0]: .8f} [{lo: .8f},{hi: .8f}]'+tail)
        return t[0]

    def panels(self, key):
        return .5*(self.val[key+'_0']+self.val[key+'_1'])

    def v(self, name, metric, table='a64'):
        return self.panels(table+'_'+name)[:, CRITERIA.index(metric)]

    def delta(self, name, metric, base='Z', table='a64'):
        return self.v(name, metric, table)-self.v(base, metric, table)

    def forecast(self, name, metric, rule='f'):
        j = CRITERIA.index(metric)
        return self.pred[rule+'_'+name][:, j]-self.pred[rule+'_Z'][:, j]

    def kl(self, name):
        return self.v(name, 'kl')

    def primary(self):
        print('Pointwise two-sided 95% paired percentile, 20000 resamples PCG64 1725100.')
        print('Means over starts. Ratios pool numerators and denominators. No multiplicity correction.')
        print('All effects vs switched Z. Δα<0 means a logit advantage for teacher Z.')
        a, b = self.diff, self.d
        self.ci('P1 recurrent signs', sign(a[:, R], b[:, R]).mean(1), bounds=.78)
        self.ci('P1 O signs', sign(pick(a, self.o), pick(b, self.o)).mean(1), bounds=.80)
        self.ci('P1 A Δα', self.delta('A', 'alpha'), bounds=(-.07, -.02))
        self.ci('P1 A ΔCE_Z', self.delta('A', 'ceZ'), bounds=(.02, .10))
        for k, limit in (('accN', .01), ('accZ', .004)):
            self.ci('P1 A loss of '+k, -self.delta('A', k), bounds=limit)
        self.ci('P1 A changed answers', self.v('A', 'chg'), bounds=.20)
        for key, limit in (('mirror', .025), ('e_L', .008)):
            self.ci('P1 α '+key+'−A', self.delta(key, 'alpha', 'A'), bounds=limit)
        ka = self.kl('A')
        self.ci('P2 C fractional KL removed', ka-self.kl('C'), ka, .75)
        self.ci('P2 CE_Z A−C', self.delta('A', 'ceZ', 'C'), bounds=.015)
        self.ci('P2 change A−C', self.delta('A', 'chg', 'C'), bounds=.09)
        self.ci('P2 α C−A', self.delta('C', 'alpha', 'A'), bounds=.015)
        u, v = self.m['y_C'][:, -1, R], self.y[:, R]
        self.ci('P2 H compensation cosine', inner(u, v), (sq(u), sq(v)), .45)
        ks = self.kl('S')
        self.ci('P3 S fractional KL removed', ka-ks, ka, .35)
        for key, limit in (('rand', .10), ('mag', .10), ('grad', .04)):
            self.ci('P3 KL removed S−'+key, self.kl(key)-ks, ka, limit)
        for k in ('alpha', 'ceZ'):
            pred, actual = self.forecast('A', k), self.delta('A', k)
            self.ci('P4 mean error '+k, pred-actual, bounds=(-.02, .02))
            self.ci('P4 MSE gain '+k, *gain(pred, actual), bounds=.35)
        pair = self.panels('pair_A_f')
        self.ci('P4 both changed answers recall', pair[:, 3], pair[:, 0], .30)
        print('Primary passes', len(self.passed), 'misses', len(self.failed), self.failed)
        self.ci('P4 both changed answers precision', pair[:, 3], pair[:, 1])
        self.ci('Secondary α C−Z', self.delta('C', 'alpha'))
        for k in ('P', 'J'):
            self.ci('Secondary '+k+' KL / A', self.kl(k), ka)
            self.ci('Secondary '+k+' MSE gain R', *gain(
                (self.actual[k]-self.actual['A'])[:, R], self.y[:, R]))
        self.ci('Restore O KL / A', self.kl('restore'), ka)
        self.ci('Restore O Δα', self.delta('restore', 'alpha'))
        self.ci('Population repair KL removed', ka-self.kl('add_pop'), ka)

    def motion(self):
        m, d, y = self.m, self.diff, self.y
        a = self.actual
        print('\nDisplacement diagnostic. Half credit on ties. All R coordinates.')
        print('capped modes H K, max ηλ H K', m['stats'][:, :, 0].sum(0), m['stats'][:, :, 1].max(0))
        print('g quartets split pooled cosine',
              ratio(inner(m['g'][:, 0], m['g'][:, 1]), np.ones(len(d)))/
              np.sqrt(sq(m['g'][:, 0]).mean()*sq(m['g'][:, 1]).mean()))
        for name, p in [('H', self.d), ('K', m['dk'][:, -1]), ('diagonal', m['di'][:, -1]),
                        ('immediate', -m['p']*self.g), ('field', m['f_Z'][:, -1]-m['f_N'][:, -1]),
                        ('repeat', self.alt['Z'][:, -1].astype(float)-self.alt['N'][:, -1])]:
            r, t = p[:, R], d[:, R]
            self.ci(name+' R sign', sign(r, t).mean(1))
            self.ci(name+' R cosine', inner(r, t), (sq(r), sq(t)))
            if name != 'immediate':
                self.ci(name+' R MSE gain', *gain(r, t))
        self.ci('Actual R opposing', (d[:, R]*self.g[:, R] > 0).mean(1))
        self.ci('Forecast R opposing', (self.d[:, R]*self.g[:, R] > 0).mean(1))
        print('mask g*d>0 g*actual>0 signFrac meanOverlapO energyFrac RMSmotion')
        for k in ('O', *SIMPLE, 'K'):
            ids = m['M_'+k]
            g, f, obs = (pick(item, ids) for item in (self.g, self.d, d))
            count = (ids[:, :, None] == self.o[:, None, :]).sum((1, 2)).mean()
            print(k, cols([(g*f > 0).mean(), (g*obs > 0).mean(), sign(f, obs).mean(), count,
                           ratio(sq(obs), sq(d[:, R])), np.sqrt(sq(obs).mean())]))
        self.ci('O fraction of R squared motion', sq(pick(d, self.o)), sq(d[:, R]))
        self.ci('O mean within-run energy share', sq(pick(d, self.o))/sq(d[:, R]))
        self.ci('Forecast O actual signed reversal', (pick(self.g*d, self.o)>0).mean(1))
        print('O count not forecast to oppose', (pick(self.g*self.d, self.o)<=0).sum())
        print('max B step relative error, clipped count, max equal norm gap',
              self.raw['checks'][:, 0].max(), self.raw['checks'][:, 1].sum(), self.raw['checks'][:, 2].max())
        print('actual step length sum, sum of squares, Z-relative length and energy')
        for name, stats in zip(a, self.raw['step_stats'].mean(0)):
            print(name, cols(stats))
        print('Compensation forecasts on the 240 unforced recurrent entries')
        base = m['f_C'][:, -1]-m['f_Z'][:, -1]
        repeat = self.alt['C'][:, -1].astype(float)-self.alt['Z'][:, -1]
        truth = y[:, R]
        cand = [(k, m[k][:, -1]) for k in ('y_C', 'yk', 'yk_same', 'first')]
        cand += [('pop', base), ('repeat', repeat), ('P', a['P']-a['A']), ('J', a['J']-a['A'])]
        for k, val in cand:
            r = val[:, R]*self.mask
            self.ci(k+' free R cosine', inner(truth, r), (sq(truth), sq(r)))
            self.ci(k+' free R signs', (sign(truth, r)*self.mask).sum(1)/self.mask.sum(1))
            if k != 'first':
                self.ci(k+' free R MSE gain', *gain(r, truth))
        print('release overlapS, RMS motion, GGN cosine, sign, MSE gain, KL ratio, CE_Z')
        for name in RELEASE:
            ids = m['S_'+name]
            overlap = (ids[:, :, None] == m['S_S'][:, None, :]).sum((1, 2)).mean()
            p, q = pick(m['y_'+name][:, -1], ids), pick(a[name]-a['A'], ids)
            print(name, cols([overlap, np.sqrt(sq(q).mean()),
                             inner(p, q).sum()/np.sqrt(sq(p).sum()*sq(q).sum()),
                             sign(p, q).mean(), ratio(*gain(p, q)), ratio(self.kl(name), self.kl('A')),
                             self.delta(name, 'ceZ').mean()]))
            if name != 'S':
                self.ci('ΔKL removed S−'+name, self.kl(name)-self.kl('S'), self.kl('A'))
        print('Time, H sign all R, O (fixed at +64), direct-gradient sign, O energy fraction')
        for i, t in enumerate(OBS):
            delta = self.raw['Z'][:, i].astype(float)-self.raw['N'][:, i]
            h = m['d'][:, i]
            print(t, cols([sign(h[:, R], delta[:, R]).mean(),
                           sign(pick(h, self.o), pick(delta, self.o)).mean(),
                           sign(-self.g[:, R], delta[:, R]).mean(),
                           ratio(sq(pick(delta, self.o)), sq(delta[:, R]))]))

    def effects(self):
        items = [k[4:-2] for k in self.val if k.startswith('a64_') and k.endswith('_0')]
        print('\nScores per arm: raw alpha CE_Z CE_N accN accZ q, eligible, RMS centered logit')
        print('Then Δα ΔCE_Z ΔCE_N ΔaccN ΔaccZ vs switched Z, KL(Z||arm), change vs Z')
        for key in items:
            scores = [self.v(key, j).mean() for j in ('alpha', 'ceZ', 'ceN', 'accN', 'accZ',
                                                       'q', 'eligible')]
            scores.append(np.sqrt(self.v(key, 'logit2').mean()))
            scores.extend(self.delta(key, j).mean() for j in ('alpha', 'ceZ', 'ceN', 'accN', 'accZ'))
            print(key, cols([*scores, self.kl(key).mean(), self.v(key, 'chg').mean()]))
        print('Max non-strict rate across arms', max(self.v(k, 'ties').mean() for k in items))
        print('Independent suffix. Δα ΔCE_Z ΔaccN ΔaccZ KL change')
        for key in ('A', 'C', 'S', 'grad', 'rand', 'N'):
            out = [self.delta(key, j, table='r64') for j in ('alpha', 'ceZ', 'accN', 'accZ', 'kl', 'chg')]
            print(key, cols(np.mean(out, axis=1)))
        for s in (0, 1):
            print('Panel', EVAL[s], 'A and C vs Z, each Δα ΔCE_Z ΔaccN ΔaccZ KL change')
            for k in ('A', 'C', 'S'):
                print(k, cols((self.val[f'a64_{k}_{s}']-self.val[f'a64_Z_{s}']).mean(0)[[0,1,3,4,6,17]]))
        for table in ('a64', 'r64'):
            for name in ('A', 'C', 'S'):
                for k in ('alpha', 'ceZ', 'accN', 'accZ', 'chg'):
                    self.ci(table+' '+name+' Δ'+k, self.delta(name, k, table=table))
        print('All starts included. Temporal scores use only 2048+2048 examples before 64.')
        print('Step arm Δα ΔCE_Z ΔaccN ΔaccZ KL change')
        for t in OBS:
            for key in ('N', 'A', 'C', 'S', 'P', 'J', 'a_L', 'null'):
                print(t, key, cols([self.delta(key, k, table='a'+str(t)).mean()
                                    for k in ('alpha', 'ceZ', 'accN', 'accZ', 'kl', 'chg')]))
        for key in ('B', 'Rfree', 'outer', 'P', 'J', 'last16', 'last4', 'add_H',
                    'add_K', 'post_ridge', 'pre_ridge', 'post_ridge4', 'post_ridgeK',
                    'cross_m', 'cross_s', 'cross_n', 'randomSign'):
            self.ci(key+' fraction KL removed', self.kl('A')-self.kl(key), self.kl('A'))
        for key in ('A', 'rand', 'mag', 'grad', 'gram', 'S', 'C', 'add_pop', 'post_ridge'):
            self.ci(key+' changed vs Z', self.v(key, 'chg'))
            if key != 'A':
                self.ci(key+' KL recovery', self.kl('A')-self.kl(key), self.kl('A'))
        print('Heterogeneity: quartiles (.05,.25,.50,.75,.95), range and count positive')
        for name in ('A', 'C', 'S', 'P', 'J', 'add_pop', 'add_H', 'post_ridge'):
            for j in ('alpha', 'ceZ', 'kl', 'chg'):
                x = self.delta(name, j)
                print(name, j, cols(np.quantile(x, [.05,.25,.5,.75,.95,0,1])), (x > 0).sum())
        ok = (self.delta('A', 'alpha')<0) & (self.delta('A', 'ceZ')>0)
        both = (self.delta('A', 'accN')<0) & (self.delta('A', 'accZ')<0)
        print('Counts A Δα<0 and ΔCE_Z>0, also both accuracy losses, also C Δα>0',
              ok.sum(), (ok & both).sum(), (ok & both & (self.delta('C', 'alpha')>0)).sum())
        print('A CE positive and C < A, C KL < A, C changes < A',
              ((self.delta('A', 'ceZ')>0) & (self.delta('C', 'ceZ', 'A')<0)).sum(),
              (self.kl('C')<self.kl('A')).sum(), (self.delta('C', 'chg', 'A')<0).sum())

    def damage(self):
        print('\nDecomposition. ΔCE_Z = KL + linearZ = Δsupport + ΔbinaryZ.')
        print('arm KL linearZ Δsupport ΔbinaryZ Δeligible Δq Δangular ΔscaledCE scaledKL drift2')
        cols_ = ('kl', 'linearZ', 'support', 'binaryZ', 'eligible', 'q',
                 'angular', 'scaledCE', 'scaledKL', 'drift2')
        for key in ('A', 'C', 'S', 'mirror', 'half', 'sham', 'null', 'P', 'J',
                    'restore', 'e_G', 'e_L', 'e_D', 'e_U', 'e_W', 'e_H'):
            print(key, cols([self.delta(key, j).mean() for j in cols_]))
        for j in (*cols_[:-1], 'rowImprove', 'rowHarm', 'rowBoth', 'strictN', 'strictZ'):
            self.ci('A Δ'+j, self.delta('A', j))
        for j in ('alpha', 'ceZ', 'accN', 'accZ', 'kl', 'chg'):
            self.ci('A vs mirror odd '+j, self.delta('A', j, 'mirror')/2)
            self.ci('A and mirror even '+j, (self.delta('A', j)+self.delta('mirror', j))/2)
        for k in RIVALS:
            self.ci('equal-norm A−'+k+' α', self.delta('A', 'alpha', k))
        print('Matched KL diagnostic. Fit scale on the other panel in logit space.')
        print('arm meanScale ΔKL Δα ΔCE_Z ΔaccN ΔaccZ Δq Δchg vs A')
        for key in RIVALS:
            alt = self.panels('kl_'+key)
            diff = alt[:, :-1]-self.panels('a64_A')
            print(key, cols([alt[:, -1].mean(), *diff.mean(0)[[6,0,1,3,4,5,17]]]))
            for j in ('alpha', 'ceZ', 'accN', 'accZ'):
                self.ci('matched KL '+key+'−A '+j, diff[:, CRITERIA.index(j)])
        print('On Z vs N model disagreements: back to N, retain Z, third, all cases change N')
        for k in ('A','C','S','mirror','sham','null','e_L','e_G','P','J','restore','add_pop','post_ridge'):
            new = self.v(k, 'new')
            print(k, cols([ratio(self.v(k, j), new) for j in ('toN','keepZ','third')]+
                          [self.v(k, 'changeN').mean()]))
        self.ci('N vs Z network disagreement', self.v('A','new'))
        for key in ('A', 'C'):
            self.ci(key+' back to N | disagreement', self.v(key,'toN'), self.v(key,'new'))
        print('Restoration of edited A answers to Z: all, Z errors, Z!=N, breaks on A=Z')
        for k in ('C','B','P','J','Rfree','outer','S','grad','rand','last4','last16',
                  'add_pop','add_H','add_K','post_ridge','pre_ridge','post_ridge4','post_ridgeK'):
            print(k, cols([ratio(self.v(k, a), self.v(k, b))
                           for a, b in (('recZ','switch'), ('recErr','mis'), ('recNew','aNew'))]+
                          [ratio(self.v(k,'breakZ'), 1-self.v(k,'switch'))]))
        for k in ('C','S','add_pop','post_ridge'):
            self.ci(k+' recovery | A differs', self.v(k, 'recZ'), self.v(k, 'switch'))
            self.ci(k+' recover errors | A differs, Z wrong', self.v(k, 'recErr'), self.v(k, 'mis'))
            self.ci(k+' cosine logit drift vs A', self.v(k,'align'),
                    (self.v(k,'drift2'), self.v('A','drift2')))
        self.ci('C fraction logit drift cancelled',
                self.v('A','drift2')-self.v('C','align'), self.v('A','drift2'))
        after = self.panels('after')
        self.ci('Restore agrees mirror | mirror change', after[:,2], after[:,0])
        self.ci('Restore agrees mirror | restore change', after[:,2], after[:,1])
        self.ci('Restore agrees A | A change', after[:,3], self.v('A','switch'))
        print('A changed answers: N gains losses, Z gains losses, direct N→Z Z→N, rest')
        groups = [ratio(self.v('A', j), self.v('A', 'chg')) for j in
                  ('gainN','lossN','gainZ','lossZ','oppose','adverse')]
        print(cols([*groups, 1-sum(groups[-2:])]))


    def accuracy(self):
        print('\nForecasts from the fork only. f population. h,k,i at W+d. q quadratic.')
        print('Intervention metric actual mean, forecast mean, sign, abs error, MSE gain vs zero')
        allarms = [*interventions(self.guide), *online(self.guide)]
        simple = {'alpha': -.04346, 'ceZ': .05574, 'accN': -.03221, 'accZ': -.01578, 'chg': .29665}
        for key in ('A', 'C', 'S', 'N', *RIVALS):
            for j in ('alpha','ceZ','accN','accZ','chg','kl'):
                obs = self.delta(key, j)
                opts = {name: self.forecast(key, j, name) for name in 'fhki'
                        if name+'_'+key in self.pred}
                if j in ('alpha','ceZ','kl') and key in allarms:
                    q = ('alpha','ceZ','kl').index(j)
                    opts['q'] = self.m['quad'][:, allarms.index(key), -1, q]
                if key == 'A' and j in simple:
                    opts['constant'] = np.full_like(obs, simple[j])
                if key in ('A','C','S','N'):
                    opts['repeat'] = self.delta(key, j, table='r64')
                for name, pred in opts.items():
                    print(key, j, name, cols([obs.mean(), pred.mean(), sign(obs,pred).mean(),
                                              np.mean(abs(obs-pred)), ratio(*gain(pred, obs))]))
                    if key == 'A' and j in ('alpha', 'ceZ') and name != 'f':
                        den = (obs-pred)**2
                        self.ci('A '+j+' MSE gain f vs '+name,
                                den-(obs-opts['f'])**2, den)
        print('Conditional pair predictions among switches vs Z. diff, call, detection recall/precision,')
        print('both answers recall/precision, all rows both correct, edited hit, Z hit.')
        print('nan when no changed pair was predicted, notably diagonal C and joint recovery.')
        for key in ('A','N','C','S'):
            for name in ('f','h','i','k','r','fork','n'):
                name_ = f'pair_{key}_{name}'
                if name_+'_0' not in self.val:
                    continue
                a,b,c,d,e,f,g,_ = self.panels(name_).T
                print(key, name, cols([a.mean(), b.mean(), ratio(c,a), ratio(c,b), ratio(d,a),
                                       ratio(d,b), e.mean(), ratio(f,a), ratio(g,a)]))
                if key == 'A':
                    self.ci(key+' both changed f−'+name, self.panels('pair_A_f')[:,3]-d, a)
        print('Joint Z,A,C. Recall on recoveries, precision, recall on failures, all three on A changes')
        for name in ('f','h','k','i','r'):
            a,b,c,d,e,f,g = self.panels('triple_'+name).T
            print(name, cols([ratio(b,a), ratio(b,c), ratio(e,d), ratio(f,a+d)]))
        print('Per start: seed O sign, Δα_A ΔCEZ_A ΔNacc_A ΔZacc_A KL_A changed_A')
        print('Δα_C ΔCEZ_C KL_C changed_C KL_S KL_grad fΔα_A fΔCEZ_A, pair changed and hit counts')
        paired = self.panels('pair_A_f')
        fields = [sign(pick(self.d,self.o), pick(self.diff,self.o)).mean(1)]
        fields.extend(self.delta('A', j) for j in ('alpha','ceZ','accN','accZ','kl','chg'))
        fields.extend(self.delta('C', j) for j in ('alpha','ceZ','kl','chg'))
        fields.extend([self.kl('S'), self.kl('grad'), self.forecast('A','alpha'), self.forecast('A','ceZ')])
        for seed, row, pair in zip(self.seeds, np.array(fields).T, paired):
            print(seed, cols(row), *np.rint(2*PANEL*pair[[0,3]]).astype(int))


if __name__ == '__main__':
    seeds = range(PILOT, PILOT+2) if 'dev' in sys.argv else SEEDS
    report = Report(seeds)
    report.primary()
    report.motion()
    report.effects()
    report.damage()
    report.accuracy()
