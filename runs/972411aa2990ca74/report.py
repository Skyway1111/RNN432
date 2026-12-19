"""Paired start bootstrap and all registered tests. No scoring during acquisition."""
import platform
import sys

import numpy as np
import scipy
import torch

from core import AGE, BATCH, D, EDGES, N, ROOT, STOP, TIMES
from events import ARMS, HORIZONS, INJECT, SINGLE
from follow import ALT, MEASURES, PANEL, REPEATS
from run import STAGES, fingerprint
from tables import collate, export


def ratio(x, y):
    x, y = np.broadcast_arrays(x, y)
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y != 0)


def conditional(x, keep):
    return x[keep].mean(0)


class Scores:
    def __init__(self, n, dev):
        idx = np.random.default_rng(1978900 if dev else 1966900).integers(n, size=(20000, n))
        self.w = np.vstack([np.ones(n), [np.bincount(i, minlength=n) for i in idx]])
        self.results = {}
        self.den = 2*n

    def total(self, x):
        a = np.asarray(x, dtype=float)
        shape = a.shape[1:]
        by_start = a.reshape(len(a)//2, 2, -1).sum(1)
        return (self.w @ by_start).reshape((len(self.w), *shape))

    def avg(self, x):
        return self.total(x)/self.den

    def score(self, name, values, lo=-np.inf, hi=np.inf):
        assert values.shape == (len(self.w),)
        lower, upper = np.quantile(values[1:], [.025, .975])
        stamp = f'{values[0]:.9g} [{lower:.9g},{upper:.9g}]'
        bad = np.count_nonzero(~np.isfinite(values))
        if bad:
            stamp += f' undefined {bad}'
        if np.isfinite(lo) or np.isfinite(hi):
            passed = not bad and lower > lo and upper < hi
            status = 'INC' if bad else 'PASS' if passed else 'MISS'
            assert name not in self.results
            self.results[name] = (status, values[0], lower, upper, lo, hi)
            print('registered', name, stamp, f'({lo:g},{hi:g})', status)
        else:
            print(name, stamp)
        return values


def timing(d, b):
    t, f = d['t'], d['t32']
    hit, hitf = t <= STOP, f <= STOP
    n = b.total(hit)
    risk, observed = d['risk'], t[:, None] <= TIMES
    print('\nFirst event. T=129 for right censoring after update 128. FP64/32, both, neither')
    print('timing', len(t), hit.sum(), hitf.sum(), (hit & hitf).sum(), (~hit & ~hitf).sum())
    print('training label ties through T FP64', d['ties'].sum())
    print('T median incl administrative 129', np.median(t), np.median(f))
    print('multiple same-step events, max counts, zero impulse',
          (d['multiple']>1).sum(), (d['multiple32']>1).sum(), d['multiple'].max(),
          d['multiple32'].max(), np.sum(hit & (d['j2'] == 0)))
    print('T,site agree among both', np.sum(hit & hitf & (t == f)),
          np.sum(hit & hitf & (t == f) & np.all(d['where']==d['where32'], 1)))
    print('peak eta lambda at cut', np.quantile(d['peak'], [0, .1, .5, .9, 1]))
    delta = b.avg(risk-observed)
    for j, h in enumerate(TIMES):
        print('time forecast FP64 FP32', h, risk[:, j].mean(), observed[:, j].mean(), (f <= h).mean())
        b.score(f'predicted−actual by {h}', delta[:, j])
        b.score(f'FP32−FP64 by {h}', b.avg((f<=h)*1.-observed[:, j]))
    b.score('P1-calibration', abs(delta).mean(1), hi=.13)
    # Horizon means use other starts, never the other replicate of this same start.
    def others(a):
        x = a.reshape(-1, 2, len(TIMES)).sum(1)
        return ((x.sum(0)-x)/(len(t)-2)).repeat(2, axis=0)

    size = d['size']
    iso = -np.expm1(-size*d['iso'][:, None])
    pooled = others(observed)
    scaled = -np.expm1(-size*others(-np.log(np.maximum(1.-risk, 1.e-15)))/others(size))
    main = ((risk-observed)**2).mean(1)
    b.score('first Brier', b.avg(main))
    for name, p in [('isotropic', iso), ('exposure', scaled), ('exchange', np.roll(risk, 2, 0)),
                    ('held mean LOO', pooled)]:
        other = ((p-observed)**2).mean(1)
        print('Brier', name, other.mean())
        b.score('first Brier minus '+name, b.avg(main-other))
    print('First-event conditional strength bins upper cuts', EDGES)
    print('predicted shares', conditional(d['bins'], hit))
    print('observed shares', np.bincount(d['bindex'][hit], minlength=len(EDGES)+1)/hit.sum())
    print('strength quantiles', np.quantile(np.sqrt(d['j2'][hit]), [0, .10, .5, .90, .99, 1]))
    print('pooled observed / predicted conditional second moment')
    b.score('jump power ratio', ratio(b.total(d['j2']), b.total(d['power']*hit)))
    b.score('P1-jump-error', ratio(b.total(d['err']), b.total(d['j2'])), hi=.01)
    b.score('direct terms rel SSE', ratio(b.total(d['error_direct']), b.total(d['j2'])))
    b.score('one bit rel SSE', ratio(b.total(d['errbit']), b.total(d['j2'])))
    b.score('incoming contribution', ratio(b.total(d['local2']), b.total(d['j2'])))
    law = d['law']
    index = D*d['where'][:, 0]+d['where'][:, 2]
    order = np.argsort(-law, axis=1, kind='stable')
    rank = (order == index[:, None]).argmax(1)
    print('token observed', np.bincount(index[hit]//D, minlength=N)/hit.sum())
    print('token predicted', conditional(law, hit).reshape(N, D).sum(1))
    for top in (1, 10, 32):
        print('site top k', top, 'forecast and recall', conditional(-np.sort(-law)[:, :top].sum(1), hit),
              conditional(rank < top, hit))
    def loss(p):
        return (1+(p*p).sum(1)-2*p[np.arange(len(t)), index])*hit
    token = law.reshape(-1,N,D).mean(2).repeat(D, 1)
    b.score('first site Brier minus token', ratio(b.total(loss(law)-loss(token)), n))
    b.score('first site Brier minus exchanged start', ratio(b.total(loss(law)-loss(np.roll(law, 2, 0))), n))


def rate_table(d, b, fp=False):
    suff = '32' if fp else ''
    names = SINGLE if fp else ARMS
    hit = d['t'+suff] <= STOP
    data = d['choice'+suff]
    fixed = d['fixed'+suff]
    print('\nFP'+('32' if fp else '64'), 'fixed +128 (unconditional), conditional h=4/16/64/128')
    print('arm horizon | rows changed fixed harmed other-error exact-E exact-I vsE vsR error ties rate accuracy-delta F1-E')
    def line(x, a, j, tag, n):
        err, changed, fixed, harm, other, he, hi, ne, nr, _, ties, _ = x[j]
        assert changed == fixed+harm+other
        assert x[0, 0]-err == fixed-harm
        print(a, tag, n, changed, fixed, harm, other, he, hi, ne, nr, err, ties,
              *[f'{p:.8g}' for p in (changed/n, (fixed-harm)/n, ratio(2*he, changed+x[1,1]))])
    for j, a in enumerate('AERF'):
        line(fixed.sum(0), a, j, 'abs128', len(fixed)*2*PANEL)
    for k, h in enumerate(TIMES):
        total = data[:, k].sum(0)
        for j, a in enumerate(names):
            line(total, a, j, int(h), int(hit.sum())*2*PANEL)
    n = b.total(hit)
    for a in 'ERF':
        u = fixed[:, names.index(a), 1]
        b.score('abs128 '+a+'−A disagreement', b.avg(u)/(2*PANEL))
    b.score('abs128 R/E', ratio(b.total(fixed[:, 2, 1]), b.total(fixed[:, 1, 1])))
    b.score('fixed accuracy A', 1-b.avg(fixed[:, 0, 0])/(2*PANEL))
    for j in (1, 2, 4):
        a = names[j]
        b.score('h128 change '+a, ratio(b.total(data[:, -1, j, 1]), n*2*PANEL))
        b.score('h128 accuracy shift '+a, ratio(b.total(data[:, -1, 0, 0]-data[:, -1, j, 0]), n*2*PANEL))
    if fp:
        b.score('FP32 h16 E/R', ratio(b.total(data[:, 1, 1, 1]), b.total(data[:, 1, 2, 1])))
        b.score('FP32 h128 R/E', ratio(b.total(data[:, -1, 2, 1]), b.total(data[:, -1, 1, 1])))
        b.score('FP32 h128 I F1', ratio(2*b.total(data[:, -1, 4, 5]), b.total(data[:, -1, [1,4], 1].sum(1))))


def behavior(d, b):
    x = d['choice']
    hit = d['t'] <= STOP
    n = b.total(hit)
    idx = ARMS.index

    def changes(a, k):
        return b.total(x[:, k, idx(a), 1])

    def f1(a, k, target='E'):
        return ratio(2*b.total(x[:, k, idx(a), 5 if target == 'E' else 6]), changes(a,k)+changes(target,k))

    print('\nRepair versus continuous copying')
    b.score('P2-h16-E/R', ratio(changes('E',1), changes('R',1)), 1.5)
    b.score('P2-h128-R/E', ratio(changes('R',3), changes('E',3)), .20)
    b.score('P2-h128-F/E', ratio(changes('F',3), changes('E',3)), hi=.05)
    for k, h in enumerate(TIMES):
        b.score(f'h{h} E vs R disagreement', ratio(b.total(x[:, k, 1, 8]), n*2*PANEL))
        print('h', h, 'R fewer/same/more changes than E', np.bincount(
            1+np.sign(x[hit,k,2,1]-x[hit,k,1,1]), minlength=3))
        print('event proportions: optimizer of E,R differs from F; >10× F-A distance',
              conditional(d['active'][:, h-1], hit), conditional(d['leave'][:, h], hit))
        print('mean scaled squared displacement E,R,F,I,M', conditional(d['energy'][:, h], hit)[[1,2,3,4,-3]])
    b.score('P3-h64-H/L', ratio(changes('H',2), changes('L',2)), 1.10)
    b.score('P3-h16-I/d', ratio(changes('I',1), changes('d',1)), 1.5)
    for k, h in enumerate(TIMES):
        for a, c in ('IS', 'IC', 'IG', 'IK', 'IM', 'Id', 'HL', 'hl', 'DI'):
            b.score(f'h{h} choices {a}/{c}', ratio(changes(a,k), changes(c,k)))
    print('\nReproducing exact E changes relative to A')
    start, late = f1('I',0), f1('I',3)
    b.score('P4-h4-I', start, .50)
    b.score('P4-h4-I-S', start-f1('S',0), .20)
    b.score('P4-h4-h128-I', start-late, .20)
    b.score('P6-h128-B', f1('B',3), .35)
    for a in 'CGKWD':
        b.score('P6-h128-B-'+a, f1('B',3)-f1(a,3), .10)
    for k, h in enumerate(TIMES):
        for a in 'IB':
            j = idx(a)
            match = b.total(x[:,k,j,5])
            b.score(f'h{h} {a} recall E', ratio(match, changes('E',k)))
            b.score(f'h{h} {a} precision E', ratio(match, changes(a,k)))
            b.score(f'h{h} {a} F1 vs E', f1(a,k))
            b.score(f'h{h} {a} F1 vs E-R', ratio(2*b.total(x[:,k,j,9]), b.total(x[:,k,1,8])+changes(a,k)))
            b.score(f'h{h} {a} recall both wrong', ratio(b.total(x[:,k,j,11]), b.total(x[:,k,1,4])))
        print('h', h, 'E changed zero, B changed zero, E changed with all exact same choices as B',
              np.sum(hit & (x[:,k,1,1]==0)), np.sum(hit & (x[:,k,idx('B'),1]==0)),
              np.sum((x[:,k,1,1]>0) & (x[:,k,idx('B'),7]==0)))
        print('E vs B conditional exact F1 by panel', [ratio(2*p[:, k, idx('B'), 5].sum(),
              p[:, k, [1, idx('B')], 1].sum()).item() for p in np.moveaxis(d['individual'], -1, 0)])
    print('\nConditional forecast given the actual A endpoint')
    for k, h in enumerate(TIMES[:2]):
        for j, name in enumerate(('response', 'inertia', 'direct', 'scrambled')):
            val = d['predicted'][:, k, j]
            mark = b.total(val[:, 6])
            guess = b.total(val[:, 1])
            f = ratio(2*mark, guess+changes('I',k))
            if j == k == 0:
                b.score('P4-h4-forecast', f, .45)
            else:
                b.score(f'h{h} F1 {name}', f)
            print('h', h, name, 'predicted hit actual precision recall relative SSE',
                  guess[0], mark[0], changes('I',k)[0], ratio(mark[0], guess[0]),
                  ratio(mark[0], changes('I',k)[0]),
                  ratio(d['fit'][:, j,k,0].sum(), d['energy'][:, h, idx('I')].sum()))
        dx = d['delay'][:, k]
        b.score(f'D/I shifted exposure {h}', ratio(b.total(dx[:, 4, 1]), changes('I',k)))
        b.score(f'D vs I F1 at {h+8}', ratio(2*b.total(dx[:, 4, 6]), b.total(dx[:, 4, 1]+dx[:, 3, 1])))


def survival(d, b):
    hit = d['t'] <= STOP
    n = b.total(hit)
    cnt = d['counts']
    cum = (np.cumsum(cnt, axis=1) > 0)[:, np.array(HORIZONS)-1]
    print('\nFuture first mask mismatch vs A, cumulative through', HORIZONS)
    print('arm | cumulative | right censored | conditional hazards within successive risk sets | total count | same site')
    for j, a in enumerate(ARMS):
        c = cum[:, :, j].sum(0)
        inc = np.diff(c, prepend=0)
        at_risk = hit.sum()-c+inc
        print(a, c, hit.sum()-c[-1], ratio(inc, at_risk), cnt[:, :, j].sum(), d['own'][:, :, j].sum())
    print('F and M are forward mismatches with A, despite inherited derivatives.')
    print('vs E, counts through horizon of episodes ever differing; total and censored')
    for a in 'ARISBCWK':
        c = d['againstE'][:,:,ARMS.index(a)]
        events = (c.cumsum(1)[:, np.array(HORIZONS)-1]>0).sum(0)
        print(a, events, c.sum(), hit.sum()-events[-1])
    b.score('P3-h8-H-L', ratio(b.total(cum[:,3,ARMS.index('H')]*1.-cum[:,3,ARMS.index('L')]), n), .06)
    for a, q in ('IS', 'hl', 'ER', 'ID'):
        for h in (8, 128):
            z = cum[:,HORIZONS.index(h)]
            b.score(f'+{h} switch P({a})−P({q})', ratio(b.total(z[:, ARMS.index(a)]*1.-z[:, ARMS.index(q)]), n))
    print('Forecast vs actual. Each entry is a probability among realized first events.')
    for j, a in enumerate(INJECT):
        print(a, conditional(d['risk2'][:,:,j], hit), conditional(cum[:,:,ARMS.index(a)], hit))
    print('\nEight new post-event futures per case. Next switch probability by +8, Brier')
    repeats = (d['repeat'] <= 8)*hit[:,None,None]
    prob = d['risk2'][:, 3, [INJECT.index(a) for a in ALT]]
    assn = repeats.mean(1)
    for k, a in enumerate(ALT):
        b.score(f'new futures {a} risk', ratio(b.total(assn[:, k]), n))
        print(a, 'forecast', conditional(prob[:, k], hit), 'event means among 0..8 successes',
              np.bincount(repeats[hit, :, k].sum(1), minlength=REPEATS+1))
    for j, pair in enumerate(('IS', 'HL', 'hl')):
        diff = b.total(assn[:, 2*j]-assn[:, 2*j+1])/n
        if j:
            b.score('P5-new-'+pair, diff, (.02 if j == 1 else .10))
        else:
            b.score('new I-S risk difference', diff)
        sl = slice(2*j, 2*j+2)
        p = prob[:, sl]
        outcomes = repeats[:, :, sl]
        def err(pred):
            return ((pred[:, None]-outcomes)**2).mean((1,2))*hit
        if j == 2:
            b.score('P5-new-Brier-hl', b.total(err(p)-err(p.mean(1,keepdims=True)))/n, hi=0.)
        else:
            b.score(pair+' Brier−no direction', b.total(err(p)-err(p.mean(1,keepdims=True)))/n)
        q = [INJECT.index(a) for a in pair]
        one = -np.expm1(-8*d['initial'][:, q])
        const = conditional(assn[:, sl], hit).mean()
        print(pair, 'Brier full, equal, immediate ×8, constant held pooled',
              *[conditional(err(v), hit) for v in (p, p.mean(1, keepdims=True), one, np.full_like(p, const))])
    print('New futures, second-event risk at 1 2 4 8')
    for k, a in enumerate(ALT):
        print(a, np.mean(d['repeat'][hit, :, k, None] <= np.array([1,2,4,8]), axis=(0,1)))


def matching(d, b):
    hit = d['t'] <= STOP
    n = b.total(hit)
    pair = d['pairinfo'][hit]
    print('\nMagnitude and support controls')
    print('nearest-row preactivation distances H,L and |loss|, quantiles', np.quantile(abs(pair[:, 10:]), [0,.5,.9,1], axis=0))
    print('matching log caliper relaxed', (pair[:, 9]>.075).sum(), 'largest gap', pair[:, 8].max())
    print('raw step, scaled step and immediate H displacement are from actual live-v updates')
    print('arm | mean gradient norm, scaled norm, cosine with I | mean scaled step, raw step, H energy | late H energy')
    for a in INJECT:
        k, j = INJECT.index(a), ARMS.index(a)
        print(a, *[conditional(d[name][:, k], hit) for name in ('raw', 'norm', 'cosine')],
              conditional(d['shock'][:, j], hit), conditional(d['output'][:, -1, j], hit))
    for a, c in ('IS', 'HL', 'hl', 'IW', 'IB'):
        j, k = ARMS.index(a), ARMS.index(c)
        print(a+c, 'scaled step, raw step and H energy ratios and 95th pct |log pair ratios|')
        xx, yy = d['shock'][:, j], d['shock'][:, k]
        print(ratio(xx.sum(0), yy.sum(0)))
        valid = (xx>0).all(1) & (yy>0).all(1) & hit
        print(valid.sum(), np.quantile(abs(np.log(xx[valid]/yy[valid])), .95, axis=0))
    print('By first strength bin, eligible, h=8 I repeat risk; h=128 E R I B D changed; exact B F1; h=128 I vs E censored')
    for k in range(len(EDGES)+1):
        sub = hit & (d['bindex']==k)
        if not sub.any():
            print(k, 0)
            continue
        x = d['choice'][sub, -1].sum(0)
        count = d['counts'][sub, :8, ARMS.index('I')]
        print(k, sub.sum(), (count.sum(1)>0).mean(), x[[ARMS.index(a) for a in 'ERIBD'],1],
              ratio(2*x[ARMS.index('B'), 5], x[1,1]+x[ARMS.index('B'),1]),
              np.sum(d['againstE'][sub,:,ARMS.index('I')].sum(1)==0))
    print('B versus E. Groups use realized outcomes, not prospective covariates.')
    x = d['choice'][:, -1]
    k = ARMS.index('B')
    for kind, mask in (('all', hit), ('one', d['multiple']==1), ('several', d['multiple']>1),
                       ('no B−E switch', hit & ~d['againstE'][:,:,k].any(1)),
                       ('some B−E switch', d['againstE'][:,:,k].any(1)),
                       ('R no further switch', hit & ~d['counts'][:,:,2].any(1)),
                       ('R further switch', d['counts'][:,:,2].any(1))):
        if not mask.any():
            print(kind, 0)
            continue
        a = x[mask].sum(0)
        print(kind, mask.sum(), 'E, B, hits, F1', a[1,1], a[k,1], a[k,5], ratio(2*a[k,5], a[1,1]+a[k,1]))
    for arm in 'BEI':
        j = ARMS.index(arm)
        b.score(arm+' h128 vs E population disagreement', ratio(b.total(x[:, j, 7]), n*2*PANEL))
    print('per-stream stability, episodes, h16 E/R, h128 R/E, B F1, H/L choice ratio h64, HL next risk gap at +8')
    for stream in (0,1):
        keep = (d['stream']==stream) & hit
        a = d['choice'][keep].sum(0)
        H,L = ARMS.index('H'), ARMS.index('L')
        p = (d['counts'][keep,:8].sum(1)>0).mean(0)
        print(stream, keep.sum(), ratio(a[1,1,1],a[1,2,1]), ratio(a[3,2,1],a[3,1,1]),
              ratio(2*a[3,k,5],a[3,1,1]+a[3,k,1]), ratio(a[2,H,1],a[2,L,1]), p[H]-p[L])
    print('failure examples: five largest h128 E-B disagreement counts; seed stream T flips, E B changes, common hits, disagreements')
    for j in np.argsort(-x[:,k,7])[:5]:
        print(d['seed'][j], d['stream'][j], d['t'][j], d['multiple'][j], x[j,1,1], x[j,k,1], x[j,k,5], x[j,k,7])


def report(starts):
    np.set_printoptions(precision=6, linewidth=150)
    print('First derivative repair. ARC runner-up, iid Gaussian inputs; d=16 n=10 432 weights, biasless ReLU')
    print('Python, Torch, NumPy, SciPy, CPU', sys.version.split()[0], torch.__version__, np.__version__, scipy.__version__, platform.machine())
    print('A stock prefix through', AGE, 'B', BATCH, 'AdamW .9/.999 eps 1e-8 wd .001 peak .01 warmup 16384, zoo decay')
    print('E multiplies m once by 4095/4096. Stop on first mismatched training ReLU through 128. h=0 after that update.')
    print('FP64 primary. Common PCG64 Gaussian suffix rounded once to FP32. Native FP32 prefix. FP32 suffix sensitivity.')
    print('Trial starts', len(starts), 'offsets', starts[0], starts[-1], 'two paired streams per start, no exclusions')
    print('Torch init 1960000+i, prefix 1961000+i. PCG64 suffix 1962000/3000+i, signs and sites 1964000/5000+i.')
    print('Extra futures 1967000+i+256*(replicate+8*stream). Sobol 1966001 (H,2048), 1966002/3 (boundary,1024/512).')
    print('Choice panels PCG64 1966100 and 1966101, 4096 each, FP64. Pointwise paired 20000 start percentile 95%, PCG64 1966900.')
    print('Intervals conditional on common panels, pointwise only. Ratios pool before division. Bounds strict. Undefined draws inconclusive.')
    print('R first masks repaired, F continuous A masks. I inject gradient jump into A, M same then A masks. All forwards live.')
    print('S scrambled signs, O opposite, d,b divided/multiplied by 16. G other unit K other token C other row. All except d,b same scaled length.')
    print('H,L distinct matched other gates, h,l same pair with saturation control. P,Q flip receiver or complement. D delay 8 on A.')
    print('J substitute S at T on R, Y postpone j on R. B flip one differing derivative in A. W matched direct incoming vector.')
    print('Event t 1..128, 129=right censored. All site indices zero-based. Repeat future times 9=right censored after 8.')
    print('TSV files events (one row per stream) and arms (one per event × precision × arm). Blank = inapplicable. No post-censor imputation.')
    print('Choices measured relative to A at the same time. Correct label runner-up. Count ties by argmax, first index wins.')
    print('Abbreviations', MEASURES)
    for stage in STAGES:
        print(stage, 'SHA256', fingerprint(stage, starts))
    d = collate(starts)
    assert np.isfinite(d['risk']).all()
    assert (d['t'] <= STOP+1).all()
    b = Scores(len(starts), starts[0]<0)
    timing(d, b)
    rate_table(d, b)
    rate_table(d, b, True)
    behavior(d, b)
    survival(d, b)
    matching(d, b)
    print('\nRegistered results (point estimate, low, high, lower bound, upper bound)')
    for name, value in b.results.items():
        print('CHECK', name, *value)
    print('Passed', sum(v[0]=='PASS' for v in b.results.values()), 'of', len(b.results))
    from audit import check_tables
    folder = ROOT if starts[0]>=0 else ROOT/".cache"
    export(d, folder)
    check_tables(folder, b.results, starts[0]<0)
    return b.results
