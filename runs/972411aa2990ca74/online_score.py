"""Signed event prediction and fixed-clock choices for the clean online interventions."""
from hashlib import sha256

import numpy as np

from core import BATCH, CACHE, N, ROOT, STOP, batch, network, residuals, seed
from follow import PANEL
from report import Scores, ratio
from run import digest, get
from tables import lineout
from tangent import METHODS


def table(starts, hashes):
    for i in starts:
        s = get('cut', i)['s']
        for k in range(2):
            online = get('online', i, k)
            play = get('play', i, k)
            e = get('event', i, k)
            hashes[0].update(digest(online).encode())
            hashes[1].update(digest(play).encode())
            t = int(e['t'])
            record = dict(seed=seed(i,0), stream=k, actual=t, verified=int(online['checks']))
            true = np.full(4, -1)
            jump = np.zeros_like(s)
            if t <= STOP:
                true[:3] = e['flips'][0]
                rng = np.random.default_rng(seed(i, 2+k))
                for _ in range(t-1):
                    rng.standard_normal((BATCH,N))
                x,y = batch(rng, np.float64)
                flag = residuals(network(e['before'][0,0]), x, y)[2]
                true[3] = 1-2*int(flag[tuple(true[:3])])
                jump = e['j']*s
            record['actualSite'] = ','.join(map(str, true))
            record['j2'] = jump @ jump
            for j, name in enumerate(METHODS):
                site = online['sites'][j]
                u = online['when'][j]
                pred = online['kicks'][j]*s
                record[name+'T'] = u
                record[name+'Site'] = ','.join(map(str,site))
                record[name+'Hit'] = int(t<=STOP and u == t and np.array_equal(true,site))
                record[name+'J2'] = pred @ pred
                record[name+'Error'] = np.sum((jump-pred)**2)
                record[name+'Cosine'] = (pred @ jump)/max(1.e-100, np.linalg.norm(pred)*np.linalg.norm(jump))
            for j, name in enumerate(('A','E','R',*METHODS,'oracle')):
                a = play['scores'][j]
                for col, field in enumerate(('ErrorRows','Change','Fix','Harm','Other','MatchE')):
                    record[name+field] = a[col].sum()
                record[name+'Panel0'] = a[1,0]
                record[name+'Match0'] = a[5,0]
            yield record


def report_online(starts):
    hashes = [sha256(),sha256()]
    rows = list(table(starts, hashes))
    dev = starts[0] < 0
    lineout((CACHE if dev else ROOT)/'online.tsv', rows)
    print('\nP7 clean online model, never given E weights, masks, gradients or updates. FP64, fixed +128 for all 2 streams.')
    print('Tangent=clean AdamW first variation, meanH=frozen GGN response, moment=no gradient feedback.')
    print('Predicted T,token,row,unit,sign. Toggle one predicted derivative then train normally. No hit = A. Site −1 for censoring.')
    print('Predictions SHA256', hashes[0].hexdigest(), 'interventions', hashes[1].hexdigest())
    b = Scores(len(starts), dev)

    def field(name):
        return np.array([r[name] for r in rows])

    def sums(name):
        return b.total(field(name))

    print('Torch HVP and optimizer JVP checks', field('verified').sum())
    t = field('actual')
    hit = t<=STOP
    recall, score = {}, {}
    for method in METHODS:
        u = field(method+'T')
        ok = field(method+'Hit')>0
        common = hit & (u<=STOP)
        print(method, 'hits actual, predicted, both, time, signed site, false alarm, missed, median |T−actual| when both',
              hit.sum(), (u<=STOP).sum(), common.sum(), ((t==u)&hit).sum(), ok.sum(),
              ((u<=STOP)&~hit).sum(), ((u>STOP)&hit).sum(), np.median(abs(t[common]-u[common])) if common.any() else None)
        b.score(method+' exact event precision', ratio(b.total(ok), b.total(u<=STOP)))
        b.score(method+' rel jump SSE incl missed/censored', ratio(sums(method+'Error'), sums('j2')))
        print('mean scaled jump cosine when both', np.mean(field(method+'Cosine')[common]) if common.any() else None)
        recall[method] = ratio(b.total(ok), b.total(hit))
    b.score('P7-event-recall', recall['tangent'], .95)
    for name in METHODS[1:]:
        b.score('P7-recall-vs-'+name, recall['tangent']-recall[name], .15)
    print('arm, n changes, fixed, harmed, still wrong, exact E hits, match F1 by panel')
    for name in ('E', 'R', *METHODS, 'oracle'):
        v = [int(field(name+c).sum()) for c in ('Change','Fix','Harm','Other','MatchE')]
        m0, n0 = field(name+'Match0').sum(), field(name+'Panel0').sum()+field('EPanel0').sum()
        print(name, *v, ratio(2*m0, n0), ratio(2*(v[4]-m0), v[0]+field('EChange').sum()-n0))
        b.score(name+' fixed changes', b.avg(field(name+'Change'))/(2*PANEL))
        b.score(name+' fixed accuracy shift', b.avg(field(name+'Fix')-field(name+'Harm'))/(2*PANEL))
        score[name] = ratio(2*sums(name+'MatchE'), sums(name+'Change')+sums('EChange'))
        b.score(name+' fixed F1', score[name])
    b.score('P7-choice-F1', score['tangent'], .40)
    for name in METHODS[1:]:
        b.score('P7-F1-vs-'+name, score['tangent']-score[name], .10)
    print('Failed tangent locations among hits: init, stream, T, truth, forecast T, forecast site')
    for r in rows:
        if r['actual']<=STOP and not r['tangentHit']:
            print(*[r[k] for k in ('seed','stream','actual','actualSite','tangentT','tangentSite')])
    for name, value in b.results.items():
        print('CHECK', name, *value)
    print('P7 passed', sum(v[0]=='PASS' for v in b.results.values()), 'of', len(b.results))
    return b.results
