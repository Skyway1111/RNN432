"""Frozen contrasts with paired intervals. A draw is a training seed, not a weight or input."""
from functools import lru_cache

import numpy as np

from exchange import AFTER, ARMS, CUT, END, KEYS, POST, ROOT, TIMES
from forecast import LATE, STOPS


@lru_cache
def boot(n):
    return np.random.default_rng(875103).integers(n, size=(20000, n))


def limits(x):
    assert x.ndim == 1 and np.isfinite(x).all()
    low, high = np.quantile(x[boot(len(x))].mean(1), [.025,.975])
    return x.mean(), low, high


def line(label, x, threshold=None, upper=False, primary=False):
    mu, lo, hi = limits(x)
    passed = ''
    if threshold is not None:
        point = (hi if upper else lo) if primary else mu
        good = point < threshold if upper else point > threshold
        passed = f' {"<" if upper else ">"}{threshold:g} {"PASS" if good else "MISS"}'
    print(f'{label:42} {mu: .6f} [{lo: .6f},{hi: .6f}] +{(x>0).sum():02d}/{len(x)}{passed}')


def agreement(a, b):
    return (.5+.5*np.sign(a)*np.sign(b)).mean(1)


def other(a):
    return (a.sum(0, keepdims=True)-a)/(len(a)-1)


def norm(x):
    return np.linalg.norm(x, axis=1)


def forecast_test(name, truth, guess, first, threshold, lead=None):
    signs = agreement(truth, guess)
    line(name+' forecast sign', signs, threshold)
    line(name+' advantage vs first', signs-agreement(truth, first), lead)
    line(name+' advantage vs LOO', signs-agreement(truth, other(truth)), lead)
    line(name+' cosine', (guess*truth).sum(1)/(norm(guess)*norm(truth)))
    line(name+' relative L2', norm(guess-truth)/norm(truth))
    for key, col in zip(('Wi', 'Wh', 'Wo'), (slice(16), slice(16,272), slice(272,None))):
        line(name+' '+key+' signs', agreement(truth[:, col],guess[:, col]))
    ix = abs(guess).argsort(1)[:, -32:]
    line(name+' 32 largest predicted signs',
         agreement(np.take_along_axis(truth, ix, 1), np.take_along_axis(guess, ix, 1)))


def movement(raw):
    print('\nWeights | signs, .5 for zero, other starts leave current seed out')
    weights = raw['weights'].astype(float)
    start = weights[:, 0]
    forecast, post = raw['forecast'], raw['post']
    def w(arm, t):
        return weights[:, KEYS.index((arm, t))]
    for t in TIMES:
        moves = {arm: w(arm, t)-start for arm in ARMS}
        print('N agreement', t, *(f'{a}={agreement(moves["N"], m).mean():.5f}' for a,m in moves.items()))
        if t == 512:
            sign = agreement(moves['N'], moves['E'])
            line('N/E agreement at 512', sign, .91)
            line('N/E minus N/X agreement at 512', sign-agreement(moves['N'], moves['X']), 0.)
        if t in STOPS:
            g = forecast[:, STOPS.index(t)+1]
            print('Forecast from init', t, *(f'{a}={agreement(moves[a], g[:,j]-start).mean():.5f}'
                                              for j,a in enumerate('NEX')))
        if t in (512,4096):
            forecast_test('E−N '+str(t), moves['E']-moves['N'], g[:,1]-g[:,0],
                          forecast[:,0,1]-forecast[:,0,0], .73 if t==512 else .55,
                          None if t==512 else .025)
    for j, arm in [(0,'U'), (2,'V')]:
        for i, dt in enumerate(LATE, 1):
            truth = w(arm, CUT+dt)-w('E', CUT+dt)
            guess = post[:, i, j]-post[:, i, 1]
            print(arm+'−E +'+str(dt), 'forecast', f'{agreement(truth,guess).mean():.5f}',
                  'first', f'{agreement(truth,post[:,0,j]-post[:,0,1]).mean():.5f}')
        forecast_test(arm+'−E +256', truth, guess, post[:,0,j]-post[:,0,1], .65 if j==0 else .56)
    if 'hard' in raw:
        for i,t in enumerate((512,4096)):
            pairs = raw['hard'][:,i].astype(float)
            n = len(pairs)
            z,w0 = [agreement(w('N', t)[:n]-start[:n], pairs[:,j]-start[:n]) for j in range(2)]
            line('exploratory N/Z agreement '+str(t), z, .93 if t==512 else None)
            line('exploratory N/W agreement '+str(t), w0)
            line('exploratory N/Z minus N/W '+str(t), z-w0, 0. if t==512 else None)


def behavior(raw, metrics):
    def m(arm, key, t=CUT, offset=0):
        return metrics[f'{arm}.{t}.{offset}.{key}']
    def diff(a, b, key, t=CUT, offset=0):
        return m(a,key,t,offset)-m(b,key,t,offset)
    print('\nPrimary | require pointwise 95% interval beyond cutoff')
    for offset in [0,10]:
        tag = 'panel '+str(offset)+' '
        line(tag+'D E', m('E','D',offset=offset), 0, upper=True, primary=True)
        line(tag+'D X', m('X','D',offset=offset), 0, primary=True)
        line(tag+'D X−E', diff('X','E','D',offset=offset), .08, primary=True)
        line(tag+'P X−E', diff('X','E','P',offset=offset), .03, primary=True)
    print('\nSecondary | point cutoffs')
    line('F N', m('N','F'), .1)
    line('F E', m('E','F'), -.02, upper=True)
    for a in 'JR':
        line('D '+a+'−E', diff(a,'E','D'), 0)
        line('D X−'+a, diff('X',a,'D'), 0)
    line('D I−H sampled', diff('I','H','D'), .05)
    line('P I−H sampled', diff('I','H','P'), .02)
    for a in 'KN':
        line('D '+a+'−E', diff(a,'E','D'), 0)
    line('Choice disagreement X/E', 1-m('X','matchE'), .25)
    line('E,X sum of own CE advantages', diff('X','E','ECE')+diff('E','X','XCE'), .03)
    line('U−E accuracy +4096', diff('U','E','accuracy',END), .20)
    line('U−E F +4096', diff('U','E','F',END), .20)
    line('U−E D +4096', diff('U','E','D',END), .08)
    line('U accuracy minus N,E midpoint +4096',
         diff('U','E','accuracy',END)-diff('N','E','accuracy',END)/2, 0)
    line('V−E D +4096', diff('V','E','D',END), .05)
    line('U−E F +512', diff('U','E','F',CUT+512), .05)
    actual, predicted = (diff(pre+'U',pre+'E','F',CUT+256) for pre in ('', 'f'))
    line('U−E F positive +256 rate', (actual>0).astype(float), .8)
    line('Predicted U−E F positive +256 rate', (predicted>0).astype(float))
    if 'hard' in raw:
        n = len(raw['hard'])
        line('exploratory N−Z accuracy 4096', m('N','accuracy',4096)[:n]-m('Z','accuracy',4096), .07)
    print('\nExploratory diagnostics')
    for key in ('rD','rP','scale','reverse','natural','natAll','revAll','F','qD','qP','qreverse','qnatural'):
        line(key+' X−E', diff('X','E',key))
    for key in ('D','P','F','accuracy'):
        line(key+' H−E', diff('H','E',key))
        line(key+' I−X', diff('I','X',key))
        line(key+' U−N +4096', diff('U','N',key,END))
    for a in ARMS:
        line('H/L quartet F−iid F '+a, m(a,'qFpair')-m(a,'F'))
    print('\nForecast effect errors | forecast signed hit, MAE, LOO MAE, difference (smaller is better)')
    for t, a, b in [(4096,'E','N'), (4096,'X','E'), (CUT+256,'U','E'),(CUT+256,'V','E')]:
        for key in ('F','D','accuracy'):
            y, g = diff(a,b,key,t), diff('f'+a,'f'+b,key,t)
            mae, simple = abs(g-y), abs(other(y)-y)
            print(t,a+'−'+b,key,*(f'{v:.5f}' for v in
                  (y.mean(), g.mean(), (.5+.5*np.sign(g)*np.sign(y)).mean(), mae.mean(), simple.mean())))
            line('MAE minus LOO', mae-simple)
    print('\nFirst grid reaching halfway from E to N at equal time, censored=0')
    for key in ('accuracy','F'):
        d = np.stack([diff('U','E',key,CUT+t) for t in AFTER])
        span = np.stack([diff('N','E',key,CUT+t) for t in AFTER])
        pass_grid = (d>=.5*span)&(span>0)
        grid = np.where(pass_grid.any(0), np.array(AFTER)[pass_grid.argmax(0)], 0)
        print(key,'grid',AFTER,'hits', *grid, 'censored', (grid==0).sum(), 'nonpositive gaps', (span<=0).sum())
        if np.all(span[-1]>0):
            line('Fraction of final gap recovered '+key, d[-1]/span[-1])
    def table(times, keys, offset=0):
        print(f'panel {offset} t arm', *keys)
        for t, arms in times:
            for a in arms:
                print(t, a, *(f'{m(a,k,t,offset).mean(): .5f}' for k in keys))
    regular = [(t, ARMS) for t in TIMES]+[(CUT+t,POST) for t in AFTER]
    if 'hard' in raw:
        regular += [(512,'ZW'),(4096,'ZW')]
    print('\nChronology | raw means over training seeds')
    table(regular, ['accuracy','first','third','CE','ECE','XCE','F','logitSD','drawtie'])
    table([(t,a) for t,a in regular if t>=4096],
          ['D','P','scale','reverse','natural','revAll','natAll','full','ties'])
    for o in (0,10):
        focus = [(CUT,ARMS),(END,POST)]
        table(focus, ['D','P','rD','rP','rreverse','rnatural','accuracy','F','qFpair'], o)
        table(focus, ['qD','qP','qscale','qreverse','qnatural','qrevAll','qnatAll','qties'], o)
    print('\nPer-start intervention and recovery, panel 0')
    fields = [('E','D',CUT),('X','D',CUT),('E','P',CUT),('X','P',CUT),
              ('H','D',CUT),('I','D',CUT),('N','F',CUT),('E','F',CUT),
              ('E','accuracy',END),('U','accuracy',END),('N','accuracy',END),
              ('E','D',END),('U','D',END),('V','D',END)]
    print('seed', *['.'.join(map(str,r)) for r in fields])
    for j, seed in enumerate(raw['seeds']):
        print(seed, *(f'{m(*r)[j]: .6f}' for r in fields))


def report():
    with np.load(ROOT/'weights.npz') as z, np.load(ROOT/'metrics.npz') as y:
        data, metrics = dict(z), dict(y)
    print('Training seeds', *data['seeds'])
    if 'hard' in data:
        print('Exploratory Z,W on first', len(data['hard']))
    print('No training losses clipped. Peak objective, logit and parameter magnitude',
          *data['health'][:,:,1:].max(axis=(0,1)))
    print('Training tied rows among top4 in 1/128 batches', data['ties'].sum(),
          'of', len(data['seeds'])*(END//128)*1024)
    print('Each interval is pointwise, conditional on common panels. + counts strictly positive seeds.')
    behavior(data, metrics)
    movement(data)


if __name__ == '__main__':
    report()
