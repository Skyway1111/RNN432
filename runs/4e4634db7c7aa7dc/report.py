"""Paired switch forecasts, falsifiers and exploratory escape diagnostics."""
import resource
import time

import numpy as np

from az import tiny
from analysis import (NAME, bootstrap, controls, crossing, display, matrix, pair, sha,
                      success, support, table, tally)
from confidence import alternatives
from predict import CUT, HERE, SEEDS, predictions, side
from run import BASE, FORECAST, LONG, L_TIMES, MAIN, SCREEN, design
from train import ALT, ARMS, OFFSET, TIMES


def collect(tmp, long):
    files = []
    for name in BASE:
        with np.load(tmp/(name+'.npz')) as z:
            files.append(dict(z))
    data = {k: np.concatenate([z[k] for z in files]) for k in files[0] if k != 'cost'}
    costs = [z['cost'] for z in files]
    np.testing.assert_array_equal(data['idx'], np.arange(len(SEEDS)))
    with np.load(tmp/'repeat.npz') as z:
        costs.append(z['cost'])
        for k in ('path', 'fork', 'stats'):
            np.testing.assert_array_equal(data[k][z['idx']], z[k])
        np.testing.assert_array_equal(data['more'][np.searchsorted(data['sub'], z['sub'])], z['more'])
    print('Repeat first 8 G + first 8 agrees: all snapshots, fork states, checks and extra arms bitwise equal.')
    with np.load(tmp/'local.npz') as z:
        costs.append(z['cost'])
        local = dict(z)
    with np.load(tmp/'stock.npz') as z:
        costs.append(z['cost'])
        ref = data['path'][z['idx'], :, :2]
        delta = np.abs(z['path']-ref)
        print('Independent literal torch detach, seeds', SEEDS[z['idx']])
        for t in (1536, 3072, 16384):
            diff = delta[:, :np.searchsorted(TIMES, t)+1].max(axis=(0, 1, 3))
            print('observed max weight differences U,D through', t, diff)
        truth, stock = (support(x[:, -1])[:, :, 0] for x in (ref, z['path']))
        print('stock signed matches U,D', np.sum(truth == stock, axis=0), 'of', len(ref))
        for i in np.flatnonzero(~success(truth, stock)):
            print('stock disagreement', SEEDS[z['idx'][i]], truth[i], stock[i])
    with np.load(tmp/'restore.npz') as z:
        costs.append(z['cost'])
        restored = dict(z)
    with np.load(tmp/'diagnose.npz') as z:
        costs.append(z['cost'])
        diagnostics = dict(z)
    long_ids, long_paths = [], []
    for name in long:
        with np.load(tmp/(name+'.npz')) as z:
            np.testing.assert_array_equal(z['path'][:, :len(TIMES)], data['path'][z['idx'], :, :2])
            costs.append(z['cost'])
            long_ids.extend(z['idx'])
            long_paths.extend(z['path'])
    pieces = []
    for name in SCREEN:
        with np.load(tmp/(name+'.npz')) as z:
            pieces.append(dict(z))
            costs.append(z['cost'])
    screened = {key: np.concatenate([v[key] for v in pieces]) for key in ('idx','arm','parts')}
    print('block timings CPU s, wall s, peak KiB')
    for name, (cpu, wall, peak) in zip([*MAIN, *long, *SCREEN], costs):
        print(f'{name} {cpu:.3f} {wall:.3f} {int(peak)}')
    print('blocks total', np.sum(costs, axis=0)[:2], 'peak (KiB)', int(np.max(costs, axis=0)[2]))
    return data, local, restored, diagnostics, screened, np.array(long_ids, int), np.array(long_paths)


def switches(pred, labels, scores, rng):
    y = labels[:, :2]
    U, D = y.T
    F, H = pred.T
    G, S, E = crossing(pred), crossing(y), success(pred, y)
    matrix(pred, y)
    print('G, S, G&S, exact switches, exact stable', *map(int, [G.sum(), S.sum(), (G&S).sum(),
                                                            (G&E).sum(), (~G&E).sum()]))
    delta = (D == 0)*1. - (U == 0)
    forecast = (H == 0)*1. - (F == 0)
    table('Both arms over all starts', {
        'U correct signed': F == U, 'D correct signed': H == D, 'joint signed': E,
        'switch': S, 'G': G, 'G & S': G&S, 'exact signed switch': G&E,
        'net both D-U': delta, 'net predicted both H-F': forecast, 'net error': delta-forecast,
        'tie D-U': scores[:, 1, 1]-scores[:, 0, 1], 'accuracy D-U': scores[:, 1, 2]-scores[:, 0, 2],
        'G opposite signed pair (of all)': G & success(pred, y[:, ::-1]),
    }, rng, {'signed precision': ('exact signed switch', 'G'), 'signed recall': ('exact signed switch', 'switch'),
             'switch precision': ('G & S', 'G'), 'switch recall': ('G & S', 'switch')})
    table('Forecast agrees', {'switched': S[~G], 'both correct': E[~G]}, rng)
    gap = bootstrap(S[G, None], rng) - bootstrap(S[~G, None], rng)
    display('switch gap G minus agrees', S[G].mean()-S[~G].mean(), gap.ravel())
    rows = {'change (U≠D)': S, 'signed match (U=F,D=H)': E, 'U=F': F == U, 'D=H': H == D,
            'reversed (U=H,D=F)': success(pred, y[:, ::-1])}
    for j in range(2, 8):
        pair_hit = (U == F) & (labels[:, j] == H)
        rows[f'U=F,{ARMS[j]}=H'] = pair_hit
        rows[f'advantage vs {ARMS[j]}'] = E*1. - pair_hit
    avg = .5*(rows['U=F,J+=H']*1. + rows['U=F,J-=H'])
    rows.update({'rotation mean': avg, 'advantage vs rotation mean': E-avg})
    table('Forecast disagrees G', {k: v[G] for k, v in rows.items()}, rng)
    aligned = np.zeros(len(G), bool)
    for i in (0, 1):
        target = (abs(pred[:, i]) == 1) & (pred[:, 1-i] == 0)
        same = (abs(y[:, i]) == 1) & (y[:, 1-i] == 0)
        aligned |= target & same
        name = 'one to both' if i == 0 else 'both to one'
        table('Prediction '+name, {'direction': same[target], 'exact': E[target]}, rng)
        for v in (1, -1):
            keep = target & (pred[:, i] == v)
            print(NAME[v], 'predicted, same direction, exact', keep.sum(), sum(same & keep), sum(E & keep))
    table('Matching predicted direction, polarity', {'right side': E[aligned]}, rng)
    for a, b in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]:
        changed = success(y, [a, b])
        if changed.any():
            table('Observed '+NAME[a]+' to '+NAME[b], {
                'predicted exactly': E[changed], 'D-U tie': np.diff(scores[changed, :2, 1], axis=1),
                'D-U accuracy': np.diff(scores[changed, :2, 2], axis=1)}, rng)
    print('Switched against forecast in G, seeds', SEEDS[G & S & ~E])
    print('Forecast opposite polarities (seed,F,H,U,D)')
    for i in np.flatnonzero(G & (F != 0) & (H != 0)):
        print(SEEDS[i], F[i], H[i], U[i], D[i])


def rivals(x, path, y, pred, rng):
    methods = controls(x, TIMES, path, pred)
    corrected = alternatives(x)
    methods.update(corrected)
    S, G = crossing(y), crossing(pred)
    print('\nPredictions: arm accuracy U D, joint, joint|G, #switch predictions, #switches located, '
          '#signed switches located, #observed switches')
    hits = (pred == y).mean(1)
    rows = {'F/H': hits}
    for name, h in methods.items():
        match = success(h, y)
        flip = crossing(h)
        print(f'{name:18s}', *[f'{v:.6f}' for v in [*(h == y).mean(0), match.mean(), match[G].mean()]],
              flip.sum(), sum(flip & S), sum(flip & match), S.sum())
        if name != 'F/H':
            rows['advantage vs '+name] = hits-(h == y).mean(1)
    table('Mean per-arm signed accuracy', rows, rng)
    impact = tiny.teacher(x)[:, :2]-tiny.teacher(x, False)[:, :2]
    selectors = {'feedback norm': np.linalg.norm(impact, axis=1),
                 'near q boundary': -abs(x[:, :2]-.5*(x[:, 8:]-x[:, 6:8])).min(1),
                 'near a boundary': -abs(x[:, :2]).min(1)}
    print('Selectors at fixed G coverage: overlap G, switch count, fraction, G-minus-rival fraction')
    for name, values in selectors.items():
        idx = np.argsort(-values, kind='stable')[:G.sum()]
        print(name, G[idx].sum(), S[idx].sum(), S[idx].mean(), S[G].mean()-S[idx].mean())
    print('Confidence (exploratory), hash of alternative ordered pairs',
          sha(np.stack(list(corrected.values()))))
    for j, arm in enumerate(ARMS[:2]):
        escape = (abs(pred[:, j]) == 1) & (y[:, j] == 0)
        print(arm, 'weak false alarms +/-', *[sum(escape & (pred[:, j] == s)) for s in (1, -1)])
        for key, pair_pred in corrected.items():
            v = pair_pred[:, j]
            print(key, 'corrected, new errors on previously correct, predicted openings vs actual',
                  sum(escape & (v == 0)), sum((pred[:, j] == y[:, j]) & (v != y[:, j])),
                  sum((abs(pred[:, j]) == 1) & (v == 0)), escape.sum())


def challenges(sub, pred, y, other, rng):
    sub_pred, base = pred[sub], y[sub]
    G = crossing(sub_pred)
    for label, keep in [('G', G), ('first 256 agreements', ~G)]:
        p, ref = sub_pred[keep], base[keep]
        matched, switched = success(p, ref), crossing(ref)
        rows = {'main exact': matched, 'main switch': switched}
        ratios = {}
        for j, name in enumerate(('swapped', 'zeroed', 'other batches')):
            z = other[keep, 2*j:2*j+2]
            exact, same = success(p, z), success(z, ref)
            rows[name+' per-arm retention'] = (ref == z).mean(1)
            rows[name+' joint retention'] = same
            rows[name+' switch rate'] = crossing(z)
            rows[name+' signed match'] = exact
            rows[name+' exact retained'] = exact & matched
            rows[name+' switch replicated'] = same & switched
            ratios[name+' exact / main exact'] = (name+' signed match', 'main exact')
            ratios[name+' retained | exact'] = (name+' exact retained', 'main exact')
            ratios[name+' same pair | switch'] = (name+' switch replicated', 'main switch')
            print(label, name, 'joint changes, switched main, replicated switches, exact, exact retained',
                  sum(~same), switched.sum(), sum(same & switched), exact.sum(), sum(exact & matched))
        table('Alternate continuations '+label, rows, rng, ratios)


def verify(weights, scores):
    a = weights[:, :2]
    R = weights[:, 2:6].reshape(-1, 2, 2)
    d = weights[:, 8:]-weights[:, 6:8]
    c = (R @ np.abs(a[..., None]))[..., 0]
    y, tie, acc = scores.T
    one = abs(y) == 1
    common = one & np.all(y[:, None]*a > 0, axis=1)
    simple = common & np.all((y[:, None]*d < 0) & (c <= 0), axis=1)
    ratio = np.divide(-c, abs(a), out=np.full_like(a, np.inf), where=a != 0)
    b = -y[:, None]*d*abs(a)
    first = b[np.arange(len(a)), ratio.argmin(1)]
    cert = common & (first > 0) & (b.sum(1) > 0)
    print('one-sided common sign, nonpositive recurrent term, mixed readout, simple certificate',
          common.sum(), sum(common & np.all(c <= 0, axis=1)), sum(common & (b.min(1) < 0)), simple.sum())
    err, acc_err = 0., 0.
    if cert.any():
        r = ratio[cert].min(1)
        err = np.max(abs(tie[cert]-.5-np.arctan(r)/(2*np.pi)))
        predicted_acc = np.where(y[cert] > 0, .5, .875-abs(tie[cert]-.625))
        acc_err = np.max(abs(acc[cert]-predicted_acc))
    good = (y == 0) & (tie <= .01) & (acc >= .99)
    print('one, extended certificate, tie error, accuracy error, both, high-accuracy both, all-tie',
          one.sum(), cert.sum(), f'{err:.3g}', f'{acc_err:.3g}', sum(y == 0), good.sum(), sum(y == 2))
    return np.flatnonzero((one & ~simple) | ((y == 0) & ~good) | (y == 2))


def arms_summary(weights, scores, sub, more_weights, more_scores, stats, G):
    print('\nArms: counts + b - t, mean tie, accuracy, switch from U (all,G,agrees)')
    U = scores[:, 0, 0]
    for j, arm in enumerate(ARMS[:8]):
        y, tie, acc = scores[:, j].T
        flip = (y != U)
        print(arm, *tally(y), f'{tie.mean():.6f} {acc.mean():.6f}',
              flip.sum(), flip[G].sum(), flip[~G].sum())
    z = np.concatenate([weights.reshape(-1, 10), more_weights.reshape(-1, 10)])
    s = np.concatenate([scores.reshape(-1, 3), more_scores.reshape(-1, 3)])
    issues = verify(z, s)
    for k in issues:
        if k < len(U)*8:
            seed, arm = SEEDS[k//8], ARMS[k%8]
        else:
            i, j = divmod(k-len(U)*8, 6)
            seed, arm = SEEDS[sub[i]], (ARMS[8:]+['Ua','Da'])[j]
        print('simple certificate or quality exception', seed, arm, s[k])
    print('mean path sums: feedback norm, gradient edit, full/detached/actual adaptive step lengths, '
          'detached & actual distance from ordinary step (local histories on each own path)')
    for j in range(1, 7):
        print(ARMS[j], *(f'{v:.7f}' for v in stats[:, j, :7].mean(0)))
    print('max local matching errors gradient D,P,J+/J-, step lengths M,N, step edit M',
          np.max(stats[:, 1:5, 7]), np.max(stats[:, 5:7, 8]), np.max(stats[:, 5, 9]))


def time_course(path, pred, y):
    print('\nTiming (exploratory): forecast sign vs actual sign, actual sign vs final support, '
          'and paired signed success of actual sign proxy on G')
    G = crossing(pred)
    for t in (0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 3072, 4096, 8192, 16384):
        w = path[:, np.searchsorted(TIMES, t), :2]
        p = np.sign(w[:, :, :2]).mean(-1)
        print(t, *(f'{v:.5f}' for v in [*(pred == p).mean(0), *(p == y).mean(0), success(p[G], y[G]).mean()]))
    at = np.searchsorted(TIMES, CUT)
    early = support(path[:, at, :2])[:, :, 0]
    for j in (0, 1):
        w = path[:, at, j]
        a = w[:, :2]
        c = (w[:, 2:6].reshape(-1, 2, 2) @ np.abs(a[..., None]))[..., 0]
        print(ARMS[j], 'at 1536 vs 16384: actual support row, final counts (+ b - t), '
              'closed at 1536 & same support row, escapes from that closure')
        for v in (1, 0, -1, 2):
            mask = (early[:, j] == v)
            closed = mask & np.all((v*a > 0) & (c <= 0), axis=1) & (abs(v) == 1)
            print(NAME[v], *tally(y[mask, j]), sum(closed), sum(closed & (y[:, j] == 0)))
        escape = (abs(pred[:, j]) == 1) & (y[:, j] == 0)
        print('forecast one but both: n, predicted sign already wrong at cut, strict both at cut',
              sum(escape), sum(escape & (side(w) != pred[:, j])), sum(escape & (early[:, j] == 0)))
        print('actual one at cut -> both by warmup, seeds first 16',
              SEEDS[:len(path)][(abs(early[:, j]) == 1) & (y[:, j] == 0)][:16])
    return early


def memory(restored, cut, pred, y, sub, other, rng):
    print('\nPost-score exploratory optimizer decomposition on G. All forks share W1536 and suffix draws.')
    idx = restored['idx']
    np.testing.assert_array_equal(idx, np.flatnonzero(crossing(pred)))
    alt = support(restored['final'])[:, :, 0]
    p, initial, ref = pred[idx], cut[idx], y[idx]
    zero = other[np.searchsorted(sub, idx), 2:4]
    arms = {'unchanged': ref, 'clear m': alt[:, :2], 'clear m and Wi v': alt[:, 2:4],
            'clear m and v': zero, 'clear both fresh bias': alt[:, 4:]}
    print('At cut one-sided U,D', np.sum(abs(initial) == 1, axis=0))
    print('arm, signed matches, switches, endpoint disagreements vs original U,D, '
          'one->both after cut U,D, both->one after cut U,D')
    rows = {}
    for name, labels in arms.items():
        rows[name] = success(labels, p)*1.
        print(name, int(rows[name].sum()), sum(crossing(labels)), *np.sum(labels != ref, axis=0),
              *np.sum((abs(initial) == 1) & (labels == 0), axis=0),
              *np.sum((initial == 0) & (abs(labels) == 1), axis=0))
    rows['m alone minus unchanged'] = rows['clear m']-rows['unchanged']
    rows['all v after m'] = rows['clear m and v']-rows['clear m']
    rows['Wi v after m'] = rows['clear m and Wi v']-rows['clear m']
    rows['remaining v after m,Wi v'] = rows['clear m and v']-rows['clear m and Wi v']
    rows['fresh minus same clock'] = rows['clear both fresh bias']-rows['clear m and v']
    table('Signed pair success and contrasts', rows, rng)


def localization(local, path, pred, y, full, det, rng):
    idx, j = local['idx'], local['target']
    p, base = pred[idx], y[idx]
    switched = crossing(base)
    ref = success(p, base)
    actual = support(local['path'][:, -1])[:, :, 0]
    print('\nExploratory unit localization j counts', np.bincount(j), 'G one<->both')
    rows = {'U=F,D=H': ref, 'U≠D': switched}
    for i, name in enumerate(('j', 'other', 'other+', 'other-')):
        agree = (actual[:, i] == base[:, 1])
        rows[name+' signed match'] = (base[:, 0] == p[:, 0]) & (actual[:, i] == p[:, 1])
        rows[name+' changes U'] = actual[:, i] != base[:, 0]
        rows[name+' reproduces D and U≠D'] = agree & switched
    hit = rows['j signed match']*1.
    rows['j minus other'] = hit-rows['other signed match']
    rows['j minus equal shams'] = hit-.5*(rows['other+ signed match']*1.+rows['other- signed match'])
    table('U=F and local arm=H', rows, rng,
          {name+' reproduces D | U≠D': (name+' reproduces D and U≠D', 'U≠D')
           for name in ('j','other','other+','other-')})
    direction = np.sign(full[idx, j])
    assert np.all(direction == -np.sign(det[idx, j]))
    print('t, predicted direction of Wi(U)-Wi(D) correct at j, '
          'mean signed contrast j, both signs correct at j, both signs correct at j | signed pair match')
    for t in (64, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 4096, 16384):
        u, d = path[idx, np.searchsorted(TIMES, t), :2, j].T
        delta = (u-d)*direction
        pair_hit = (u*direction > 0) & (d*direction < 0)
        print(t, sum(delta > 0), f'{delta.mean():.6f}', pair_hit.sum(), sum(pair_hit & ref), '/', ref.sum())
    for one in (0, 1):
        for sign in (1, -1):
            keep = (p[:, one] == sign)
            print('one arm', ARMS[one], 'side', NAME[sign], 'N/whole match/j match/other match',
                  keep.sum(), ref[keep].sum(), int(hit[keep].sum()), rows['other signed match'][keep].sum())


def followup(idx, paths, pred, y):
    if not len(idx):
        return
    print('\nFull schedule exploratory first one->both and both->one G seeds in order.')
    print('All paired prefixes bitwise equal. Columns time, U/D signed support, per seed.')
    warm = len(TIMES)-1
    labels = support(paths[:, warm:])[:, :, :, 0]
    np.testing.assert_array_equal(labels[:, 0], y[idx])
    print('seed F/H', *L_TIMES[warm:])
    code = lambda row: ''.join(NAME[k] for k in row)
    for s, p, rows in zip(SEEDS[idx], pred[idx], labels):
        print(s, code(p), *map(code, rows))
    print('Changed from warmup U,D', np.sum(labels[:, 0] != labels[:, -1], axis=0))
    print('Final signed matches, switches', sum(success(pred[idx], labels[:, -1])), sum(crossing(labels[:, -1])))


def report(tmp, warm=False):
    t0, t1 = time.process_time(), time.perf_counter()
    F, H, extra = design()
    pred = pair(F, H)
    print('tiny-feedback 4e4634db7c7aa7dc base cafe80c6604956539881045ce676bbaef47bfb03')
    print('DistRNN(2,2), bias free ReLU, 10 parameters. ARC CPU float64 AdamW through 16384/2^20, '
          'warmup 16384, weight decay .001, B1024, independent standard Gaussian x,y, target 1[y<x].')
    print(f'Torch init {SEEDS[0]}..{SEEDS[-1]} inclusive, PCG64 data seed+{OFFSET}, alternate +{ALT}, '
          'no exclusions. Archive and prior work development only.')
    print('forecasts.csv SHA256', FORECAST)
    print('U ordinary, D detach h0->Wi gradient only 1..1536, P add feedback, J+/- add rotated '
          'feedback, M mirror detached step about ordinary step, N ordinary direction at detached '
          'length, L detach 1537..3072. Us Ds swap moments only, Uz Dz zero moments at 1536. '
          'Registered forks keep the clock. Fresh-clock follow-up resets bias only. Each stream is shared across arms.')
    print('Support via rational sectors and independent integer knot and tail signs. + class0 only, b both, - class1 only, t tie only. '
          'Gaussian accuracy chooses 0 on ties. Paired 95% percentile intervals, PCG64(943), '
          '10000 independent start resamples per table, conditional groups resampled within.')
    data, local, restored, diagnostics, screened, long_ids, long_paths = collect(tmp, [] if warm else LONG)
    sub, path, more, stats = [data[k] for k in ('sub', 'path', 'more', 'stats')]
    np.testing.assert_array_equal(np.flatnonzero(extra), sub)
    x, full, detached = predictions()
    np.testing.assert_array_equal(pred, pair(side(full), side(detached)))
    np.testing.assert_array_equal(path[:, 0, 0], x)
    weights, forked = path[:, -1], more[:, -1]
    print('endpoint weight f64 SHA256 main, continuation', sha(weights), sha(forked), flush=True)
    saved = dict(seeds=SEEDS, main=weights, subset=SEEDS[sub], extra=forked,
                 local_seeds=SEEDS[local['idx']], target=local['target'], local=local['path'][:, -1],
                 restore_seeds=SEEDS[restored['idx']], restore=restored['final'], cut=data['fork'][restored['idx']],
                 responder_seeds=SEEDS[diagnostics['idx']], responder_arm=diagnostics['arm'], parts=diagnostics['parts'],
                 case_seeds=SEEDS[diagnostics['case']], case_arm=diagnostics['side'], case_path=diagnostics['path'],
                 screen_seeds=SEEDS[screened['idx']], screen_arm=screened['arm'], screen=screened['parts'],
                 extended_seeds=SEEDS[long_ids], extended=long_paths[:, -1] if len(long_ids) else long_paths)
    archive = HERE/'endpoints.npz'
    if not warm and archive.exists():
        with np.load(archive) as old:
            for name, values in saved.items():
                print('saved vs replay', name, 'bitwise', np.array_equal(values, old[name]))
    elif not warm:
        np.savez_compressed(archive, **saved)
    scores, additional = support(weights), support(forked)
    labels = scores[:, :, 0]
    y = labels[:, :2]
    rng = np.random.default_rng(943)
    switches(pred, labels, scores, rng)
    arms_summary(weights, scores, sub, forked, additional, stats, crossing(pred))
    rivals(x, path, y, pred, rng)
    challenges(sub, pred, y, additional[:, :, 0], rng)
    cut = time_course(path, pred, y)
    memory(restored, cut, pred, y, sub, additional[:, :, 0], rng)
    localization(local, path, pred, y, full, detached, rng)
    followup(long_ids, long_paths, pred, y)
    from diagnostics import inspect, readout_vs_recurrent
    inspect(diagnostics)
    readout_vs_recurrent(screened, restored, sub, pred, additional[:, :, 0], rng)
    print('report CPU s, wall s, peak KiB', time.process_time()-t0, time.perf_counter()-t1,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
