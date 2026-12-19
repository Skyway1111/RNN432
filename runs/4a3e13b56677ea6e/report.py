"""Reproduce the statistical report from the small saved arrays. Requires only NumPy."""
from functools import cache
from math import factorial
from pathlib import Path

import numpy as np

from forecast import ARMS, EARLY, TIMES, archive, forecasts, schedules

HERE = Path(__file__).resolve().parent
FROZEN = forecasts()
T = np.r_[EARLY, TIMES]


@cache
def bootstrap(n):
    rng = np.random.default_rng(302158)
    return rng.multinomial(n, np.full(n, 1/n), size=20000) / n


def ci(x):
    assert x.ndim == 1 and np.isfinite(x).all()
    lo, hi = np.percentile(bootstrap(len(x)) @ x, (2.5, 97.5))
    return f'{x.mean():.6f}[{lo:.6f},{hi:.6f}]'


def crossing(mask, sustained=True):
    if sustained:
        mask = np.logical_and.accumulate(mask[:, ::-1], 1)[:, ::-1]
    return np.where(mask, dates, np.inf).min(1)


def timing(x):
    print('\nSustained crossings through 16384. Censored counts as no win. Medians for observed pairs only.')
    print('arm order_first_n order_first_rate[95%] order_censored flip_censored ties reverse median_O median_D median_D-O')
    for j, name in enumerate(ARMS):
        o, d = x[:, j, :, 1], x[:, j, :, 2]
        u, v = crossing(o >= .55), crossing(d <= .20)
        both = np.isfinite(u) & np.isfinite(v)
        print(name, ((u<v) & both).sum(), ci(((u<v) & both).astype(float)), np.isinf(u).sum(), np.isinf(v).sum(),
              ((u==v) & both).sum(), ((v<u) & both).sum(), np.median(u[both]), np.median(v[both]),
              np.median(v[both]-u[both]))
    o, d = x[:, 0, :, 1], x[:, 0, :, 2]
    u, v = crossing(o >= .55), crossing(d <= .20)
    first_u, first_v = crossing(o >= .55, False), crossing(d <= .20, False)
    print('ARC D censored seeds', seeds[np.isinf(v)])
    print('ARC first crossing only O<D without sustainability', ((first_u<first_v) & np.isfinite(first_v)).sum())
    print('ARC D dips then returns above .20', (first_v<v).sum())
    print('ARC exploratory threshold sensitivity, counts O first and both crossed, D <= .16 .20 .24 .28')
    for a in (.50, .55, .65, .75):
        print(f'O >= {a:.2f}', *[((crossing(o>=a)<w) & np.isfinite(w)).sum()
                                 for w in [crossing(d<=b) for b in (.16, .20, .24, .28)]])
    print('ARC sustained D-O quartiles (both observed)', np.percentile((v-u)[np.isfinite(v)], [25,50,75]))
    print('Trajectory means: t, n, ARC A O D common, fast A O D common')
    for j, t in enumerate(dates):
        z = x[:, :2, j].mean(0)[:, [0,1,2,6]]
        print(t, counts[j], *[f'{val:.6f}' for val in z.ravel()])
    return u, v


def differences(x):
    return x[:, 1:] - x[:, :1]


def errors(s):
    obs = s[:, :4, 1:, 1:3]
    rival = forecasts(s[:, :4, 0, 0])
    lr = np.broadcast_to(FROZEN, obs.shape)
    return [((differences(p) - differences(obs))**2) for p in (lr, rival, np.zeros_like(obs))], rival


def estimates(s):
    err, rival = errors(s)
    print('\nPaired contrasts vs ARC. Point forecasts, rival means, actual paired means [95%], count O up and D down.')
    print('arm t predicted_O predicted_D early_A_O early_A_D observed_O observed_D n_correct_sign_pair')
    actual = differences(s[:, :4, 1:, 1:3])
    for i, name in enumerate(ARMS[1:]):
        for j, t in enumerate(TIMES):
            o, d = actual[:, i, j].T
            pred = FROZEN[i+1, j] - FROZEN[0, j]
            acc = differences(rival)[:, i, j].mean(0)
            print(name, t, *[f'{v:.6f}' for v in np.r_[pred, acc]], ci(o), ci(d), ((o>0) & (d<0)).sum())
    print('4096 fast seeds missing O increase', seeds[actual[:, 0, 0, 0] <= 0])
    print('4096 fast seeds missing D decrease', seeds[actual[:, 0, 0, 1] >= 0])
    print('Early wd-matched fast minus ARC at 4096 O D', *map(ci, (s[:, 4, 1, 1:3]-s[:, 0, 1, 1:3]).T))
    print('Early wd-matched fast minus fast at 4096 O D', *map(ci, (s[:, 4, 1, 1:3]-s[:, 1, 1, 1:3]).T))
    print('\nPaired errors pooled equally over 4096,8192,16384 and O,D. No training seed dropped.')
    print('arm MSE_LR MSE_earlyA MSE_zero LR-minus-earlyA LR-minus-zero n_LR_beats_earlyA')
    for i, name in enumerate(ARMS[1:]):
        m, a, z = [e[:, i].mean((1, 2)) for e in err]
        print(name, *map(ci, (m, a, z, m-a, m-z)), (m<a).sum())
    print('fast-ARC MSE by step and endpoint. LR earlyA zero')
    for j, t in enumerate(TIMES):
        for k, endpoint in enumerate('OD'):
            print(t, endpoint, *[f'{e[:, 0, j, k].mean():.7f}' for e in err])
    target = actual[:, 0, 0].mean(0)
    print('fast 4096 |mean - forecast|', np.abs(target - (FROZEN[1, 0] - FROZEN[0, 0])))
    print('fast 4096 O>0 D<0 and within tolerances .05,.03', target[0]>0 and target[1]<0 and
          np.all(np.abs(target-(FROZEN[1, 0] - FROZEN[0, 0])) <= [.05, .03]))
    print('scaled and cycle 16384 point means within .03,.02 (not a test of equivalence)', np.all(np.abs(actual[:, 1:, -1].mean(0)) <= [.03,.02], 1))


def exploratory(s):
    print('\nExploratory. A=accuracy, D=gain+loss+wrong_switch. Repair=P(reflection correct | wrong).')
    print('Common=mean squared cosine between top-two gap gradient and all-ones. Zero gradient scores 0.')
    print('arm t A O D gain loss wrong_switch common zero repair D/(2*error)')
    for i, name in enumerate([*ARMS, 'wd']):
        for j, t in enumerate(T):
            if i == 4 and t > 4096:
                continue
            v = s[:, i, j]
            e = 1 - v[:, 0]
            print(name, t, *[f'{z:.6f}' for z in np.r_[v.mean(0), (v[:, 3]/e).mean(), (v[:, 2]/(2*e)).mean()]])
    print('fast-ARC common, repair, D/(2*error), difference of O-A')
    a, b = s[:, 0], s[:, 1]
    for j, t in enumerate(T):
        def extra(v):
            acc, order, flip, gain, _, _, common, _ = v[:, j].T
            return np.array([common, gain/(1-acc), flip/(2*(1-acc)), order-acc])
        print(t, *map(ci, extra(b) - extra(a)))
    print('Similar cumulative LR, fast 4096 minus ARC 8192 A O D', *map(ci, (b[:, 1, :3] - a[:, 2, :3]).T))

    # Additional rival: take the early accuracy-implied progress relative to each schedule as persistent.
    steps, (acc, order, flip) = archive()
    q = schedules().cumsum(1)
    ref = np.log(q[0, steps-1])
    residual = np.interp(s[:, :4, 0, 0], acc, ref) - np.log(q[:, EARLY-1])
    dose = np.log(q[:, TIMES-1]) + residual[..., None]
    p = np.stack([np.interp(dose, ref, y) for y in [order, flip]], -1)
    err = (differences(p) - differences(s[:, :4, 1:, 1:3]))**2
    print('Additional early-A calibrated schedule MSE fast, scaled, cycle', *map(ci, err.mean((2,3)).T))


def short_cycle(s):
    print('\nExploratory 2x2 schedule test. Same multiset through 4096, then identical rates to each parent.')
    print('short.npy axes seed, ARC/fast permuted, 2048/4096/8192/16384, same fields as scores.')
    print('arm t paired effects on O D. Interaction = fast timing effect minus ARC timing effect.')
    contrast = np.load(HERE / 'short.npy') - s[:, :2]
    for j, t in enumerate(T):
        a, b = contrast[:, :, j, 1:3].transpose(1,0,2)
        for name, pair in [('ARC', a), ('fast', b), ('interaction', b-a)]:
            print(name, t, *map(ci, pair.T))


def shortcut():
    print('\nPost hoc early D dip. Fit argmax on last k positions, first m or constant on 302156 (65536).')
    print('Hold choices fixed. Agreement on 302157 (65536). Replace first or last 10-k with same donor values (302159).')
    print('shortcut.npz fits[arm,seed,k/m/constant] and scores[arm,time,seed,field]. Arm order ARC,fast.')
    with np.load(HERE / 'shortcut.npz') as raw:
        for i, name in enumerate(ARMS[:2]):
            k = raw['fits'][i,:,0]
            print(name, 'selected k=1..10 counts', np.bincount(k,minlength=11)[1:])
            print(name, 'true accuracy of fitted suffix rule averaged over k', np.mean(k*(10-k)/90))
            print('t', *raw['fields'], 'paired_change_last_minus_first[95%]')
            for t, row in zip(raw['times'] >> i, raw['scores'][i]):
                print(t, *[f'{v:.6f}' for v in row.mean(0)], ci(row[:, 6]-row[:, 5]))
            row = raw['scores'][i,0]
            print('At dip suffix fit, suffix minus prefix agreement, last-first true label change',
                  ci(row[:,1]), ci(row[:,1]-row[:,2]), ci(row[:,8]-row[:,7]))


def checks(s, repeat):
    print('\nIndependent test inputs 302157. Columns as above.')
    estimates(repeat)
    print('\nExact 10! enumeration for fast and ARC at 4096')
    pa, ga, pb, gb = np.load(HERE / 'orders.npy').T
    print('Mean O ARC and fast', pa.mean(), pb.mean(), 'minimum logit gap', min(ga.min(), gb.min()))
    diff = pb-pa
    err = s[:, 1, 1, 1]-s[:, 0, 1, 1]-diff
    print('Exact fast-ARC O', ci(diff), 'MC minus exact', ci(err), 'max absolute error', np.abs(err).max())
    eager = np.load(HERE / 'stock.npy')
    print('First 8, native eager optimizer vs captured fused. O D contrasts at 4096.')
    a = eager[:, 1, 1, 1:3] - eager[:, 0, 1, 1:3]
    b = s[:8, 1, 1, 1:3] - s[:8, 0, 1, 1:3]
    print('eager', *map(ci, a.T), 'graph', *map(ci, b.T), 'eager-graph', *map(ci, (a-b).T))
    print('seed eager_O eager_D graph_O graph_D exact_ARC_correct exact_fast_correct')
    for i, seed in enumerate(seeds):
        values = ' '.join(f'{v:.6f}' for v in np.r_[a[i], b[i]]) if i < 8 else '- - - -'
        print(seed, values, round(pa[i]*factorial(10)), round(pb[i]*factorial(10)))


def raw(s, u, v):
    print('\nPrimary by training seed. O,D times of sustained ARC crossing, paired 4096 levels and effects,')
    print('and mean paired forecast loss over all three times. inf=censored.')
    print('seed tO tD A2048_ARC A2048_fast ARC_O ARC_D fast_O fast_D deltaO deltaD earlyAdeltaO earlyAdeltaD MSE_LR MSE_A MSE_zero')
    err, rival = errors(s)
    for i, seed in enumerate(seeds):
        a, b = s[i, :2, 1, 1:3]
        row = np.r_[s[i, :2, 0, 0], a, b, b-a, differences(rival)[i, 0, 0], [e[i, 0].mean() for e in err]]
        print(seed, f'{u[i]:g}', f'{v[i]:g}', *[f'{z:.6f}' for z in row])


if __name__ == '__main__':
    with np.load(HERE / 'scores.npz') as data:
        seeds, dates, x, r = [data[k] for k in ['seeds', 't', 'primary', 'repeat']]
        counts = data['n']
        assert list(data['arms']) == [*ARMS, 'wd']
        assert list(data['fields']) == ['A','O','D','gain','loss','wrong_switch','common','zero']
        assert np.array_equal(seeds, np.arange(43200, 43264))
        assert np.isfinite(x[:, :4]).all() and np.isfinite(r[:, :4]).all()
        assert np.isfinite(x[:, 4, dates<=4096]).all() and np.isnan(x[:, 4, dates>4096]).all()
    print('training-forecast 4a3e13b56677ea6e, base 216e425e4713c26538668239e0f5a7ccf2530784')
    print('ARC AlgZoo 4433f505a90e85a37d35d34f80f6cccf4a37cef4, second argmax N(0,I_10), M16,10')
    print('432 parameters, no bias, torch.nn.RNN, relu, CPU initialization and CUDA data seed each 43200..43263.')
    print('1024 fresh sequences/update. Native FP32 AdamW fused CUDA graph, default betas/eps, wd=.001 (.00025 for wd).')
    print('Prefix through 16384 at full 1048576-update decay horizon. No claims about final checkpoints.')
    print('Pilot 43190/43191 excluded by design, all 64 fresh seeds included. wd ends at 4096 by design.')
    print('O: sampled permutations of E[sorted Gaussian]. D: disagreement after x-2 mean(x). A: Gaussian accuracy.')
    print('Common FP64 test inputs 302156, N=16384 every 512, 65536 at 2048,4096,8192,16384. Repeat 302157.')
    print('95% paired bootstrap, 20000 draws of training seeds (302158), conditional on archive and common inputs.')
    print('LR clock uses interpolation in log cumulative learning rate on published ARC s0..4.')
    print('earlyA maps A(2048) to archive log step, extrapolates that step ratio and interpolates O,D.')
    print('fast warmup 4096. scaled = rescaled fast to match ARC LR sum. cycle = exact reordering of ARC rates.')
    print('Sustained = O>=.55 or D<=.20 from that checkpoint through 16384. Target order first in >=75%.')
    print('Other targets: fast-ARC 4096 forecast error <=.05 O / .03 D with both signs, wd retains signs,')
    print('matched LR contrasts at 16384 within .03 O / .02 D,')
    print('and lower LR-clock joint MSE than earlyA and zero. See paired intervals and later forecast misses below.')
    print('scores.npz axes seed,arm,t,field. repeat only at 2048,4096,8192,16384. No wd data beyond 4096.')
    print('orders.npy rows by seed, columns ARC_prob ARC_min_gap fast_prob fast_min_gap.')
    print('stock.npy axes first 8 seeds, ARC/fast, 2048/4096, same fields as scores.')
    primary = x[:, :, np.searchsorted(dates, T)]
    u, v = timing(x)
    estimates(primary)
    exploratory(primary)
    short_cycle(primary)
    shortcut()
    checks(primary, r)
    raw(primary, u, v)
