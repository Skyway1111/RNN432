"""Prefix-only predictions, then held-label scoring. No dose selection on either test panel."""
import numpy as np

from cases import Data, Net, Prefix, ROOT, rng, strict, swap
from bounds import certify_pairs, fixed, guard, guarded_interval, possible, spans
from learn import ARMS, linear

TEST = (3072, 12288, 2048)
SMALL = (2048, 8192, 1024)
NAMES = ('W', *ARMS, 'U', 'sign', 'perm', 'drop', 'singleMean', 'tiedMean', 'tiedDiff',
         'tiedBox', 'M', 'F')
METRICS = ('Y I J high low gain loss Iplus Iminus wrongwrong G Ghit stableG fixedG sameD '
           'Ypair wrongLast nLast Istrict tie Ytie doseQ doseI doseDiff boxQ logitQ').split()
META = ('q i j G simpleG supportG simple support eligible any mover positive negative '
        'unknown Gunknown maxError driveError protectedDelta').split()


def common(net, prefixes, p, rules, seed):
    # No access here to final input, test labels, later checkpoints or other fitted networks.
    t = {arm: r.shift(p, net=net) for arm, r in rules.items()
         if arm not in ('tied', 'iidR', 'single', 'readout')}
    lo, hi, e, safety = guarded_interval(net, prefixes, p)
    t['U'] = np.clip(t['P'], lo, hi)
    t['locked'] = np.clip(t['locked'], lo, hi)
    sham = rules['shuffle'].shift(p, raw=True)
    t['sign'] = np.copysign(t['P'], sham)
    perm = rng(seed, 6).permutation(len(prefixes))
    P = rules['P']
    coeff = linear(p.features('P')[perm], P.beta)
    t['perm'] = P.dose*p.box*np.tanh(coeff)
    np.testing.assert_array_equal(abs(t['P']), abs(t['sign']))
    for arm, shift in t.items():
        if arm != 'constant':
            assert np.all(abs(shift) <= p.box)
    return t, e, safety


def predict(net, later, rules, data, seed):
    """Return logits before opening truth. Native single-pass edits also replayed by direct recurrence."""
    p = Prefix(net, data.p)
    t, e, safety = common(net, data.p, p, rules, seed)
    z = data.inputs(p, net)
    x = data.full()
    hidden = np.maximum(z, 0.)
    out = {'W': hidden@net.O.T}
    for arm, change in t.items():
        out[arm] = np.maximum(z+change[data.owner], 0.)@net.O.T
    out['drop'] = out['W'].copy()
    out['drop'][:, -1] = -np.inf
    out['readout'] = hidden@rules['readout'].edited(net).O.T
    out['iidR'] = rules['iidR'].edited(net).feed(x)@net.O.T
    paired = swap(data.p)[0]
    for arm in ('single', 'tied'):
        edit = rules[arm].edited(net)
        prefix = net if arm == 'single' else edit
        h = prefix.feed(paired.reshape(-1, data.p.shape[1])).reshape(p.h.shape)
        shift = h@edit.R.T-p.r
        t[arm] = shift
        native_h = prefix.feed(x[:, :-1])
        out[arm] = np.maximum(native_h@edit.R.T+x[:, -1, None]*net.a, 0.)@net.O.T
        average = shift.mean(1)
        t[arm+'Mean'] = average
        out[arm+'Mean'] = np.maximum(z+average[data.owner], 0.)@net.O.T
        if arm == 'tied':
            t['tiedDiff'] = shift-average[:, None]
            out['tiedDiff'] = np.maximum(z+t['tiedDiff'][data.owner, data.order], 0.)@net.O.T
            t['tiedBox'] = np.clip(average, -p.box, p.box)
            out['tiedBox'] = np.maximum(z+t['tiedBox'][data.owner], 0.)@net.O.T
    for name in ('M', 'F'):
        f = later.get(name, net)
        out[name] = f.feed(x)@f.O.T if name in later else out['W']
    assert set(NAMES) == set(out)
    return out, t, p, z, e, safety


def pair_contrast(logits, y):
    ix = np.arange(len(y))[:, None], np.arange(4)
    return logits[*ix, y]-logits[*ix, y[:, [1, 0, 3, 2]]]


def decisions(out, y, counts):
    q, i, j = counts
    correct = {a: strict(z[:4*q], y[:4*q]) for a, z in out.items()}
    gold = y[4*q:4*q+i]
    winner = {a: z[4*q:4*q+i].argmax(1) for a, z in out.items()}
    return correct, {a: w == gold for a, w in winner.items()}, winner


def stats(net, later, rules, data, seed, known, audit=False):
    q, i, j = data.counts
    out, t, p, z, e, safety = predict(net, later, rules, data, seed)
    y = data.truth()
    assert np.all(y[-j:] == len(net.O)-1)
    target = y[:4*q].reshape(q, 4)
    Z = z[:4*q].reshape(q, 4, -1)
    base = out['W'][:4*q].reshape(q, 4, -1)
    err, score_err = guard(net, data, p, Z, e[:q])
    simple, support, mobile = possible(net, data, p, known, target, Z, base, score_err, safety[:q])
    unverified = ~known[tuple(p.positions[:q].T)]
    joint, success, winner = decisions(out, y, data.counts)
    G = ~joint['W'] & joint['F']
    rank = data.sample_rank()
    histogram = np.bincount(rank, minlength=len(net.O)+1)[1:]
    pp = pair_contrast(base, target).mean(1)
    pending = {}
    bins, packed = {}, {}
    maxdiff = 0.
    for arm in NAMES:
        now, good, pred = joint[arm], success[arm], winner[arm]
        win, right = joint['W'], success['W']
        v = out[arm][:4*q].reshape(q, 4, -1)
        iid = out[arm][4*q:4*q+i]
        hit = out[arm][-j:].argmax(1) == y[-j:]
        margin = pair_contrast(v, target)
        contrast = abs(margin.mean(1)-pp)
        equal = contrast <= 1.e-10*(1.+abs(pp))
        top = v.max(2, keepdims=True)
        tied = (top == v).sum(2) > 1
        ordinary_tie = (iid == iid.max(1, keepdims=True)).sum(1)>1
        case = (v.argmax(2) == target) & ~tied
        assert np.array_equal(case.all(1), now)
        if arm in ('U', 'locked'):
            assert np.all(equal)
            assert np.all(~now | support)
            maxdiff = max(maxdiff, contrast.max())
        s = t.get(arm)
        stable = np.ones(q, bool) if arm == 'W' else np.zeros(q, bool)
        dQ = dI = dDiff = box = 0.
        if s is not None:
            if s.ndim == 2:
                stable = fixed(Z, s[:q], err)
                assert np.all(~stable | equal)
                box = int((abs(s[:q]) <= p.box[:q]).all(1).sum())
            else:
                dDiff = np.mean(((s[:q, 0]-s[:q, 1])*.025/rules['P'].scale)**2)
            dQ = np.mean((s[:q]*.05/rules['P'].scale)**2)
            dI = np.mean((s[q:q+i]*.05/rules['P'].scale)**2)
        logit = 0.
        if arm != 'drop':
            diff = v-base
            logit = np.mean((diff-diff.mean(2, keepdims=True))**2)
        pending[arm] = [
            now.sum(), good.sum(), hit.sum(), case[:, ::2].all(1).sum(), case[:, 1::2].all(1).sum(),
            (now & ~win).sum(), (~now & win).sum(), (good & ~right).sum(), (~good & right).sum(),
            (~right & ~good & (pred != winner['W'])).sum(), G.sum(), (G & now).sum(),
            (G & now & stable).sum(), (G & now & equal).sum(), equal.sum(), (margin>0.).all(1).sum(),
            ((pred == len(net.O)-1) & ~good).sum(), (pred == len(net.O)-1).sum(),
            (good & ~ordinary_tie).sum(), ordinary_tie.sum(), tied.any(1).sum(),
            dQ, dI, dDiff, box, logit]
        assert len(pending[arm]) == len(METRICS)
        bins[arm] = np.bincount(rank[good], minlength=len(net.O)+1)[1:]
        if arm in ('W', 'P', 'U', 'tied', 'rank', 'F'):
            packed[arm] = np.packbits(now)
    meta = [q, i, j, G.sum(), (G & simple).sum(), (G & support).sum(), simple.sum(), support.sum(),
            mobile.sum(), mobile.any(1).sum(), (mobile & (p.box[:q]>0.)).any(1).sum(),
            mobile[:, net.a>0].any(1).sum(), mobile[:, net.a<0].any(1).sum(),
            unverified.sum(), (G & unverified).sum(), score_err.max(), err.max(), maxdiff]
    assert len(meta) == len(META)
    if audit:
        from audit import independent
        independent(net, later, rules, data, seed, out, t, p, known, support)
    return dict(metrics=np.array(list(pending.values())), meta=np.array(meta),
                bins=np.array(list(bins.values())), ranks=histogram,
                joint=np.stack(list(packed.values())), span=spans(net, data, p))


def test(weights, i, rules, group, audit=False):
    net = Net.read(weights[0])
    known = certify_pairs(net)
    later = {}
    if len(weights)>1:
        later['F'] = Net.read(weights[-1])
    if len(weights)>2:
        later['M'] = Net.read(weights[1])
    panels = []
    for rep in range(2):
        seed = ROOT+i+((270+rep*50) if group == 'dev' else (2000+rep*1000))
        data = Data(seed, SMALL if group == 'S' else TEST, len(net.O))
        row = stats(net, later, rules, data, seed, known, audit=audit or group=='dev')
        panels.append(row)
        if group == 'dev':
            print('dev', i, 'panel', rep, 'diagnostics', row['meta'])
    return dict(pairs=known.sum()//2, **{k: np.stack([r[k] for r in panels]) for k in panels[0]})
