"""Strict reversals, conditional choices and final-step gate interventions, CPU FP64."""
import resource
import sys
import time

import numpy as np
from az.model import W
from experiments.reversal import cases, measure, advance
from spec import ARMS, CACHE, FIRST, HERE, PILOT, PIVOTS, SPLIT, STOP, SWITCH, TEST, TIMES

CORE = 'R10 pair H L old2H oldML lastH lastL positiveI I G receiver Ii bound gain gap align'.split()
EXTRA = 'R9 pair9 H9 L9 Rcut Rsham Rextra acc iidH middle iidL tie'.split()
FIELDS = CORE + EXTRA
SIGN = np.array([[1., -1.], [-1., 1.]])[:, :, None, None]


def unpack(arr):
    row = arr.astype(np.float64)
    return W(row[:16], row[16:272].reshape(16,16), row[272:].reshape(10,16))


def values(logits, y):
    return np.take_along_axis(logits, y[..., None], axis=-1)[..., 0]


def strict(logits, chosen):
    return (logits >= chosen[..., None]).sum(-1) == 1


def joint(logits, target, weights):
    return weights @ strict(logits, values(logits, target)).all((0, 1))


def panel(seed, n):
    q = cases(9, 1, seed, n)
    weight = q.mass.min(0)
    weight /= weight.sum()
    branch = q.mass / q.mass.sum(1, keepdims=True)
    return q, weight, branch


def iid(seed):
    x = np.random.default_rng(seed).normal(size=(65536, 10))
    y, top = x.argsort(1)[:, -2:].T
    return x, y, (top == 9, y == 9, (top != 9) & (y != 9))


def summarize(w, sample, ordinary=None):
    q, mass, branch = sample
    a, b = q.target[0]
    h8 = advance(w, np.zeros((*q.prefix.shape[:2], 16)), q.prefix[..., :8])
    h9 = np.maximum(h8 @ w.Wh.T + q.prefix[..., 8:] * w.Wi, 0)
    f = np.maximum((h9 @ w.Wh.T)[:, None] + q.suffix[None] * w.Wi, 0)
    z = f @ w.Wo.T
    target = values(z, q.target)
    other = values(z, q.target[::-1])
    margin = target - other
    ok = strict(z, target)
    r = mass @ ok.all((0, 1))
    pair = mass @ (margin > 0).all((0, 1))
    assert r <= pair + 1e-12

    def acc(wins):
        return (branch * wins.mean(0)).sum(1)

    raw = margin.sum((0, 1))
    pos = raw > 1e-10 * (1 + abs(margin).sum((0, 1)))
    read_sd = w.Wo[:9].std(0)
    i = np.argmax(abs(w.Wi)*read_sd)
    change = (f[0,0,:,i] - f[1,0,:,i]) - (f[0,1,:,i] - f[1,1,:,i])
    read = w.Wo[a,i] - w.Wo[b,i]
    effect = change * read
    cap = abs(read*w.Wi[i]) * (q.suffix[0,:,0] - q.suffix[1,:,0])
    assert np.max(abs(effect)-cap) < 1e-9
    signal = mass @ effect
    bound = mass @ cap
    gain = mass @ abs(effect)
    scale = mass @ abs(margin).sum((0,1))
    out = [r, pair, *acc(ok), *acc(strict(z, other)), *acc(strict(z, z[..., 9])),
           mass @ pos, mass @ raw, signal/bound, i, signal, bound, gain/bound,
           (mass @ raw)/scale, signal/gain if gain else 0.]
    if ordinary is None:
        return out

    # Put the varied input ninth; the former ninth stays last. Relabel its slot.
    h = np.maximum((h8 @ w.Wh.T)[:, None] + q.suffix[None] * w.Wi, 0)
    z9 = np.maximum(h @ w.Wh.T + q.prefix[:, None, :, -1:] * w.Wi, 0) @ w.Wo.T
    y9 = np.where(q.target == 8, 9, q.target)
    m9 = values(z9, y9)
    ok9 = strict(z9, m9)
    out += [mass @ ok9.all((0,1)), mass @ (m9 > values(z9, y9[::-1])).all((0,1)), *acc(ok9)]

    # Remove only i's two-way component; two equal-norm orientation-only shams.
    shift = (change[:, None]/4)*w.Wo[:,i]
    cut = joint(z - SIGN*shift, q.target, mass)
    sham = sum(joint(z + s*SIGN[:, :1]*shift, q.target, mass) for s in (-1, 1))/2
    x, y, subsets = ordinary
    logits = advance(w, np.zeros((len(x), 16)), x) @ w.Wo.T
    hit = strict(logits, values(logits, y))
    out += [cut, sham, sham-cut, hit.mean(), *(hit[subset].mean() for subset in subsets),
            1 - strict(logits, logits.max(1)).mean()]
    assert len(out) == len(FIELDS) and np.isfinite(out).all()
    return out


def check():
    from az.zoo import checkpoint
    from experiments.reversal_gates import audit
    sample = panel(PILOT, 4096)
    q = sample[0]
    for s in range(5):
        w = checkpoint(s, 2**26)
        obs = dict(zip(FIELDS, summarize(w, sample, iid(PILOT+1)), strict=True))
        ref = measure(w, q)
        np.testing.assert_allclose([obs[k] for k in ['H','L','pair','R10','positiveI']],
                                   [ref[j] for j in (0,1,4,5,8)], atol=1e-13)
        _, units, _ = audit(w, q)
        np.testing.assert_allclose([obs['Ii'], obs['I']], [units[obs['receiver']], units.sum()], atol=1e-11)
    print('Archived seeds 0..4 at 2^26, pilot 4096: strict wins match reversal.py; I and Ii match reversal_gates.py')


def evaluate(snapshot, panels, ordinary, repeat=False):
    arr = np.full((len(ARMS), len(TIMES), len(FIELDS)), np.nan)
    for t, step in enumerate(TIMES):
        if repeat and step not in (SWITCH, SWITCH+4096, STOP):
            continue
        for j in range(len(ARMS)):
            if j == 3 and t <= SPLIT:
                arr[j,t] = arr[1,t]
                continue
            stats = summarize(unpack(snapshot[j,t]), panels[int(step==SWITCH)],
                              ordinary if step in PIVOTS else None)
            arr[j,t,:len(stats)] = stats
    return arr


def score(first, count):
    start = time.monotonic()
    panels = [panel(TEST, n) for n in (16384,65536)]
    again = [panel(TEST+2, n) for n in (16384,65536)]
    x, y = iid(TEST+1), iid(TEST+3)
    for seed in range(first, first+count):
        snapshot = np.load(CACHE / f'{seed}.npy')
        assert snapshot.shape == (len(ARMS), len(TIMES), 432)
        assert np.array_equal(snapshot[3,:SPLIT+1], snapshot[1,:SPLIT+1])
        base = evaluate(snapshot, panels, x)
        extra = evaluate(snapshot, again, y, True)
        np.save(CACHE / f'score{seed}.npy', np.stack((base, extra)))
        elapsed = time.monotonic()-start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f'CPU score seed {seed} elapsed={elapsed:.3f}s RSS_peak={rss:.1f}MiB', flush=True)
        assert rss < 1900


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'score':
        score(*map(int, sys.argv[2:4]))
