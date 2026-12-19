"""Held-out transfer, exact prefix matches and independent two-coordinate probes."""
import argparse
import hashlib
from math import sqrt

import numpy as np
import scipy
from scipy.special import ndtr, ndtri
import torch

from az.model import NAMES, W, load, logits
from az.zoo import checkpoint
from state import Head, Pair, answer, gather, run, same, small

N = 65536
TRAIN, TEST = 610320, 610321


def rate(mask):
    """Count, percent and pointwise Wilson 95% interval for independent rows."""
    n, k, z = len(mask), int(mask.sum()), 1.959963984540054
    if not n:
        return "0/0"
    c = (k + z*z/2) / (n + z*z)
    r = z * sqrt(k * (1 - k/n) + z*z/4) / (n + z*z)
    return f"{k}/{n}={100*k/n:.4f}[{100*max(0,c-r):.4f},{100*min(1,c+r):.4f}]"


def delta(a, b):
    d = 100. * (a.astype(float) - b)
    c, r = d.mean(), 1.959963984540054 * d.std(ddof=1) / sqrt(len(d))
    return f"{c:+.4f}[{c-r:+.4f},{c+r:+.4f}]"


def top(x):
    idx = np.argsort(-x, axis=1)[:, :2]
    return Pair(idx, gather(x, idx))


def task(pair, x, t):
    candidates = np.column_stack((pair.val, x[:, t:]))
    q = np.argsort(-candidates, axis=1)[:, 1]
    return np.where(q < 2, pair.pos[np.arange(len(x)), q.clip(max=1)], t + q - 2)


def redraw(x, t, k):
    """Given top k values and positions, other slots are iid normals below the kth value."""
    rng = np.random.default_rng(610322 + 10*t + k)
    ix = np.argsort(-x[:, :t], axis=1)
    cap = gather(x, ix[:, k-1:k])
    rest = ix[:, k:]
    y = x.copy()
    np.put_along_axis(y, rest, ndtri(ndtr(cap) * rng.random(rest.shape)), axis=1)
    assert np.isfinite(y).all() and np.array_equal(y[:, t:], x[:, t:])
    assert np.array_equal(ix[:, :k], np.argsort(-y[:, :t], axis=1)[:, :k])
    assert np.array_equal(gather(x, ix[:, :k]), gather(y, ix[:, :k]))
    return y


def probe(w, train, t):
    h = run(w, train[:, :t])
    return np.linalg.lstsq(np.column_stack((h, np.ones(len(h)))), top(train[:, :t]).val, rcond=None)[0]


def identify(name, w):
    digest = hashlib.sha256(b"".join(a.astype("<f8").tobytes() for a in w)).hexdigest()
    print(name, "SHA256(Wi,Wh,Wo float64 LE)", digest)


def native(x):
    print("M4,3 native and larger comparator (x0,x1), s0 selected on prior development only")
    y = top(x[:, :3]).pos[:, 1]
    for seed in range(5):
        w = small(seed)
        identify(f"s{seed}", w)
        h = Head(w)
        direct = logits([w], torch.from_numpy(x[None, :, :3]))[0].numpy()
        z = h.logits(h.knots(*x[:, :2].T), x[:, 2])
        err = abs(z - (direct - direct[:, :1])).max()
        assert err < 1e-9 and np.array_equal(h.roll(x[:, :3]).pos[:, 1], direct.argmax(1))
        print(f" s{seed} max|hinges-direct|={err:.3g} median={rate(direct.argmax(1)==y)}"
              f" larger={rate(h.larger(x[:, :2])==x[:, :2].argmax(1))}")
    h = Head(small())
    print("s0 signs", h.s, "C", h.C, "D", h.D, sep="\n")
    return h


def conjugate(w):
    p = np.arange(len(w.Wi))[::-1]
    c = np.exp2(2 - p % 5)
    return W(w.Wi[p] * c, w.Wh[np.ix_(p, p)] * c[:, None] / c, w.Wo[:, p] / c)


def measure(n, smoke):
    test_seed = 610319 if smoke else TEST
    train_seed = 610318 if smoke else TRAIN
    print(f"NumPy {np.__version__} SciPy {scipy.__version__} torch {torch.__version__} CPU float64")
    print(f"iid N(0,1) PCG64, test seed={test_seed} n={n} train seed={train_seed} n={n//2}")
    print("redraw seeds 610322+10*t+k, retained k by prefix rank; all zoo checkpoints at 2^30")
    print("Rates % [pointwise 95% Wilson]. Deltas pp [paired normal 95%]. 0-based argmax, first on ties.")
    x = np.random.default_rng(test_seed).normal(size=(n, 10))
    train = np.random.default_rng(train_seed).normal(size=(n//2, 10))
    head = native(x)
    rolled = head.roll(x)
    assert same(rolled, Head(conjugate(small())).roll(x)).all()
    label, roll = top(x).pos[:, 1], rolled.pos[:, 1]
    print("roll vs target", rate(roll == label), "s0 reversed neurons/power-of-two scales identical")
    models = {}
    for name in NAMES:
        w = load(name)
        if name != "example":
            assert all(np.array_equal(a, b) for a, b in zip(w, checkpoint(int(name[1]), 2**30)))
        identify("M16,10 " + name, w)
        y = answer(w, x)
        assert np.array_equal(y, logits([w], torch.from_numpy(x[None]))[0].argmax(1).numpy())
        assert np.array_equal(y, answer(conjugate(w), x))
        models[name] = w, y
        print(f"{name} direct/az.model.logits & conjugation disagreements=0 roll={rate(y==roll)}"
              f" task={rate(y==label)} roll-task={delta(y==roll,y==label)}"
              f" roll matches wrong class={rate((y==roll)[y!=label])}")
    for t in (6, 3, 9):
        print(f"\nCUT t={t}  shared suffix length={10-t}")
        a = head.roll(x[:, :t])
        truth = top(x[:, :t])
        assert np.array_equal(task(truth, x, t), label)
        assert same(rolled, head.roll(x, a, t)).all()
        raw = task(a, x, t)
        print("two tags and values correct", rate(same(a, truth)))
        donors = {k: redraw(x, t, k) for k in (1, 2, 3)}
        for k, donor in donors.items():
            changed = label != top(donor).pos[:, 1]
            print(f" k={k} target changes={rate(changed)}")
            if k >= 2:
                assert not changed.any()
        b = head.roll(donors[2][:, :t])
        match = same(a, b)
        assert same(rolled, head.roll(donors[2], b, t))[match].all()
        print(f" k=2 matched roll state={rate(match)} exclusions={(~match).sum()} matched roll flips=0")
        for name, (w, y) in models.items():
            h = run(w, x[:, :t])
            assert np.array_equal(answer(w, x[:, t:], h), y)
            # Substitute the donor's full hidden state and replay the recipient suffix.
            flips = [answer(w, x[:, t:], run(w, d[:, :t])) != y for d in donors.values()]
            m = flips[1] & match
            print(f" {name} replay_flips=0 k=1,2,3 all-pair class flips", *(rate(f) for f in flips))
            print(f"  k2|match={rate(flips[1][match])} k2&match={rate(m)}"
                  f" unconditional_error_lower_bound_estimate={50*m.mean():.4f}%")
            beta = probe(w, train, t)
            values = h @ beta[:-1] + beta[-1]
            proxy = Pair(a.pos, values)
            r2 = 1 - ((values-truth.val)**2).sum(0) / ((truth.val-truth.val.mean(0))**2).sum(0)
            pred = task(proxy, x, t)
            via_head = head.roll(x, proxy, t).pos[:, 1]
            print(f"  OLS R2(M,S)={r2[0]:.5f},{r2[1]:.5f} same tags + exact sort raw={rate(raw==y)}"
                  f" OLS={rate(pred==y)} raw-OLS={delta(raw==y,pred==y)}")
            print(f"  same tags + 32 head OLS={rate(via_head==y)} roll-OLS={delta(roll==y,via_head==y)}"
                  f" oracle tags + exact sort OLS={rate(task(Pair(truth.pos,values),x,t)==y)}")
    print("All registered checks completed. No dropped rows except explicitly counted exact-state mismatches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    measure(512 if args.smoke else N, args.smoke)
