"""How much accuracy comes from revising the relative chances of the two earlier leaders?
Finding: research/findings/teaching.md
"""
import numpy as np
from scipy.special import ndtr

from az.model import load
from az.zoo import SEEDS, SEQS, checkpoint
from experiments.reversal import advance

COUNT = 65536


def energy(k, u):
    """Expected squared projection of the next posterior update on the two leaders' contrast."""
    def m(a):
        return k / (k + a)

    def r(a):
        return (k - 1) / (k - 1 + a)

    def d(a):
        return m(a) - m(a + 1)

    t = 2 * u
    a = u**2 * d(t-1) - 2*u*(u-1) * d(t-2) + (u-1)**2 * d(t-3)
    b = m(t-1) * r(t-1) - m(t) * r(t)
    cross = 2 * r(u) * (u*d(t-1) - (u-1)*d(t-2))
    return (a + b + cross) / 2


def contrasts(x):
    """Each column of the final axis is one update, starting at input three."""
    z = ndtr(x)
    count, n = x.shape
    rows = np.arange(count)
    b, a = z[:, :2].argsort(1).T
    out = np.zeros((count, n, n-2))
    for k in range(2, n):
        m, s, v = z[rows, a], z[rows, b], z[:, k]
        u = n-k
        hi = m**(u-2) * (u*m - (u-1)) if u > 1 else 1
        change = hi * ((v > m) - (1-m)) - s**(u-1) * ((v < s) - s)
        out[rows, a, k-2] = change / 2
        out[rows, b, k-2] = -change / 2
        b = np.where(v > m, a, np.where(v > s, k, b))
        a = np.where(v > m, k, a)
    return out


def predict(w, x):
    h = advance(w, np.zeros((len(x), len(w.Wi))), x)
    return (h @ w.Wo.T).argmax(1)


def observed(z, unseen):
    """Bayes probabilities for the observed positions, given only their quantiles."""
    top = z.argsort(1)
    i = np.arange(len(z))
    m = z[i, top[:, -1]]
    p = np.zeros_like(z)
    p[i, top[:, -1]] = unseen * (1-m) * m**(unseen-1)
    if z.shape[1] >= 2:
        p[i, top[:, -2]] = z[i, top[:, -2]]**unseen
    return p


def profile(size, seed):
    d, n = size
    x = np.random.default_rng(seed).normal(size=(COUNT, n))
    y = x.argsort(1)[:, -2]
    i = np.arange(COUNT)
    v = contrasts(x)
    power = np.array([energy(k, n-k) for k in range(2, n)])
    total = power.sum()
    print(f"size={size} seed={seed} exact_pair={total:.7f} rest={1-1/n-total:.7f}")
    print("per step", power, "empirical", (v**2).sum(1).mean(0))
    print("model log2seq accuracy pair rest pair-rest SE pair_by_step")

    def score(name, t, pred):
        correct = (pred == y).astype(float)
        parts = v[i, pred]
        pair = parts.sum(1)
        other = (correct - 1/n - pair) / (1 - 1/n - total)
        vals = [correct.mean(), pair.mean()/total, other.mean()]
        diff = pair/total - other
        vals += [diff.mean(), diff.std()/np.sqrt(COUNT), *(parts.mean(0)/power)]
        print(name, t, *(f"{a:.5f}" for a in vals))

    score("perfect", "-", y)
    for k in range(2, n):
        best = observed(ndtr(x[:, :k]), n-k).argmax(1)
        score("fixed-cut", k, np.where(y < k, best, y))
    for j in SEEDS:
        for t in SEQS:
            score(f"s{j}", t.bit_length()-1 if t else 0, predict(checkpoint(j, t, size), x))
    if n == 10:
        score("example", "-", predict(load("example"), x))


def late_gain(seed):
    x = np.random.default_rng(seed).normal(size=(COUNT, 10))
    order = x.argsort(1)
    v = contrasts(x)[:, :, -1]
    i = np.arange(COUNT)
    before, after = (predict(checkpoint(2, 2**t), x) for t in (26, 27))
    gain = (after == order[:, -2]).astype(float) - (before == order[:, -2])
    pair = v[i, after] - v[i, before]
    last = (x > x[:, -1:]).sum(1).clip(max=2)
    print(f"s2 2^26 to 2^27 seed={seed} accuracy_gain last_pair_gain residual, mean ± SE")
    for name, keep in [("total", True), ("last_max", last == 0), ("last_second", last == 1), ("lower", last == 2)]:
        print(name, *(f"{a.mean():.6f}±{a.std()/np.sqrt(COUNT):.6f}" for a in [keep*gain, keep*pair, keep*(gain-pair)]))


def early_late(x):
    power = np.array([energy(k, 10-k) for k in range(2, 10)])
    v = contrasts(x) / power
    return v[:, :, :4].mean(2) - v[:, :, -2:].mean(2)


def controls(fit, test):
    train = np.random.default_rng(fit).normal(size=(COUNT, 10))
    rng = np.random.default_rng(test)
    x = rng.normal(size=train.shape)
    i = np.arange(COUNT)
    rank0 = (-train).argsort(1).argsort(1)
    order = (-x).argsort(1)
    y = order[:, 1]
    value = early_late(x)
    perm = rng.random(x.shape).argsort(1)
    moved = early_late(x[i[:, None], perm])[i[:, None], perm.argsort(1)]
    by_rank = value[i[:, None], order].mean(0)
    windows = []
    for k in range(1, 10):
        p = observed(ndtr(x[:, -k:]), 10-k)
        guess = np.column_stack([(1-p.sum(1))/(10-k), p]).argmax(1)
        pred = np.where(guess == 0, 0, 9-k+guess)
        windows.append([(pred == y).mean(), value[i, pred].mean()])
    acc, recent = np.array(windows).T
    assert (np.diff(acc) > 0).all()
    print(f"2^22 fit={fit} test={test} steps 3–6 minus 9–10")
    print("seed accuracy observed recent rank carried observed-carried SE")
    for j in SEEDS:
        w = checkpoint(j, 2**22)
        pred = predict(w, x)
        hit = (pred == y).mean()
        assert acc[0] <= hit <= acc[-1]
        rank = by_rank[rank0[i, predict(w, train)]].mean()
        raw, carried = value[i, pred], moved[i, pred]
        diff = raw - carried
        vals = hit, raw.mean(), np.interp(hit, acc, recent), rank, carried.mean(), diff.mean(), diff.std()/np.sqrt(COUNT)
        print(j, *(f"{a:.5f}" for a in vals))


def conditional(seed):
    """Keep the chosen slot and value, progressively fix the locations of the leaders."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(COUNT, 10))
    i, pos = np.arange(COUNT), np.arange(10)
    rank = (-x).argsort(1).argsort(1)
    pred = np.array([predict(checkpoint(j, 2**22), x) for j in SEEDS])
    raw = early_late(x)[i, pred]
    noise = rng.random((4, *x.shape))
    print(f"2^22 seed={seed} four permutations per input, observed minus shuffled")
    print("top_fixed model observed residual SE")
    for k in (0, 2, 3):
        shuffled = np.zeros_like(x)
        for j in pos:
            keep = (pos == j) | (rank < k)
            dest = np.where(keep, pos, pos + 10).argsort(1).argsort(1)
            for draw in noise:
                src = np.where(keep, pos, draw + 10).argsort(1)
                indices = src[i[:, None], dest]
                assert (keep <= (indices == pos)).all()
                shuffled[:, j] += early_late(x[i[:, None], indices])[:, j] / len(noise)
        for j, v in enumerate(raw - shuffled[i, pred]):
            print(k, j, f"{raw[j].mean():.5f} {v.mean():.5f} {v.std()/np.sqrt(COUNT):.5f}")


if __name__ == "__main__":
    print(f"NumPy Gaussian inputs, {COUNT} independent sequences per size and seed, log2seq 0 = initialization")
    for size in ((4, 3), (16, 10)):
        profile(size, 806764)
    for seed in (806764, 806765):
        late_gain(seed)
    controls(806764, 806766)
    conditional(806769)
