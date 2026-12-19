"""How often must a classifier with additive scores disagree with the stored decisions?

Finding: research/findings/dependence.md
"""
import numpy as np
from scipy.special import gammaincinv, ndtri

from az.model import load
from az.zoo import SEEDS, checkpoint
from experiments.reversal import advance, fixed_error

K, N = 7, 10
STEPS = (20, 22, 24, 26, 27, 30)


def conflicts(left, right, a, b, high, low):
    """Rows share a prefix direction. Columns share a suffix across the two orders."""
    rows, draws = left.shape
    i = np.arange(rows)[:, None]
    both = (left < K) & (right < K) & (left != right)
    edge = K*K*i + K*left + right
    counts = np.bincount(edge[both], minlength=rows*K*K).reshape(rows, K, K)
    opposite = np.minimum(counts, counts.transpose(0, 2, 1)).sum((1, 2)) / (4*draws)
    correct_h = ((left == a) & (right == b) & high).sum(1)
    correct_l = ((left == b) & (right == a) & low).sum(1)
    correct = np.minimum(correct_h, correct_l) / (2*draws)
    fixed = 0
    for z in (left, right):
        ids = (K+1)*i + z.clip(max=K)
        hist = np.bincount(ids.ravel(), minlength=rows*(K+1)).reshape(rows, K+1)[:, :K]
        fixed += (hist.sum(1) - hist.max(1)) / (2*draws)
    assert (correct <= opposite).all() and (opposite <= .25).all() and (opposite <= fixed).all()
    return np.stack([opposite, correct, fixed], 1)


def samples(rng, size, draws):
    i = np.arange(size)[:, None]
    x = rng.normal(size=(size, K))
    length = np.linalg.norm(x, axis=1, keepdims=True)
    x = x/length
    b, a = x.argsort(1)[:, -2:].T[:, :, None]
    mx, sc = x[i, a], x[i, b]
    mate = x.copy()
    mate[i, a], mate[i, b] = sc, mx
    shape = (size, draws, N-K+1)
    latin = (rng.random(shape).argsort(1) + rng.random(shape))/draws
    z = ndtri(latin[:, :, :-1])
    radii = np.sqrt(2*gammaincinv(K/2, latin[:, :, -1]))
    suffix = np.stack([z/length[:, :, None], z/radii[:, :, None]], axis=1)
    high = (suffix > mx[:, None, :, None]).sum(-1) == 1
    low = suffix.max(-1) < sc[:, None]
    return np.stack([x, mate], axis=1), suffix, a, b, high, low


def study(count, draws, seed):
    rng = np.random.default_rng(seed)
    models = {"example": load("example")}
    models.update({f"s{j}@{t}": checkpoint(j, 2**t) for j in SEEDS for t in STEPS})
    values = {name: [] for name in ["truth", *models]}
    tests = len(values)*2*3
    radius = np.sqrt(np.log(tests/.05)/(2*count)) * np.array([.25, .25, 1-1/K])
    print(f"length={N} k={K} prefixes={count} draws={draws} PCG64={seed} simultaneous .95 Hoeffding radii", radius)
    for start in range(0, count, 256):
        size = min(256, count-start)
        prefix, suffix, a, b, high, low = samples(rng, size, draws)

        def rates(p, q):
            return np.stack([conflicts(p[:, u], q[:, u], a, b, high[:, u], low[:, u]) for u in range(2)], 1)

        left = np.where(high, a[:, None], np.where(low, b[:, None], K))
        right = np.where(high, b[:, None], np.where(low, a[:, None], K))
        truth = rates(left, right)
        np.testing.assert_allclose(truth[:, :, 0]*2, truth[:, :, 2])
        values["truth"].append(truth)
        for name, w in models.items():
            h = advance(w, np.zeros((size, 2, len(w.Wi))), prefix)
            final = advance(w, h[:, :, None, None, :], suffix[:, None])
            pick = (final @ w.Wo.T).argmax(-1)
            if start == 0:
                inputs = np.concatenate([np.broadcast_to(prefix[:4, :, None, None, :], (4, 2, 2, draws, K)),
                                         np.broadcast_to(suffix[:4, None], (4, 2, 2, draws, N-K))], -1)
                direct = advance(w, np.zeros((*inputs.shape[:-1], len(w.Wi))), inputs)
                assert np.array_equal(pick[:4], (direct @ w.Wo.T).argmax(-1))
            values[name].append(rates(pick[:, 0], pick[:, 1]))

    print("model fixed-radius conflict / correct / fixed, pooled-radius same, pooled lower limits, pooled-minus-fixed conflict SE")
    for name, blocks in values.items():
        x = np.concatenate(blocks)
        mean = x.mean(0)
        diff = x[:, 1, 0] - x[:, 0, 0]
        row = [*mean.ravel(), *(mean[1]-radius).clip(min=0), diff.mean(), diff.std()/np.sqrt(count)]
        print(name, *(f"{a:.6f}" for a in row))
    print("truth fixed-radius population lower bound", fixed_error(K, N-K)/2)


if __name__ == "__main__":
    study(32768, 64, 754701)
