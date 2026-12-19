"""Can a norm-matched rotation of one input weight and its output contrast prevent silent regions?

Finding: research/findings/basins.md
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from az import tiny
from experiments.tiny_forecast import intervals, preflight, q, score

SEEDS = range(260000, 260512)


def edits(w):
    """Opposite quarter turns, with coordinates chosen to preserve total parameter norm."""
    a, _, out = tiny.unpack(w)
    d = out[1] - out[0]
    gap = a - d/2
    rotated = -(a+d)/np.sqrt(2)
    j = np.minimum(abs(rotated), abs(gap[::-1])).argmax()
    result = np.tile(w, (3, 1))
    for row, orientation in zip(result[1:], (-1, 1)):
        direction = orientation*np.sign(rotated[j])*np.sign(gap[j])
        ai, _, oi = tiny.unpack(row)
        ai[j] = -direction*d[j]/np.sqrt(2)
        oi[:, j] = out[:, j].mean() + np.array([-.5, .5])*direction*(np.sqrt(2)*a[j])
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), np.linalg.norm(w), atol=1e-14, rtol=0)
    lengths = np.linalg.norm(result[1:]-w, axis=1)
    np.testing.assert_allclose(lengths[0], lengths[1], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(q(result), [np.sign(gap[j]), 0, np.sign(gap[j])])
    return result


def closure(path, side):
    a = path[:, :2]
    R = path[:, 2:6].reshape(-1, 2, 2)
    return (side*a > 0).all(1) & ((R @ abs(a[:, :, None])) <= 0).all((1, 2))


def verify(w, side, tie):
    if side == 0:
        return
    a, R, out = tiny.unpack(w)
    assert (side*a > 0).all() and (side*(out[1]-out[0]) < 0).all()
    slope = -(R @ abs(a))/abs(a)
    assert min(slope) >= 0
    np.testing.assert_allclose(tie, .5 + np.arctan(min(slope))/(2*np.pi), atol=1e-14, rtol=0)


def report(guess, closed, result):
    print("predicted 0-only, both, 1-only vs observed strict winner support in the same order")
    actual = result[:, 0, 0]
    for v in (1, 0, -1):
        print(v, *(sum((guess == v) & (actual == z)) for z in (1, 0, -1)))
    intervals({"sign rule": guess == actual, "always both": actual == 0,
               "lift": (guess == actual).astype(int) - (actual == 0)}, seed=432)
    selected = result[guess != 0]
    print("arm n two-sided tie_mass accuracy")
    for j, name in enumerate(("original", "target", "sham")):
        support, tie, acc = selected[:, j].T
        print(name, len(selected), sum(support == 0), f"{tie.mean():.8f} {acc.mean():.8f}")
    a, b = selected[:, 1], selected[:, 2]
    intervals({"closed by 2048": closed[guess != 0, 0], "closed at 2048": closed[guess != 0, 1],
               "two-sided target - sham": (a[:, 0] == 0).astype(int) - (b[:, 0] == 0),
               "tie target - sham": a[:, 1] - b[:, 1], "accuracy target - sham": a[:, 2] - b[:, 2]}, seed=432)
    print("one-sided endpoints checked", np.sum(abs(result[:, :, 0]) == 1))


def run(seeds):
    print(f"torch {seeds}, data PCG64 seed+1000000, B=1024, float64 AdamW through {tiny.WARMUP}")
    starts = np.stack([tiny.initial(seed) for seed in seeds])
    guess = q(starts)

    def replay(args):
        seed, init, side = args
        path = tiny.train(edits(init) if side else init, seed+1000000)
        closed = closure(path[:2049, 0], side)
        result = np.full((3, 3), np.nan)
        for j, w in enumerate(path[-1]):
            result[j] = score(w)
            verify(w, *result[j, :2])
        return [closed.any(), closed[-1]], result

    with ThreadPoolExecutor(2) as pool:
        closed, result = map(np.stack, zip(*pool.map(replay, zip(seeds, starts, guess))))
    report(guess, closed, result)


if __name__ == "__main__":
    preflight()
    run(SEEDS)
