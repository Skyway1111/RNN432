"""Predictions frozen from ARC s0..4 before training."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WARM = 16384
HORIZON = 2**20
ARMS = ("ARC", "fast", "scaled", "cycle")
EARLY = 2048
TIMES = np.array([4096, 8192, WARM])


def schedules():
    t = np.arange(65536)
    decay = .01 * np.maximum(.01 ** (2 * t / HORIZON), .01)
    arc = decay * np.minimum(t / WARM, 1)
    fast = decay * np.minimum(t / 4096, 1)
    scaled = fast.copy()
    scaled[:WARM] *= arc[:WARM].sum() / fast[:WARM].sum()

    # Smooth rise, fall and second rise using the very same multiset of step sizes.
    a = np.arange(0, WARM, 4)
    perm = np.r_[a, a[::-1] + 3, np.column_stack([a + 1, a + 2]).ravel()]
    cycle = arc.copy()
    cycle[:WARM] = arc[perm]
    assert np.array_equal(np.sort(cycle[:WARM]), arc[:WARM])
    rates = np.array([arc, fast, scaled, cycle])
    np.testing.assert_allclose(rates[[0, 2, 3], :WARM].sum(1), arc[:WARM].sum(), rtol=1e-14)
    assert np.all(rates[:, WARM:] == arc[WARM:])
    return rates


def archive():
    raw = ROOT / 'results/experiments'
    rows = (raw / 'shift_reflection.txt').read_text().split('M_16,10')[-1].splitlines()[1:]
    stats = np.loadtxt(rows)
    tail = (raw / 'permutation_exact.txt').read_text().split('columns: 0, 2^20 ... 2^30 sequences)')[-1]
    orders = np.array([line.split(':')[1].split() for line in tail.strip().splitlines()], float)
    steps = (stats[:, 0] / 1024).astype(int)
    assert orders.shape == (5, 12) and steps[1] == 1024
    return steps[1:8], np.array([stats[:, 1:6].mean(1), orders.mean(0), stats[:, 6:].mean(1)])[:, 1:8]


def forecasts(early_acc=None):
    steps, (acc, order, flip) = archive()
    rates = schedules()
    amount = np.cumsum(rates, axis=1)
    log_q = np.log(amount[0, steps - 1])
    # A scalar progress clock. Interpolate within the published ARC trajectory.
    target = np.log(amount[:, TIMES - 1])
    if early_acc is None:
        at = target
    else:
        # Extrapolate the apparent lead in log steps from early Gaussian accuracy.
        ts = np.interp(early_acc, acc, np.log(steps))
        at = np.interp(ts[..., None] + np.log(TIMES / EARLY), np.log(steps), log_q)
    return np.stack([np.interp(at, log_q, series) for series in [order, flip]], axis=-1)


if __name__ == '__main__':
    rates = schedules()
    pred = forecasts()
    print('ARC development steps, accuracy, order, reflection flip')
    for t, v in zip(archive()[0], archive()[1].T):
        print(f'{t:5}', *v)
    print('arm step cum_lr decay_product order flip delta_order delta_flip')
    for j, t in enumerate(TIMES):
        for i, arm in enumerate(ARMS):
            lr = rates[i, :t]
            print(arm, t, f'{lr.sum():.8f} {np.exp(np.log1p(-.001*lr).sum()):.12f}',
                  *[f'{v:.6f}' for v in np.r_[pred[i, j], pred[i, j]-pred[0, j]]])
