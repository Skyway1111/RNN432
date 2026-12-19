"""Paired inference. The training start, including all its shared reference draws, is one block."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results/experiments"
LEVEL = np.array([1, 4, 16, 64])
CAP = 2160000 * LEVEL
N = 2**22
NREP = 20000


def rng(*key):
    assert 5190000 <= key[0] <= 5199999
    return np.random.Generator(np.random.PCG64(key))


def truth(direction, ids):
    with np.load(RESULTS / "gap_lines.npz") as f:
        return f["hits"][direction].transpose(1, 0, 2)[ids].astype(float) / (N // 2)


def loss(y, halves):
    # Shape is [start, layout, cap, scale, rule]. Independent half-products
    # and the unbiased finite-N variance correction agree in expectation.
    left, right = np.moveaxis(halves[:, None, None, :, None, :], -1, 0)
    ref = (left + right) / 2
    v = ref * (1 - ref) / (1 - 1 / N)
    errors = y - ref
    mse = errors**2 - v / N
    cross = (y - left) * (y - right)
    np.testing.assert_allclose(cross, errors**2 - ((left - right) / 2) ** 2, atol=3e-16)
    iid = v / (CAP[None, None, :, None, None] // 2880)
    return mse, cross, iid, errors


def resample(x, seed):
    count = len(x)
    # Explicit draws with replacement, then convert to counts to retain pairing.
    idx = rng(seed).integers(count, size=(NREP, count))
    w = np.bincount((idx + count * np.arange(NREP)[:, None]).ravel(), minlength=NREP * count)
    w = w.reshape(NREP, count) / count
    z = (w @ x.reshape(count, -1)).reshape(NREP, *x.shape[1:])
    return x.mean(0), z


def band(a, b):
    sd = b.std(0, ddof=1)
    assert np.all(sd > 0)
    span = np.abs(b - a) / sd
    q = np.quantile(span.reshape(len(b), -1).max(1), .95)
    return np.stack((a, a - q * sd, a + q * sd), -1)


def show(a, names):
    """Print a single simultaneous family over all supplied entries."""
    assert a.shape[-2:] == (len(names), 3)
    if a.ndim == 2:
        for name, (m, lo, hi) in zip(names, a):
            print(f"{name} {m:.6f} [{lo:.6f},{hi:.6f}]")
        return
    for j, name in enumerate(names):
        for s in range(2):
            print(name, (.002, .004)[s], " ".join(
                f"{m:.6f}[{lo:.6f},{hi:.6f}]" for m, lo, hi in a[:, s, j]))


def archive():
    with np.load(RESULTS / "conditional_integral.npz") as f:
        u = f["values"]
    assert u.shape == (160, 4, 4, 2, 12)
    halves = truth(1, np.arange(32, 192))
    m, alt, v, errors = loss(u[..., :6], halves)
    n = 240 * LEVEL[None, None, :, None]
    penalty = u[..., 6:8] / n[..., None]
    z = np.concatenate([m, penalty, np.broadcast_to(v, m[..., :1].shape)], -1).mean(1)
    mu, sim = resample(z, 5198000)

    def contrasts(x):
        r = x[..., :8] / x[..., 8:]
        return np.concatenate([r, r[..., [2]] - r[..., [3, 4, 1, 0]], r[..., [7]] - r[..., [6]]], -1)

    a, b = map(contrasts, (mu, sim))
    print("#2160 independent scoring, #2141 families, 20k start bootstraps PCG64 5198000")
    print("160 starts 2160032..2160191 direction 1, four layouts each, paired .002 and .004")
    print("Rows follow 2.16/8.64/34.56/138.24M then sigma, ratios of pooled means")
    print("raw single joint eight lattice unconstrained one-X eight-X")
    print(a[..., :8].reshape(-1, 8).round(7))
    for ix, labels in [([2], ["joint"]), ([7, 12], ["penalty8", "penalty8-minus-1"]),
                       ([8, 9], ["joint-eight", "joint-lattice"]), ([10], ["joint-single"]),
                       ([11], ["joint-raw"])]:
        out = band(a[..., ix], b[..., ix])
        show(out, labels)
        print("upper<0 count per contrast", (out[..., 2] < 0).sum((0, 1)))
    d = np.max(np.abs((m-alt).mean((0, 1)) / v.mean((0, 1))))
    print("Max reference half-product shift in ratios", d)
    print("Max shift in paired differences", np.max(np.abs(
        ((m - m[..., :1]) - (alt - alt[..., :1])).mean((0, 1)) / v.mean((0, 1)))))
    print("Reference RMS SE", np.sqrt(v[:, 0, 0, :, 0].mean(0) * 750 / N))
    print("Maximum absolute signed bias by method", np.abs(errors.mean((0, 1))).max((0, 1)))
    print("Reference correction iid units by cap", (CAP // 2880) / N)
    cap = CAP[None, None, :, None]
    stopped = u[..., 9] < n
    assert np.array_equal(stopped, u[..., 8] > cap)
    work = np.minimum(u[..., 8], cap)
    paid = np.mean(v[..., 0] * (cap // 2880) / (work // 2880), axis=(0, 1))
    print("Joint adjusted at actual work", (m[..., 2].mean((0, 1)) / paid).round(6))
    print("Joint stops by budget and scale", stopped.sum((0, 1)))
    print("Affected starts", np.flatnonzero(stopped.any((1, 2, 3))) + 2160032)
    print("Joint mean paid fraction, max uncapped active, max reported dense, min completion",
          (work/cap).mean(), (u[..., 8]/cap).max(), (u[..., 10]/cap).max(), (u[..., 9]/n).min())
    k = np.repeat(np.arange(2, 10), np.arange(2, 10) * np.arange(1, 9))
    eight = 2048 + LEVEL * (720 + 304 + 288*(k-2) + 8*(240 + 288*(9-k))).sum()
    print("Quoted 8 point work, fraction", eight, eight/CAP)
    # Shift rounds only the first cap (720 rows) to a multiple of 32 for panel.choices.
    print("Prior lattice nominal and padded rows", 720*LEVEL, ((720*LEVEL + 31)//32)*32)
    print("Lattice nominal charge and if also pricing padded forwards",
          3000*720*LEVEL, 3000*720*LEVEL + (-720*LEVEL % 32)*2880)
    print("Paired start count with mean loss joint < eight, lattice, single, raw")
    print((z[..., 2:3] < z[..., [3, 4, 1, 0]]).sum(0).reshape(-1, 4))
    print("Widest max-t across all 104 entries, resolved joint vs eight/lattice counts",
          (band(a, b)[..., [8, 9], 2] < 0).sum((0, 1)))


if __name__ == "__main__":
    archive()
