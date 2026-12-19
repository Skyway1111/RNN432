"""Follow up every native precision change to the paid schedule and large prediction differences."""

import flow
import numpy as np
import replay
from panels import CAPS, NAMES, SCALE, cohort, unpack
from score import archive


def average(pr, f, n):
    up = f[:n, 13].astype(bool).repeat(2)
    z = pr[: 2 * n].astype(float)
    return (2 * z[~up].mean() + z[up].mean()) / 3


def thresholds(a, f, r):
    y = replay.knots(a, f)[0]
    p, q = replay.positions(f)
    i = np.arange(len(q))
    actual = y[i, :, q]
    spread = np.ptp(y, axis=2)
    y[i, :, q] = -np.inf
    lead = (actual - y.max(2)) / spread
    level = np.where((f[:, 13].repeat(2) == 0) & (p < q), 0.5, 1.0) * r[0, 8]
    watch = np.where(p == 9, np.inf, np.abs(lead[:, 0] - level))
    follow = np.abs(lead[:, 1] - np.float32(0.01))
    return np.stack((np.abs(lead).min(1), watch, follow), axis=1)


def review():
    z = archive("forecast")
    w = cohort()
    c, v = z["counters"], z["wide"]
    y = z["y"]
    gap = y[..., 0] - y[..., z["methods"].tolist().index("wide")]
    changed = (c != v).any(-1)
    stop = c[..., 3:5].sum(-1) != v[..., 3:5].sum(-1)
    select = changed | (np.abs(gap) > 1e-4)
    print(
        "Precision replays, work-path, length, max and RMS prediction change",
        int(select.sum()),
        int(changed.sum()),
        int(stop.sum()),
        np.abs(gap).max(),
        np.sqrt(np.mean(gap**2)),
    )
    print(
        "Below, signed float32 minus wide, common-prefix contribution, lengths, "
        "wide-NumPy error, nearest normalized distance to a tie, watch or follow boundary."
    )
    values = []
    for idx in np.argsort(-np.abs(gap).ravel()):
        h = np.unravel_index(idx, gap.shape)
        if not select[h]:
            continue
        b, s, j, k = map(int, h)
        B = int(CAPS[k])
        f, r = flow.geometry(2 << k)
        a = w[b, s, j]
        _, c32, p32 = flow.eval_set(a, f, r, B, rays=True)
        n32 = c32[3] + c32[4]
        m64, c64, p64 = replay.solve(unpack(a), f, r)[0](B)
        n64 = c64[3] + c64[4]
        common = min(n32, n64)
        err = abs(m64 - y[h][z["methods"].tolist().index("wide")])
        np.testing.assert_array_equal(c64, v[h])
        np.testing.assert_array_equal(c32, c[h])
        assert err < 2e-12
        shift = average(p32, f, common) - average(p64, f, common)
        if len(values) < 8:
            dist = thresholds(unpack(a), f[:common], r)
            print(NAMES[b], SCALE[s], j, B, f"{gap[h]:.9g} {shift:.9g}", n32, n64, f"{err:.3g}", dist.min(0))
        values.append([err, shift, gap[h] - shift])
    if values:
        print("Max absolute replay discrepancy, common and cutting effects", np.abs(values).max(0))


if __name__ == "__main__":
    review()
