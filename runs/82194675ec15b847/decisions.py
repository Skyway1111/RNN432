"""Count ordinary fixes once, by the arrival of the last of the top three."""
import sys

import numpy as np
from scipy.special import ndtr, ndtri

import audit

N = 65536
LABELS = ("mass start end fix break both four other_pre stuck rival pair_product pair_lo pair_hi "
          "start_both end_both start_four end_four stuck_four")


def decisions(ws, idx, n=N):
    rng = np.random.default_rng([5129200+int(idx >= 1000), idx % 1000])
    x = rng.normal(size=(n, 10))
    top = (-x).argsort(1)[:, :4]
    full, ties = audit.predict(ws, x)
    tie_count = ties.sum()
    arrival = top[:, :3].max(1)
    branch = top[:, :3].argmax(1)
    pre, post = full == top[:, 1]
    fix, lose = ~pre & post, pre & ~post
    diff = fix*1. - lose
    # H / middle / L, then actual arrival index 2..9.
    count = np.zeros((3, 8, len(LABELS.split())))
    for z in range(3):
        keep = branch == z
        t = arrival[keep]
        rows = np.arange(len(t))
        table = count[z]
        def acc(v):
            return np.bincount(t-2, weights=v, minlength=8)
        table[:, :5] = np.stack([acc(np.ones(len(t))), acc(pre[keep]), acc(post[keep]),
                                 acc(fix[keep]), acc(lose[keep])], 1)
        if z == 1:
            continue
        a, b, fourth = top[keep][:, [1, 2, 3] if z == 0 else [0, 1, 3]].T
        q = x[keep]
        other = q.copy()
        uniform = rng.random(len(t))
        if z == 0:
            floor, cap = ndtr(q[rows, fourth]), ndtr(q[rows, b])
            other[rows, t] = ndtri(floor+(cap-floor)*uniform)
        else:
            other[rows, t] = -ndtri(ndtr(-q[rows, a])*uniform)
        y = a if z == 0 else b
        alt = b if z == 0 else a
        np.testing.assert_array_equal(y, top[keep, 1])
        panels = np.stack([other, audit.swap(q, a, b), audit.swap(other, a, b)])
        variants = (-panels).argsort(2)
        np.testing.assert_array_equal(variants[:, :, 1], np.stack([alt, alt, y]))
        np.testing.assert_array_equal(variants[:, :, 3], np.broadcast_to(fourth, (3, len(t))))
        pred, tied = audit.predict(ws, panels)
        peer = pred[:, 0] == alt
        quartet = peer & (pred[:, 1] == alt) & (pred[:, 2] == y) & ~tied.any(1) & ~ties[:, keep]
        successful = post[keep].astype(int)
        failed = 1-successful
        d = diff[keep]
        good = peer[successful, rows]
        four = quartet[successful, rows]
        carried = good & peer[failed, rows]
        rival = full[:, keep][failed, rows] == alt
        stuck = carried & rival
        m, _, _, f, loss = table[:, :5].T
        peer0, peer1 = acc(peer[0]), acc(peer[1])
        product = (f*peer1-loss*peer0)/np.maximum(m, 1)
        lower = np.maximum(0, f+peer1-m)-np.minimum(loss, peer0)
        upper = np.minimum(f, peer1)-np.maximum(0, loss+peer0-m)
        values = [acc(d*mask) for mask in [good, four, carried, stuck, rival]]
        assert (lower <= values[0]).all() and (values[0] <= upper).all()
        table[:, 5:] = np.stack([*values, product, lower, upper, acc(pre[keep] & peer[0]),
                                 acc(post[keep] & peer[1]), acc(pre[keep] & quartet[0]),
                                 acc(post[keep] & quartet[1]), acc(d*stuck*four)], 1)
        tie_count += tied.sum()
    assert count[:, :, 0].sum() == n
    np.testing.assert_array_equal(count[:, :, 1:3].sum((0, 1)), (full == top[:, 1]).sum(1))
    return dict(events=count/n, ties=tie_count)


if __name__ == "__main__":
    audit.execute(sys.argv[1], decisions, "decisions")
