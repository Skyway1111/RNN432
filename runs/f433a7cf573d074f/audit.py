"""Replay complete model forecasts from the independent endpoint implementation."""
import numpy as np
from scipy.special import ndtr

from eliminate import LEVEL, SETUP, PER_LINE, integrate, rule, solve
from study import PRIMARY, read_forecasts, suite
from verify import direct


def terminal_work(w, z, slots):
    """Independent closed count for the k=9 lines, including early exits."""
    i, j, k = slots
    assert k == 9
    c = np.zeros(16)
    nz = 0
    for x in z[:k]:
        h = np.maximum(0., c+w.Wi*x)
        nz += np.count_nonzero(h)
        c = w.Wh @ h
    u = z[k]
    h = c+u*w.Wi
    active = np.count_nonzero(h > 0)
    roots = -c/w.Wi
    roots = roots[(roots > u) & (roots < 4.)]
    swaps = np.triu(roots[:, None] > roots[None, :], 1).sum()
    edge = np.sort(np.r_[u, roots, z[j], z[i], np.inf])
    nr, pieces = len(roots), len(edge)-1
    common = 32 + 33 + 14*nr + swaps + 8*pieces + 11*(pieces-1) + 10*nr + 15
    for left, right in zip(edge[:-1], edge[1:]):
        mid = min(4., (left+right)/2)
        mask = c+w.Wi*mid > 0.
        q = j if left < z[j] else k if left < z[i] else i
        y = w.Wo @ ((c+w.Wi*left)*mask)
        dy = w.Wo @ (w.Wi*mask)
        lo, hi = 0., right-left
        for g in range(10):
            if g == q:
                continue
            common += 4
            coeff = dy[q]-dy[g]
            gap = y[g]-y[q]
            if coeff > 0:
                lo = max(lo, gap/coeff)
            elif coeff < 0:
                hi = min(hi, gap/coeff)
            elif gap > 0 or (gap == 0 and g < q):
                break
            if lo >= hi:
                break
        else:
            common += 26
    return common+32*k+16*nz+32+20*active, common+272*k+320, nr, pieces


def replay():
    cases = list(suite())
    data = read_forecasts()
    held = np.flatnonzero((data["group"] == "low") & (data["copy"] == 0))
    maxima = np.zeros(4)
    lines = charged = 0
    for n in PRIMARY:
        x, slots, weights, _, factor = rule(n)
        i, j, k = slots.T
        m = np.arange(len(x))
        s = ndtr(-x[m, k])
        # Independent mass calculation in physical inputs.
        a = ndtr(-x[m, i])/s
        b = ndtr(-x[m, j])/s
        role = np.column_stack([1-b, b-a, a])
        pair = np.array([10*i+j, 10*i+k, 10*k+i]).T
        raw = role*weights[:, None]
        denom = np.zeros((10, 10))
        np.add.at(denom, (pair//10, pair%10), raw)
        trial = weights[:, None]/(denom[pair//10, pair%10]+1/(45*n))
        qtotal = np.zeros(10)
        np.add.at(qtotal, pair%10, role*trial)
        coeff = .1*trial/qtotal[pair%10]
        maxima[0] = max(maxima[0], np.max(abs(factor-coeff)))
        for row in held:
            w = cases[row][-1]
            ans = np.stack([direct(w, z, ix) for z, ix in zip(x, slots)])
            p = np.sum(coeff*ans)
            published = data["both"][row, n-1, 0, 0]
            fast = solve(w, n*LEVEL)
            dense = solve(w, n*LEVEL, sparse=False)
            assert fast[0] == published
            native = integrate(w, x, slots)
            assert SETUP+PER_LINE*len(x)+native[:, 3].sum() == data["both"][row, n-1, 0, 1]
            terminal = np.flatnonzero(k == 9)
            check = [terminal_work(w, x[t], slots[t]) for t in terminal]
            np.testing.assert_equal(native[terminal, 3:], np.array(check))
            charged += len(terminal)
            # Dense execution may need extra headroom.
            if dense[2][0] != len(x):
                dense_p = np.sum(coeff*integrate(w, x, slots, sparse=False)[:, :3])
            else:
                dense_p = dense[0]
            extended = np.sum(coeff*integrate(w, x, slots, high=8.)[:, :3])
            maxima[1:] = np.maximum(maxima[1:], abs(np.array([p, dense_p, extended])-published))
            lines += len(x)
    print("Independent full replay lines", lines, "forecasts", len(held)*len(PRIMARY))
    print("Terminal line charges, dense costs, root and piece counts independently matched", charged)
    print("Max calibration, endpoint, dense and x=8 errors", maxima)
    assert maxima[:3].max() < 1e-10 and maxima[3] <= 1.35e-4


def check_scores():
    """Recompute all table ratios from integer totals and per-case charges."""
    import csv
    from math import fsum
    from study import ROOT, METHODS
    data = read_forecasts()
    with np.load(ROOT/"observed.npz") as f:
        counts = f["ref"].sum(axis=(1, 3, 4, 5))
    cases = 0
    mx = 0.
    with (ROOT/"scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            cap = int(row["cap"])
            mask = data["group"] == row["group"]
            if row["base"] != "pool":
                mask &= data["base"] == row["base"]
            r = int(cap//900000-1)
            arm = METHODS.index(row["method"])
            errors, full, used = [], [], []
            for i in np.flatnonzero(mask):
                n, h = map(int, counts[i])
                p, c = data["both"][i, r, arm]
                v = h*(n-h)/(n*(n-1))
                errors.append((h-n*p)**2/n**2-v/n)
                full.append(v/(cap//2880))
                used.append(v/(int(c)//2880))
            f = fsum(errors)/fsum(full)
            a = fsum(errors)/fsum(used)
            mx = max(mx, abs(f-float(row["ratio_full"])), abs(a-float(row["ratio_spent"])))
            cases += 1
    print("Recomputed", cases, "rows, largest absolute ratio disagreement", mx)
    assert cases == 2*7*9*8 and mx < 1e-9


def boundary_replay(group):
    from boundary import N, panel, predict, counts, ROOT
    from study import digest, weight_digest
    with np.load(ROOT/"boundary.npz") as z:
        data = dict(z.items())
    assert digest(data) == "6357aeb35ecf41770d22d2d2edac0bc7c4ab8634d6e0dea95477d471365f5390"
    ws = panel(group)
    start = group*len(ws)
    np.testing.assert_equal(data["model"][start:start+len(ws)], [weight_digest(w) for w in ws])
    hit = np.load(ROOT/f"boundary_{group}.npy")
    np.testing.assert_equal(hit[0], counts(ws[0], N, 2087500+start))
    np.testing.assert_equal(predict(ws[:1]), data["both"][start:start+1])
    print("Boundary replay", group, "verified", len(ws), "models, first reference and both methods at all depths")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 2:
        boundary_replay(int(sys.argv[1]))
    else:
        replay()
        check_scores()
