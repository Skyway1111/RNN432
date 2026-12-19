"""Independent endpoint verification and exploratory specificity checks for the same rescue."""
import resource
import sys
import time

import numpy as np
import torch as th

from az.model import load, trace
from rescue import C, SEEDS, Swap, calibrate, diff, estimate, interval, norm, pairs, quality, roles, score

START = time.monotonic()


def original_units(name, net, decoder, held, ncal):
    """Rerun the registered test using the library's Torch trace and unscaled weights."""
    w = load(name)
    wi, wh, wo = map(th.from_numpy, w)
    if name == "s1":
        cal = np.random.default_rng(SEEDS[0]).standard_normal((ncal, 10))
        h = trace(w, th.from_numpy(cal))[1][:, 4:9].relu().reshape(-1, 16)
        scale = h.square().mean(0).sqrt()
        f = np.stack([roles(cal, k) for k in range(4, 9)], axis=1).reshape(-1, 4)
        b = th.linalg.lstsq(h/scale, th.from_numpy(f), driver="gelsd").solution
        projection = b @ th.linalg.pinv(b)
        assert np.allclose(b.numpy(), decoder, atol=1e-10)
    for blocked in (False, True):
        c = Swap(net, held, blocked)
        r, d, a, t, pos, gap = held
        r, d = th.from_numpy(r.copy()), th.from_numpy(d.copy())
        i = np.arange(len(r))
        if blocked:
            r[i, pos] = d[i, pos] = d[i, t] + th.from_numpy(gap)
        lr, zr, _ = trace(w, r)
        ld, zd, _ = trace(w, d)
        hr, hd = zr[i, t+1].relu(), zd[i, t+1].relu()
        if name == "example":
            hp = hd.clone()
            hp[:, C] = hr[:, C]
            patch = np.zeros_like(c.delta)
            patch[:, C] = c.delta[:, C]
        else:
            hp = th.relu(hd + ((hr-hd)/scale @ projection)*scale)
            basis = np.linalg.qr(decoder)[0]
            patch = c.delta @ basis @ basis.T
        for j in range(5, 10):
            idx = t + 1 < j
            hp[idx] = th.relu(hp[idx] @ wh.T + d[idx, j, None] * wi)
        lp = hp @ wo.T
        expected = c.replay(np.maximum(c.d + patch, 0))
        err = max(np.max(np.abs((z-z.mean(1, keepdim=True)).numpy()-target))
                  for z, target in ((lp, expected), (ld, c.ld), (lr, c.lr)))
        assert err < 1e-8
        mr, md, mp = (z[i, a]-z[i, t] for z in (lr, ld, lp))
        q = 1 - (mp-mr).square().sum() / (md-mr).square().sum()
        sign = ((md-mp) * (-1 if blocked else 1) > 0).double().mean()
        print(f"raw_Torch {name} blocked={blocked} Q={q:.8f} sign_m={sign:.8f} max_centered_error={err:.2e}")


def primary(name, c, decoder):
    if name == "example":
        u = np.zeros_like(c.delta)
        u[:, C] = c.delta[:, C]
        return u
    basis = np.linalg.qr(decoder)[0]
    return np.maximum(c.d + c.delta @ basis @ basis.T, 0) - c.d


def vectors(c, pooled, by_pos):
    """RMS norm matched per pair, with no test donor direction used by the three controls."""
    u = primary("example", c, None)
    size = norm(u)[:, None]
    yield "matched", u
    for key, v in (("+n6", np.eye(16)[6]), ("pooled", pooled), ("by_pos", by_pos[c.a, c.t])):
        v = v * size
        v = np.where(c.d + v < 0, -v, v)
        assert np.allclose(norm(v), size[:, 0])
        yield key, v


def directions(dev, held):
    d = primary("example", dev, None)
    d /= norm(d)[:, None]
    pooled = d.mean(0)
    pooled /= norm(pooled)
    by_pos = np.zeros((10, 10, 16))
    np.add.at(by_pos, (dev.a, dev.t), d)
    by_pos /= np.maximum(norm(by_pos)[:, :, None], 1e-15)
    print("example exploratory. Same RMS length in C. Reflect infeasible entries. Dev unit mean 7/6/1/8=", pooled[C])
    gains = {}
    grid = np.linspace(0, 1, 101)
    for key, u in vectors(dev, pooled, by_pos):
        loss = [dev.loss(dev.replay(dev.d + gain*u)).mean() for gain in grid]
        gains[key] = grid[np.argmin(loss)]
    print("dev gain by Q", {k:float(v) for k, v in gains.items()})
    ref = {}
    for j, u in vectors(held, pooled, by_pos):
        for scaled in (False, True):
            g = gains[j] if scaled else 1.
            logits = held.replay(held.d + g*u)
            q = score(held, j+f" x{g:.2f}", logits)
            p, r, d = (l.argmax(1) for l in (logits, held.lr, held.ld))
            restore = estimate(((p==r) & (d!=r)).astype(float), (d!=r).astype(float))
            if j == "matched":
                ref[scaled] = q, restore
            else:
                print(f"    matched minus {j} Q={interval(diff(ref[scaled][0], q))} "
                      f"restore={interval(diff(ref[scaled][1],restore))}")

    # A test-time input gap can replace even the donor length.
    fit = dev.g @ norm(primary("example", dev, None)) / (dev.g @ dev.g)
    u = pooled * (fit * held.g[:, None])
    u = np.where(held.d + u < 0, -u, u)
    print(f"  exploratory no test donor for direction or size, pooled unit times {fit:.5f}*g")
    score(held, "pooled_gap", held.replay(held.d + u))


def audit(name, c, decoder):
    u = primary(name, c, decoder)
    lp = c.replay(c.d + u)
    score(c, "matched", lp)
    if name == "example":
        back = c.r - u
    else:
        basis = np.linalg.qr(decoder)[0]
        back = np.maximum(c.r - c.delta @ basis @ basis.T, 0)
    rev = c.replay(back)
    delta = c.margin(rev - c.lr)
    dr, dd, dp = (l.argmax(1) for l in (c.lr, c.ld, rev))
    q = quality((delta - c.md)**2, c.base)
    print(f"  R to D reverse Q={interval(q)} sign_m={interval(estimate(delta>0))} "
          f"restore={(dp[dr!=dd]==dd[dr!=dd]).mean():.4f}")
    low = c.g <= .15
    print(f"  low_gap n={low.sum()} Q={interval(quality(c.loss(lp)[low], c.base[low]))}")


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    nc, nd, nt = (256, 256, 256) if smoke else (8192, 1024, 16384)
    print(f"\nVerification. Torch={th.__version__} CUDA={th.cuda.is_available()} threads={th.get_num_threads()} smoke={smoke}")
    original = pairs(nt, SEEDS[2])
    fresh = pairs(nt, 432405)
    dev = pairs(nd, SEEDS[1])
    for name in ("example", "s1"):
        net, decoder = calibrate(name, nc, SEEDS[0])
        original_units(name, net, decoder, original, nc)
        print(f"{name} exploratory fresh 432405 swaps")
        record = Swap(net, fresh, False)
        audit(name, record, decoder)
        if name == "example":
            directions(Swap(net, dev, False), record)
        print(f"{name} exploratory same history, old maximum=(M+S)/2, only t varies S to M")
        audit(name, Swap(net, fresh, False, only_t=True), decoder)
    print(f"audit CPU_seconds={time.process_time():.3f} wall_after_import={time.monotonic()-START:.3f} "
          f"max_RSS_KiB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}")
