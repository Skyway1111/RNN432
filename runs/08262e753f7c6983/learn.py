"""Paired ARC trajectories and block forecasts for the width/length experiment."""

from hashlib import sha256
from time import process_time

import numpy as np
import torch

from az.field import forecast, grid, pack, unpack
from az.zoo import checkpoint, flat, initialize

WIDTHS, LENGTHS = (4, 16), (3, 4, 10)
TIMES = (0, 512, 1024, 2048, 4096, 8192)
FIRST = 952000
SOBOL = 952500


def arms(n):
    return "NLRES" if n == 4 else "NL"


def key(d, n, arm):
    return f"{d}_{n}_{arm}"


def rate(d, arm):
    base = 0.04 / d**0.5
    return (0.01 if d == 4 else 0.02) if arm == "L" else base


def schedule(t):
    return min(1.0, t / 16384) * max(0.01, 0.01 ** (2 * t / 2**20))


def digest(rows):
    h = sha256()
    for name in sorted(rows):
        h.update(name.encode())
        h.update(rows[name].tobytes())
    return h.hexdigest()


def rollout(seed, n, limit=8192, offset=1000000, only=None, stops=TIMES):
    """Share the iid minibatch. Each arm keeps its own weights and Adam moments."""
    data = torch.Generator().manual_seed(seed + offset)
    coins = torch.Generator().manual_seed(seed + 2000000)
    nets = {(d, a): initialize(seed, (d, n)) for d in WIDTHS for a in (only or arms(n))}
    opt = torch.optim.AdamW(
        [{"params": m.parameters(), "lr": rate(*k)} for k, m in nets.items()], weight_decay=0.001
    )
    peaks = [rate(*k) for k in nets]
    snapshots = {k: [flat(m)] for k, m in nets.items()}
    for t in range(limit):
        x = torch.randn(1024, n, generator=data)
        ranks = x.argsort(-1)
        y = ranks[:, -2]
        targets = {"N": y, "L": y}
        if n == 4:
            if t < 2048:
                coin = torch.randint(2, (len(x),), generator=coins).bool()
                targets.update(
                    R=ranks[:, -3], E=torch.where(coin, ranks[:, -3], y), S=torch.where(coin, ranks[:, -1], y)
                )
            else:
                targets.update(R=y, E=y, S=y)
        factor = schedule(t)
        opt.zero_grad(set_to_none=True)
        for ((_, a), (rec, head)), group, peak in zip(nets.items(), opt.param_groups, peaks):
            if a != "N" and t >= 4096:
                continue
            group["lr"] = factor * peak
            _, h = rec(x[..., None])
            torch.nn.functional.cross_entropy(head(h[0]), targets[a]).backward()
        opt.step()
        if t + 1 in stops:
            for (d, a), m in nets.items():
                if t < 4096 or a == "N":
                    snapshots[d, a].append(flat(m))
    out = {key(d, n, a): np.array(v, dtype=np.float32) for (d, a), v in snapshots.items()}
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def train(seed):
    return {name: v for n in LENGTHS for name, v in rollout(seed, n).items()}


def add_teachers(n, horizon=2048):
    """Augment this process's az.field grids with conditional mean supervision."""
    if n != 4:
        return
    for i in range(horizon // 8):
        x, target, _ = grid(n, SOBOL + i)
        r = x.argsort(1)
        y = target["label"]
        target["R"] = np.eye(4)[r[:, -3]] - 0.25
        target["E"] = (y + target["R"]) / 2
        target["S"] = (y + target["max"]) / 2
        for a in ["R", "E", "S"]:
            assert np.array_equal(target[a].sum(1), np.zeros(len(x)))
        k = len(x) // 2
        np.testing.assert_array_equal(target["E"][:k], target["E"][k:])
        np.testing.assert_array_equal(target["S"][:k], -target["S"][k:])
        np.testing.assert_array_equal(target["R"][:k], y[k:])


def predict(seed, n, horizon=2048):
    out = {}
    for d in WIDTHS:
        w = unpack(flat(initialize(seed, (d, n))), d, n)
        for a in arms(n).replace("L", ""):
            out[key(d, n, a)] = forecast(w, "label" if a == "N" else a, [horizon], seed=SOBOL)[0]
    return out


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def batch_forecast(args):
    n, seeds = args
    grid.cache_clear()
    add_teachers(n)
    rows = stack([predict(s, n) for s in seeds])
    grid.cache_clear()
    return rows


def stock(seed, d, n, arm, limit, offset=1000000, mirror=False, peak=None):
    """Independent ungrouped optimizer, using the published scheduler."""
    net = initialize(seed, (d, n))
    if mirror:
        with torch.no_grad():
            net[0].weight_ih_l0.neg_()
    data = torch.Generator().manual_seed(seed + offset)
    coins = torch.Generator().manual_seed(seed + 2000000)
    lr = (0.02 if d == 16 else 0.01) if arm == "L" else 0.04 / np.sqrt(d)
    opt = torch.optim.AdamW(net.parameters(), lr=lr if peak is None else peak, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda j: min(j / 2**14, 1) * max(0.01 ** (2 * j / 1048576), 0.01)
    )
    for i in range(limit):
        x = torch.randn((1024, n), generator=data)
        order = torch.argsort(x, dim=1)
        y = order[:, -2]
        if i < 2048 and arm in "RES":
            other = order[:, -1 if arm == "S" else -3]
            use = torch.randint(0, 2, (1024,), generator=coins) == 1
            y = other if arm == "R" else torch.where(use, other, y)
        # Keep the original label, reversing the rank on -x (including the tie order).
        _, h = net[0]((-x if mirror else x).unsqueeze(2))
        loss = torch.nn.functional.cross_entropy(net[1](h.squeeze(0)), y)
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()
    return flat(net)


def smoke():
    for n in LENGTHS:
        rows = rollout(0, n, limit=9, stops=(9,))
        for d in WIDTHS:
            for a in arms(n):
                np.testing.assert_array_equal(rows[key(d, n, a)][-1], stock(0, d, n, a, 9))
        add_teachers(n, 16)
        assert all(np.isfinite(v).all() for v in predict(0, n, 16).values())
    for size in ((4, 3), (16, 10)):
        for seed in range(5):
            np.testing.assert_array_equal(flat(initialize(seed, size)), pack(checkpoint(seed, 0, size)))
    print("Stock AdamW all 18 arms exact at 9, archive starts s0..4 exact, parity and finite forecasts OK")


def benchmark(seed, steps=256):
    times = []
    for n in LENGTHS:
        tic = process_time()
        rollout(seed, n, limit=steps, stops=(steps,))
        per = (process_time() - tic) / (steps * len(arms(n)) * len(WIDTHS))
        times.append(per * 4096 * (len(arms(n)) + 1) * len(WIDTHS))
    return np.array(times)
