"""Independent replay of the Gaussian counts and primary equal-work comparison."""
import resource
import time

import numpy as np
import torch

from az.model import NAMES, correct, load, noisy
from experiment import BUDGETS, COPIES, HERE, N, NOISE, REPS, SIGMAS, TRUTH, digest
from report import WEIGHTS, ci, mean, mix


def replay(w, i, s):
    rng = np.random.default_rng([TRUTH, i, s])
    hits = []
    for _ in range(N//8192):
        x = torch.from_numpy(rng.standard_normal((1, 8192, 10)))
        hits.append(correct([w], x).sum().item())
    return np.reshape(hits, (2, -1)).sum(1)


def check():
    rows, truth, metrics = [], [], []
    for b, name in enumerate(NAMES):
        with np.load(HERE / (name+".npz")) as z:
            assert z["digest"] == digest()
            y, values, stats = z["hits"], z["out"], z["stats"]
        assert np.isfinite(values).all() and np.all(np.diff(values[..., 1], axis=-1) > 0)
        assert np.all((0 <= values[..., 0]) & (values[..., 0] <= 1))
        for group in (slice(1, 3), slice(3, 8), slice(8, 10)):
            np.testing.assert_allclose(stats[:, group].sum(1), stats[:, 0], atol=1e-12)
        for s, sigma in enumerate(SIGMAS):
            for j, w in enumerate(noisy(load(name), sigma, 4, NOISE+b)):
                np.testing.assert_array_equal(replay(w, b*COPIES+j, s), y[2*j+s])
        metrics.append(stats)
        rows.append(values[:, 1:1+REPS[1]])
        truth.append(y)
    print("PASS torch az.model.correct vs both Gaussian half-counts on first four copies/base/sigma,",
          48*N, "rows. All prediction ranges, nested costs and disjoint residual partitions passed.")
    for s, sigma in enumerate(SIGMAS):
        values = np.concatenate(rows)[s::2]
        a, b = np.concatenate(truth)[s::2].T / (N//2)
        for label, p, n in (("A", a, N//2), ("B", b, N//2), ("full", (a+b)/2, N)):
            mse = []
            for data in values[:, :, :2].transpose(2, 0, 1, 3, 4):
                ops = data[..., 1].mean((0, 1))
                score = ((data[..., 0]-p[:, None, None])**2).mean((0, 1)) - np.mean(p*(1-p))/(n-1)
                mse.append(np.interp(BUDGETS[-1], ops, score, left=np.nan, right=np.nan))
            print("Reference sensitivity sigma", sigma, label, "pooled relabel G/S at", BUDGETS[-1], mse[0]/mse[1])

        attribution(values, np.concatenate(metrics)[s::2], (a+b)/2)


def attribution(values, metrics, p):
    """Post hoc decomposition only. Reuse the frozen estimates, costs and bootstrap."""
    cost = values[..., 1].mean(1)
    risk = ((values[..., 0]-p[:, None, None, None])**2).mean(1) - (p*(1-p)/(N-1))[:, None, None]
    start = np.minimum(*np.triu_indices(10, 1))
    interval = 410 + (9-start)*256 + (10-start)*32
    ops = 36000 + 720*(3040+1200) + 3*1440*interval.mean()
    print("Exploratory attribution on saved statistics only. Full secant all knots n8 under prefix reuse",
          int(ops), "ops on law (diagnostic charge, no equal-work claim).")
    print("base squared_cosine(delta,truth-S) tieWinner_share_of_S_MSE unlocked/S_conditional_MSE "
          "relabel_G/S_same_levels_as_G relabel_S_at_G_levels/S_at_own_levels (product = matched G/S)")
    for j, name in enumerate((*NAMES, "all")):
        sl = slice(j, j+1) if name != "all" else slice(None)
        ids = np.arange(len(values)).reshape(-1, COPIES)[sl].ravel()
        w = WEIGHTS[:, sl].reshape(len(WEIGHTS), -1)/len(ids)
        g = mean(w, metrics[ids, 0])
        c, r = mean(w, cost[ids]), mean(w, risk[ids])
        def at(costs):
            return mix(BUDGETS[-1], costs, r, np.zeros((3, 8)))[0]
        m, s, _ = at(c).T
        same = at(np.broadcast_to(c[:, :1], c.shape))[:, 1]
        print(name, ci(g[:,10]**2/(g[:,9]*g[:,4])), ci((w @ metrics[ids,3,4])/g[:,4]),
              ci(g[:,16]/g[:,4]), ci(m/same), ci(same/s))


if __name__ == "__main__":
    t = time.perf_counter()
    check()
    print("Replay CPU_s wall_s peak_KiB", time.process_time(), time.perf_counter()-t, resource.getrusage(0).ru_maxrss)
