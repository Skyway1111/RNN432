"""Does feedback through the first hidden state choose which comparison survives?

Finding: research/findings/feedback.md
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from az import tiny
from experiments.tiny_forecast import intervals, preflight, score

SEEDS = range(943000, 945048)
CUT = 1536


def design(starts, correction=None):
    f, h = (np.sign(tiny.forecast(starts, feedback=v, correction=correction)[:, :2]) for v in (True, False))
    sides = np.column_stack([f.mean(1), h.mean(1)])
    unit = np.where((f != h).sum(1) == 1, (f != h).argmax(1), -1)
    return sides, unit


def train(args):
    seed, start, j = args
    release = [[0, 0], [CUT, CUT]]
    if j >= 0:
        release.extend((CUT*np.eye(2, dtype=np.int32))[[j, 1-j]])
    weights = np.repeat(start[None], len(release), 0)
    path = tiny.train(weights, seed+3100000, release=release)
    return np.stack([score(v) for v in path[-1]])


def check():
    """Direct comparison to an untied first input in the computation graph."""
    preflight()
    release = np.array([[0, 0], [64, 64], [64, 0], [0, 64]])
    for seed in SEEDS[:3]:
        starts = np.repeat(tiny.initial(seed)[None], 4, 0)
        path = tiny.train(starts, seed+3100000, 128, release)
        w = torch.nn.Parameter(torch.tensor(path[0]))
        opt = torch.optim.AdamW([w], weight_decay=.001)
        err = 0.
        data = np.random.default_rng(seed+3100000).normal(size=(128, 2, 1024))
        for t, (x, y) in enumerate(torch.from_numpy(data)):
            opt.param_groups[0]["lr"] = .04/np.sqrt(2)*t/16384*.01**(2*t/2**20)
            opt.zero_grad()
            a = w[:, :2]
            b = torch.where(torch.from_numpy(release) > t, a.detach(), a)
            prev = torch.relu(b[:, None]*x[:, None])
            h = torch.relu(prev @ w[:, 2:6].reshape(-1, 2, 2).transpose(1, 2) + a[:, None]*y[:, None])
            z = h @ w[:, 6:].reshape(-1, 2, 2).transpose(1, 2)
            (4*torch.nn.functional.cross_entropy(z.reshape(-1, 2), (y < x).long().repeat(4))).backward()
            opt.step()
            err = max(err, abs(w.detach().numpy()-path[t+1]).max())
        assert err < 1e-12, err
        print("torch max error, four arms 128 steps", seed, err)


def report(starts, expected, unit, both, local):
    y, tie, accuracy = both.transpose(2, 0, 1)
    flag = expected[:, 0] != expected[:, 1]
    changed = y[:, 0] != y[:, 1]
    hit = y == expected
    exact = hit.all(1)
    for name, group in [("flagged", flag), ("other", ~flag)]:
        print(name, "N", group.sum(), "changed", changed[group].sum(), "both correct", exact[group].sum())
    intervals({"correct baseline": hit[:, 0], "correct detached": hit[:, 1],
               "both correct": exact, "any change": changed,
               "became bilateral": (y[:, 0] != 0) & (y[:, 1] == 0),
               "became one-sided": (y[:, 0] == 0) & (y[:, 1] != 0),
               "change in tie mass": tie[:, 1]-tie[:, 0],
               "change in accuracy": accuracy[:, 1]-accuracy[:, 0]}, seed=943)
    intervals({"switch on flagged": changed[flag], "exact switch": exact[flag]}, seed=944)
    intervals({"switch on other": changed[~flag]}, seed=945)

    selected = unit >= 0
    assert np.all(selected == ((expected[:, 0] == 0) != (expected[:, 1] == 0)))
    answer = local[:, :, 0]
    switch = changed[selected]
    matched = (answer == expected[selected, 1:2]) & hit[selected, :1]
    same = (answer == y[selected, 1:2])[switch]
    print("predicted single sign change", selected.sum(), "by unit", np.bincount(unit[selected]))
    print("also observed a switch", switch.sum(), "reproduced by target, other", same.sum(0))
    print("ordered hits among all selected, target and other", matched.sum(0))
    intervals({"signed target": matched[:, 0], "signed other": matched[:, 1],
               "target minus other": matched[:, 0].astype(float)-matched[:, 1],
               "target changes support": answer[:, 0] != y[selected, 0],
               "other changes support": answer[:, 1] != y[selected, 0]}, seed=946)
    print("Exploratory forecasts, baseline correct, detached correct, both, flagged, correct switches")
    for mode in (None, "quadratic", "sector", "radial"):
        p, _ = design(starts, mode)
        valid = p == y
        group = p[:, 0] != p[:, 1]
        print(mode, *valid.sum(0), valid.all(1).sum(), group.sum(), valid[group].all(1).sum())


def run(seeds):
    starts = np.stack([tiny.initial(s) for s in seeds])
    expected, unit = design(starts)
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(train, zip(seeds, starts, unit)))
    report(starts, expected, unit, np.stack([v[:2] for v in rows]), np.stack([v[2:] for v in rows if len(v) > 2]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
    print(f"CPU FP64 {SEEDS}, data PCG64 seed+3100000 B=1024, detach first {CUT} updates through h1")
    run(SEEDS)
