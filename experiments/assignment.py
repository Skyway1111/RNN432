"""Which detector is selected by an early change in learning speed or a late readout swap?
Finding: research/findings/assignment.md
"""
from pathlib import Path
import sys

import numpy as np

from az import field, roles
from experiments import gate_memory

DATA = Path(__file__).resolve().parents[1]/"results/experiments/assignment.npz"
AGES = (1024, 4096, 8192)


def interval(sample, x):
    y = np.asarray(x).reshape(len(x), -1).mean(1)
    lo, hi = np.quantile(sample @ y, [.025, .975])
    return f"{y.mean():.5f} [{lo:.5f}, {hi:.5f}]"


def score(winner, pair):
    x = winner.reshape(len(pair), -1)
    return ((x == pair[:, :1])*1. - (x == pair[:, 1:])).reshape(winner.shape)


def challenge():
    x = gate_memory.gaussian(881602, 4096)
    order = x.argsort(1)
    hi = order[:, -2:]
    rest = np.sort(order[:, :-2], axis=1)
    for top in (hi[:, ::-1], hi):
        yield np.take_along_axis(x, np.column_stack([rest, top]), axis=1)
    yield gate_memory.gaussian(881601, 8192)


def assignment(d):
    n = len(d["seed"])
    np.testing.assert_array_equal(d["seed"], np.arange(881000, 881128))
    rows = np.random.default_rng(881603).integers(n, size=(20000, n))
    sample = np.zeros_like(rows, dtype=float)
    np.add.at(sample, (np.arange(len(rows))[:, None], rows), 1/n)
    x = gate_memory.gaussian(881600, 2048)
    c = np.array([[roles.detector(field.unpack(w, 16, 10), x) for w in start] for start in d["last"].astype(float)])
    np.testing.assert_array_equal(c, d["picks"])
    assert (c >= 0).all()
    for age, pick in [(16384, d["short"]), (65536, c)]:
        print(age, "signed preference, then number changing detector across opposite treatments")
        q = score(pick, d["pair"])
        effect = (q[:, 1::2]-q[:, 2::2])/2
        for name, u, a, b in zip("PSARG", effect.T, pick[:, 1::2].T, pick[:, 2::2].T):
            print(name, interval(sample, u), (a != b).sum())
        print("P minus S", interval(sample, effect[:, 0] - effect[:, 1]))
    print("2048 leverage agrees, threshold error below .1 on eventual detector",
          (d["early"] == c[:, 0]).sum(), (d["error"][np.arange(n), c[:, 0]] < .1).sum())
    print("from initialization at 4096, balanced, iid and initial largest input vs detector at 65536",
          (d["forecast"] == c[:, :1]).sum(0))
    receiver(d)
    for kind, x in zip(("largest ninth", "largest last", "iid"), challenge()):
        pairs = zip(d["last"][:, :3].astype(float), c[:, :3])
        h = np.array([[roles.last_cut(field.unpack(w, 16, 10), x, j) for w, j in zip(start, js)]
                      for start, js in pairs])
        print(kind, "ordinary hit, cut, sham", h[:, 0].mean(0).round(5))
        print("ordinary and P, drop", interval(sample, h[..., 0]-h[..., 1]),
              "excess over sham", interval(sample, h[..., 2]-h[..., 1]))


def receiver(d):
    x = gate_memory.gaussian(882600, 8192)
    other = gate_memory.reflect(x)[0]
    observed = []
    for p in d["last"][:, 0].astype(float):
        w = field.unpack(p, 16, 10)
        c = roles.detector(w, x)
        change = field.states(w, other)[0][-2] - field.states(w, x)[0][-2]
        observed.append((c, np.argmax(w[1][c]**2 * (change**2).mean(0))))
    np.testing.assert_array_equal(observed, d["truth"])
    print("age, hit counts for receiver, largest input, sender given receiver")
    for t, a in zip((4096, 32768, 65536), [*d["before"].transpose(1, 0, 2), d["last"][:, 0]]):
        choices = []
        for p, (c, j) in zip(a.astype(float), observed):
            w = field.unpack(p, 16, 10)
            choices.append([roles.pulse_pair(w)[0] == c, w[0].argmax() == c, roles.pulse_pair(w, c)[1] == j])
        print(t, np.sum(choices, 0))


def exchanges(d, key):
    winners, pair = d[key], d["q"]
    n = len(pair)
    sample = np.random.default_rng(885410).multinomial(n, [1/n]*n, size=20000)/n
    def signed(w):
        return score(w.reshape(n*3, -1), pair.reshape(n*3, 2)).reshape(w.shape)

    def cube(v):
        # Sixteen measured contexts per parameterization. The complement reverses the signed role.
        half = v[..., np.stack([np.arange(16), np.r_[0, 16:31]])]
        return np.concatenate([half, -half[..., ::-1]], -1)

    y = signed(winners)
    g = cube(y)
    predicted = cube(signed(d["predict"]))
    np.testing.assert_array_equal(g[..., 1, 16], y[..., 34])
    print(key, "normalized assignments by swap, vs native at +1024")
    for name, j in [("output", 34), ("gain", 16), ("gain alone", 36), ("moments alone", 37)]:
        print(name, interval(sample, y[:, :, -1, j] != y[:, :, -1, 0]))
    acc = d["acc"][:, :, -1].astype(float)
    for name, j in [("from complement", 30), ("explicit", 34)]:
        print("output accuracy change", name, interval(sample, acc[..., j]-acc[..., 0]))
    print("mean and maximum absolute FP32 accuracy discrepancy",
          np.round([abs(acc[..., 34]-acc[..., 30]).mean(), abs(acc[..., 34]-acc[..., 30]).max()], 6))
    bits = (np.arange(32)[:, None] >> np.arange(5)) & 1
    for step, v in zip((0, 64, 256, 1024), np.moveaxis(g[:, :, :, 1], 2, 0)):
        print(step, "gain, incoming, outgoing, pair, output power",
              ((v @ (1-2*bits)/32)**2).mean((0, 1)).round(5))
    print("forecast pooled across raw and normalized treatments")
    for k, label in enumerate((*AGES, "all")):
        ix = k if k < 3 else slice(None)
        end = g[:, ix, -1]
        hit = predicted[:, ix, -1] == end
        old = g[:, ix, 0] == end
        print(label, "forecast", interval(sample, hit), "persistence", interval(sample, old),
              "gain", interval(sample, hit*1.-old))


def check(d):
    for i, cut in enumerate(d["cut"].astype(float)):
        for k, state in enumerate(cut):
            pair = d["q"][i, k]
            w = field.unpack(state[0], 16, 10)
            x = gate_memory.gaussian(885401, 1024)
            np.testing.assert_array_equal(roles.candidates(w, x)[:2], pair)
            swapped = roles.exchange(state, pair)
            np.testing.assert_allclose(roles.exchange(swapped, pair), state, atol=1e-12)
            np.testing.assert_array_equal(swapped[:, :272], state[:, :272])
            x = gate_memory.gaussian([885402, i, k], 2048)
            for block, flat in zip((0, 34), d["endpoint"][i, k]):
                got = roles.detector(field.unpack(flat.astype(float), 16, 10), x)
                assert got == d["winner"][i, k, -1, block]
    print("Checked 288 pairs, readout swaps and 576 detector assignments.")


def replay(d, index, long):
    """Replay both treatments on one full pair of trajectories with the original CPU optimizer."""
    import torch
    from az import zoo
    from experiments import balanced_field

    torch.set_num_threads(1)
    if long:
        seed = int(d["seed"][index])
        net = zoo.initialize(seed)
        step, grid = balanced_field.batches("P")
        guess = field.forecast(field.unpack(zoo.flat(net), 16, 10), "N", [3072, 4096],
                               seed=0, block=step, design=grid)
        x = gate_memory.gaussian(877060, 1024)
        selected = [roles.candidates(field.unpack(w, 16, 10), x) for w in guess]
        pair = d["pair"][index]
        np.testing.assert_array_equal(selected[0][:2], pair)
        assert selected[1][0] == d["forecast"][index, 0]
        rng = torch.Generator().manual_seed(seed+1000000)
        states = [zoo.training(m) for m in (net, zoo.initialize(seed))]
        a = torch.zeros(16, 1)
        r = torch.zeros(16, 16)
        j, k = pair
        a[j], a[k], r[j], r[k] = 1., -.5, -.5, 1.
        r.fill_diagonal_(0.)
        for t in range(65536):
            x = torch.randn(1024, 10, generator=rng)
            y = x.sort(dim=1, stable=True).indices[:, -2]
            opt = states[1][1]
            lr = opt.param_groups[0]["lr"]
            for s in states:
                zoo.update(s, x, y)
            if t < 2048:
                with torch.no_grad():
                    for p, extra in zip(states[1][0].parameters(), (a, r)):
                        m = opt.state[p]
                        div = m["exp_avg_sq"].sqrt().div_((1-.999**(t+1))**.5).add_(1e-8)
                        p.addcdiv_(m["exp_avg"]*extra, div, value=-lr/(1-.9**(t+1)))
        for branch, state in enumerate(states):
            np.testing.assert_array_equal(zoo.flat(state[0]), d["last"][index, branch])
        print("Verified forecast, ordinary and opposed learning rates through 65536", seed)
        return
    seed = 885000+index
    for k, age in enumerate(AGES):
        from copy import deepcopy
        ordinary, _ = zoo.prefix((seed, zoo.initialize(seed)), age)
        cut = zoo.snapshot(ordinary)
        np.testing.assert_array_equal(cut, d["cut"][index, k])
        swapped = deepcopy(ordinary)
        p = swapped[0][1].weight
        head = roles.exchange(cut, d["q"][index, k])[:, 272:].reshape(3, 10, 16)
        with torch.no_grad():
            for target, row in zip((p, swapped[1].state[p]["exp_avg"], swapped[1].state[p]["exp_avg_sq"]), head):
                target.copy_(torch.as_tensor(row))
        rng = torch.Generator().manual_seed(885100+3*index+k)
        for t in range(1024):
            x = torch.randn(1024, 10, generator=rng)
            y = x.sort(dim=1, stable=True).indices[:, -2]
            zoo.update(ordinary, x, y)
            zoo.update(swapped, x, y)
        for branch, state in enumerate((ordinary, swapped)):
            np.testing.assert_array_equal(zoo.flat(state[0]), d["endpoint"][index, k, branch])
        print("Verified ordinary and readout exchange", seed, age)


if __name__ == "__main__":
    with np.load(DATA) as z:
        data = dict(z)
    if len(sys.argv) == 3 and sys.argv[1] in ("--replay", "--long"):
        replay(data, int(sys.argv[2]), sys.argv[1] == "--long")
    elif "--check" in sys.argv:
        check(data)
    else:
        assignment(data)
        for selection in ("winner", "alt"):
            exchanges(data, selection)
