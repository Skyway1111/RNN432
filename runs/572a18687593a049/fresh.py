"""Secondary prospective test of the same crossings against two scalar teachers."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from time import process_time

import numpy as np
from scipy.special import ndtr, softmax
import torch
from torch.nn.functional import cross_entropy

from az.field import unpack
from az.zoo import flat, initialize
from challenge import quartet
from reversal import stats
from scores import dual_score, benchmarks, forward, metrics, stat
from study import fmt

TIMES = (0, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144)
SEEDS = range(913400, 913432)
LABELS = "NHJQ"
SLOPES = 0.76444349, 19.21248899


def apply_table(table, x):
    return table[(x * 8192).round().long().clamp_(-65536, 65536) + 65536].softmax(1)


def lookup(cell):
    grid = np.arange(-65536, 65537) / 8192
    table = torch.from_numpy(dual_score(ndtr(grid), cell, 10).astype(np.float32))
    x = np.random.default_rng(872999).standard_normal((65536, 10))
    exact = softmax(dual_score(ndtr(x), cell), axis=1)
    approx = apply_table(table, torch.tensor(x, dtype=torch.float32)).numpy()
    print(
        "Q table validation seed 872999 max abs, mean total variation",
        abs(exact - approx).max(),
        abs(exact - approx).sum(1).mean() / 2,
    )
    return table


def train(seed, init, table, end=6144):
    nets = [deepcopy(init) for _ in LABELS]
    optimizer = torch.optim.AdamW(torch.nn.ModuleList(nets).parameters(), lr=0.01, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda t: min(1.0, t / 16384) * max(0.01, 0.01 ** (2 * t / 2**20))
    )
    data = torch.Generator().manual_seed(seed + 1000000)
    coins = torch.Generator().manual_seed(seed + 2000000)
    path = [flat(init)]
    for step in range(1, end + 1):
        x = torch.randn(1024, 10, generator=data)
        teachers = [x.argsort(1)[:, -2]]
        if step <= 4096:
            h = torch.where(x > 0, SLOPES[0] * x, SLOPES[1] * x).softmax(1)
            u = torch.rand(1024, 1, dtype=torch.float64, generator=coins)
            j = (h.double().cumsum(1) < u).sum(1).clamp_max(9)
            q = apply_table(table, x)
            teachers += [h, j, q]
        optimizer.zero_grad(set_to_none=True)
        for net, y in zip(nets, teachers):
            _, z = net[0](x[:, :, None])
            cross_entropy(net[1](z[0]), y).backward()
        optimizer.step()
        schedule.step()
        if step in TIMES:
            path.extend(flat(net) for net in nets[: len(teachers)])
    matrix = np.array(path)
    assert np.isfinite(matrix).all()
    return matrix


def smoke(table):
    from experiments.formation import train as stock

    t = process_time()
    result = train(0, initialize(0), table, 256)
    pilot = process_time() - t
    t = process_time()
    again = train(1, initialize(1), table, 512)
    estimate = (process_time() - t) / 512
    print("stock smoke seconds 256 with init, seconds per step four arms", pilot, estimate)
    assert result.shape == (9, 432) and again.shape == (13, 432)
    archive = stock((initialize(1), 1000001))
    np.testing.assert_array_equal(again[[0, 1, 5, 9]], archive[:4])
    print("s1 stock N exact through 512, smoke excluded")


def launch(table, seeds):
    paths = []
    starts = [(s, initialize(s)) for s in seeds]
    t = process_time()
    with ThreadPoolExecutor(2) as pool:
        for s, future in [(s, pool.submit(train, s, w, table)) for s, w in starts]:
            path = future.result()
            paths.append(path)
            print("fresh seed path SHA", s, sha256(path.tobytes()).hexdigest(), flush=True)
    print("training block seconds", process_time() - t)
    return np.array(paths)


def cases():
    yield 0, "N"
    for t in TIMES[1:]:
        for tag in LABELS if t <= 4096 else "N":
            yield t, tag


def panels(k):
    x = np.random.default_rng(913500 + k).standard_normal((16384, 10))
    y = x.argsort(1)[:, -2]
    a, b = SLOPES
    ref = np.where(x > 0, a * x, b * x)
    h = softmax(ref, axis=1)
    return x, y, ref, h, quartet(10, 4096, 913502 + k)


def score(theta, panel):
    x, y, ref, h, tie = panel
    w = unpack(theta, 16, 10)
    z = forward(x, w)
    ce, acc = metrics(z, y)
    pair, full, _, slope = stats(tie, w, 10)[:4]
    rms = np.sqrt(z.var(1).mean())
    delta = z - ref
    lift = (delta[np.arange(len(x)), y] - (delta * h).sum(1)).mean()
    return [*stat(ce), *stat(acc), *stat(slope), slope.mean() / rms, pair.mean(), full.mean(), lift]


def report(scores, hom, ce):
    """Descriptive 4 SE tests on each fixed model, paired bootstrap over starts."""
    bins = dict(zip(cases(), scores.swapaxes(0, 1)))
    rng = np.random.default_rng(913504)
    boot = rng.integers(len(scores), size=(10000, len(scores)))

    def interval(name, x):
        v = np.asarray(x, float)
        l, h = np.quantile(v[boot].mean(1), [0.025, 0.975])
        print("fresh", name, fmt([v.mean(), l, h]))
        return v.mean()

    targets = [float(a) for a in list(benchmarks(10).values())[:3]]

    def counts(v):
        a, e, b, f, d, g = v[:, :, :6].transpose(2, 0, 1)
        return np.column_stack(
            [(a + 4 * e < r).all(1) for r in (hom, ce)]
            + [(b - 4 * f > r).all(1) for r in targets]
            + [(d - 4 * g > 0).all(1)]
        )

    print("fresh panels PCG64 913500,1 iid N=16384 and 913502,3 boundary N=4096. conditional on panels.")
    print(
        "t arm CE acc d d/RMS strict full lift_vs_H then across-seed SE; both panel 4SE counts hom CE scalar group powers d"
    )
    means, passed = {}, {}
    for key, v in bins.items():
        passed[key] = counts(v)
        m = v.mean(1)[:, [0, 2, 4, 6, 7, 8, 9]]
        means[key] = m.T
        print(*key, fmt(m.mean(0)), "|", fmt(m.std(0, ddof=1) / np.sqrt(len(m))), "|", *passed[key].sum(0))
    print(
        "fresh first N crossings s hom CE scalar group powers d by 6144, then N H J Q accuracies and normalized slopes at 4096"
    )
    for i, s in enumerate(SEEDS[: len(scores)]):
        hit = [next((t for t in TIMES if passed[t, "N"][i, j]), "-") for j in range(6)]
        print(s, *hit, fmt([means[4096, tag][j, i] for j in [1, 3] for tag in LABELS]))
    print("point estimates and 95% bootstrap intervals, index PCG64 913504")
    keys = ("hom CE", "all CE", "scalar", "group", "powers", "positive d")
    for t, arm, j in [
        (2048, "N", 0),
        (2048, "N", 1),
        (4096, "N", 1),
        (4096, "N", 2),
        (4096, "N", 3),
        (4096, "N", 4),
        (2048, "N", 5),
        (1024, "H", 5),
    ]:
        interval(f"{t} {arm} passes {keys[j]}", passed[t, arm][:, j])
    for t in (1024, 4096):
        interval(f"N pair reversal {t}", means[t, "N"][4])
    for arm in ("H", "Q"):
        interval(f"d/RMS N-{arm} 2048", means[2048, "N"][3] - means[2048, arm][3])
    for arm in "HJQ":
        interval(f"4096 {arm} hom", passed[4096, arm][:, 0])
        interval(f"4096 {arm} CE", passed[4096, arm][:, 1])
    interval("H Acc 4096", means[4096, "H"][1])
    interval("H-J Acc 4096", means[4096, "H"][1] - means[4096, "J"][1])
    interval("Q-H Acc 4096", means[4096, "Q"][1] - means[4096, "H"][1])
    for arm in "HJQ":
        interval(f"lift N-{arm} 2048", means[2048, "N"][-1] - means[2048, arm][-1])


def evaluate(paths):
    data = [panels(k) for k in range(2)]
    return np.array([[[score(w, p) for p in data] for w in path] for path in paths])
