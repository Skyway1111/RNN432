"""ARC second-argmax checkpoints. Run python -m az.zoo to refresh all three sizes."""
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch as th

from az.model import DATA, W

SEEDS = range(5)
SEQS = (0,) + tuple(2**i for i in range(20, 31))
FILES = {(2, 2): "tiny.npz", (4, 3): "small.npz", (16, 10): "checkpoints.npz"}
URL = "https://storage.googleapis.com/arc-ml-public/alg/zoo/2nd_argmax_{}_{}_{}_{}.pth"


def initialize(seed, size=(16, 10)):
    """Construct the two ARC layers with the original CPU initialization, leaving the RNG unchanged."""
    d, n = size
    with th.random.fork_rng(devices=[]):
        th.random.default_generator.manual_seed(seed)
        return th.nn.ModuleList([th.nn.RNN(1, d, nonlinearity="relu", bias=False, batch_first=True),
                                 th.nn.Linear(d, n, bias=False)])


def flat(net):
    return th.nn.utils.parameters_to_vector(net.parameters()).detach().double().numpy()


def training(net):
    """State of the original AdamW loop. Copy the whole tuple to branch with both moments."""
    opt = th.optim.AdamW(net.parameters(), lr=.04/np.sqrt(net[0].hidden_size), weight_decay=.001)
    schedule = th.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1., t/16384)*max(.01, .01**(2*t/2**20)))
    return net, opt, schedule


def update(state, x, labels):
    net, opt, schedule = state
    opt.zero_grad(set_to_none=True)
    _, h = net[0](x[..., None])
    th.nn.functional.cross_entropy(net[1](h[0]), labels).backward()
    opt.step()
    schedule.step()


def checkpoint(seed: int, n: int, size=(16, 10)) -> W:
    """n counts training sequences. size is (hidden width, sequence length)."""
    with np.load(DATA / FILES[size]) as z:
        return W(*(z[f"s{seed}.{n}.{k}"] for k in W._fields))


def _read(key):
    with urllib.request.urlopen(URL.format(*key), timeout=30) as r:
        sd = th.load(io.BytesIO(r.read()), weights_only=True, map_location="cpu")
    w = W(sd["rnn.weight_ih_l0"][:, 0], sd["rnn.weight_hh_l0"], sd["linear.weight"])
    return {f"s{key[3]}.{key[2]}.{k}": v.double().numpy() for k, v in w._asdict().items()}


def fetch(sizes=FILES):
    with ThreadPoolExecutor(6) as pool:
        for size in sizes:
            keys = [(*size, n, seed) for seed in SEEDS for n in SEQS]
            out = {k: v for row in pool.map(_read, keys) for k, v in row.items()}
            np.savez(DATA / FILES[size], **out)


def snapshot(state):
    """Flat weights, first moment and uncorrected second moment after at least one update."""
    net, opt, _ = state
    moments = [np.concatenate([opt.state[p][k].cpu().numpy().ravel() for p in net.parameters()])
               for k in ("exp_avg", "exp_avg_sq")]
    return np.stack([flat(net), *moments])


def prefix(job, steps=4096):
    """CPU training on the runner-up with a private Gaussian stream, ready to fork."""
    seed, net = job
    state = training(net)
    rng = th.Generator().manual_seed(seed+1000000)
    for _ in range(steps):
        x = th.randn(1024, net[1].out_features, generator=rng)
        update(state, x, x.sort(dim=1, stable=True).indices[:, -2])
    return state, rng


if __name__ == "__main__":
    fetch()
