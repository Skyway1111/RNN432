"""Independent optimizer, labels and transplantation. Reproduce clamp and release trajectories."""
import sys

import numpy as np
import torch
from scipy.special import ndtr
from torch.nn import functional as F

from az import zoo
from base import AT, DEV, START, digest, log, read
from train import FACTORS


def labels(x):
    values = x.numpy().astype(float)
    order = np.argsort(-values, axis=1, kind="stable")[:, :4]
    ties = np.any(np.diff(np.sort(values, axis=1), axis=1) == 0, axis=1)
    if ties.any():
        order[ties] = np.argsort(values[ties], axis=1, kind="stable")[:, :-5:-1]
    tail = ndtr(-np.take_along_axis(values, order, axis=1))
    z = np.where(tail[:, 0] > tail[:, 3]-tail[:, 2], order[:, 0], order[:, 2])
    return torch.from_numpy(order[:, 1].copy()), torch.from_numpy(z)


class Native:
    def __init__(self, seed, source):
        self.net = zoo.initialize(int(seed))
        self.params = list(self.net.parameters())
        self.m = []
        self.v = []
        for p, (w, m, v) in zip(self.params, torch.tensor(source).split((16, 256, 160), 1)):
            p.data.copy_(w.view_as(p))
            self.m.append(m.view_as(p))
            self.v.append(v.view_as(p))

    def take(self, x, y, t, factor=1.):
        h = self.net[0](x.reshape(1024, 10, 1))[1].squeeze(0)
        loss = F.cross_entropy(self.net[1](h), y)
        grad = torch.autograd.grad(loss, self.params)
        rate = factor*.01*((t/16384)*(.01**(2*t/1048576)))
        with torch.no_grad():
            for w, m, v, g in zip(self.params, self.m, self.v, grad):
                m.lerp_(g, 1-.9)
                v.mul_(.999).addcmul_(g, g, value=1-.999)
                denom = (v.sqrt()/(1-.999**(t+1))**.5).add_(1e-8)
                w.mul_(1-.001*rate).addcdiv_(m, denom, value=-rate/(1-.9**(t+1)))

    def pack(self):
        return torch.stack([torch.cat([v.detach().flatten() for v in arrays])
                            for arrays in (self.params, self.m, self.v)]).numpy()

    @property
    def recurrent(self):
        return self.params[1].detach().view(-1)


def check_clamp(seed, fork, masks, cut):
    stream = torch.Generator().set_state(torch.from_numpy(fork["stream"]))
    names = ("N", "Z", "C", "S", "D", "G", "U")
    nets = {a:Native(seed, fork["fork"]) for a in names}
    ids = torch.tensor(masks["O"]-16)
    for t in range(4096, 4160):
        x = torch.randn(1024, 10, generator=stream)
        n, z = labels(x)
        for a in names:
            model = nets[a]
            model.take(x, n if a == "N" else z, t)
            if a not in ("Z", "N", "C"):
                free = torch.tensor(masks[a]-16)
                allowed = model.recurrent[free]
                with torch.no_grad():
                    for dest, src in zip(model.params, nets["Z"].params):
                        dest.copy_(src)
                model.recurrent[free] = allowed
            if a not in ("Z", "N"):
                model.recurrent[ids] = nets["N"].recurrent[ids]
    for a in names:
        np.testing.assert_array_equal(nets[a].pack(), cut[a])
    log("manual Adam clamp native exact", seed, *names)


def check_trial(seed, masks, cut, trial, repeat=False, end=256):
    stream = torch.Generator().manual_seed(int(seed)+((3000 if repeat else 2000) if seed < DEV else (30 if repeat else 20)))
    free = np.ones(432, dtype=bool)
    free[masks["O"]] = False
    arms = ("Z", "W", "M", "V", "F") if repeat else FACTORS+("hZ", "hW")
    copies = {}
    for a in arms:
        paid = {"F": "WMV", "hZ": "", "hW": "W"}.get(a, a)
        rows = np.array([k in paid for k in "WMV"])
        st = np.where(free[None, :] & rows[:, None], cut["C"], cut["Z"])
        copies[a] = Native(seed, st)
        np.testing.assert_array_equal(st[0], trial[a][0])
    for j in range(1, end+1):
        x = torch.randn(1024, 10, generator=stream)
        _, target = labels(x)
        for a, model in copies.items():
            if a.startswith("h") and j > 64:
                continue
            model.take(x, target, 4159+j, .5 if a.startswith("h") else 1.)
            if j in AT:
                np.testing.assert_array_equal(model.pack()[0], trial[a][AT[j]])
    log("manual Adam released exact", seed, end, *arms)


def replay(seed, end=256):
    fork, masks, cut, trial, repeat = (read(stage, seed) for stage in ("fork", "mask", "cut", "trial", "repeat"))
    check_clamp(seed, fork, masks, cut)
    check_trial(seed, masks, cut, trial, end=end)
    check_trial(seed, masks, cut, repeat, True, end=end)


if __name__ == "__main__":
    for seed in range(*map(int, sys.argv[1:])):
        replay(seed)
