"""Separate changes in class probabilities, output columns and their interaction during learning.
Finding: research/findings/readout.md
"""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from az import field, response, roles
from experiments.gate_overlap import Paired

FILE = Path(__file__).resolve().parents[1]/"results/experiments/feedback.npz"
AGES = (1024, 4096, 8192)
ARMS = "NFBOIMXPRSZGQW"
LATE = [ARMS.index(k) for k in "OIM"]


def observe(w, x, pair, gains):
    """Detector identity, signed assignment, relative fit and final normalized activity difference."""
    net = field.unpack(w, 16, 10)
    inc = np.diff(np.maximum.accumulate(np.maximum(x, 0), 1), axis=1, prepend=0)
    norm = np.mean(inc**2)
    j = roles.detector(net, x)
    h = field.states(net, x)[0][1:, :, pair].transpose(1, 0, 2)
    a = net[0][pair]
    loss = np.mean((h/np.where(a > 0, a, 1.)-inc[..., None])**2, (0, 1))/norm
    fit = (a > 0)/(1+loss)
    diff = np.diff(h[:, -1]/gains, axis=1)
    return np.array([j, int(j == pair[0])-int(j == pair[1]), fit[0]-fit[1], np.mean(diff**2)/norm])


def optimizer(data, age):
    w = torch.nn.Parameter(torch.as_tensor(data[0]).clone())
    opt = torch.optim.AdamW([w], weight_decay=.001, foreach=False)
    opt.state[w].update(step=torch.tensor(float(age)), exp_avg=torch.tensor(data[1]), exp_avg_sq=torch.tensor(data[2]))
    return w, opt


def inputs(rng):
    x = torch.tensor(rng.normal(size=(1024, 10)))
    return x, x.topk(2, dim=1).indices[:, -1]


def hidden(w, x):
    h = torch.zeros((len(x), 16), dtype=w.dtype)
    for col in x.T:
        h = F.relu(col[:, None]*w[:16]+h@w[16:272].view(16, 16).T)
    return h


def pulse(data, seed, age, name, predict=False):
    """Autograd replay. Each readout learns on the common body. Only the body's credit changes."""
    rng = np.random.default_rng([3469001 if predict else 3469000, seed, age])
    w, opt = optimizer(data, age)
    for rate in response.rates(16, age, 64):
        x, y = inputs(rng)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad()
        h = hidden(w, x)
        out = w[272:].view(2, 10, 16)
        z = h.detach() @ out.transpose(1, 2)
        p = z.detach().softmax(-1)
        residual = p[0]-F.one_hot(y, 10)
        change = p[1]-p[0]
        native, swapped = out.detach()
        delta = swapped-native
        extra = {"N": 0, "F": change@native, "B": residual@delta, "I": change@delta,
                 "M": change@swapped, "O": change@swapped+residual@delta}[name]
        credit = residual@native+extra
        heads = F.cross_entropy(z.flatten(0, 1), y.repeat(2), reduction="sum")
        ((heads+(h*credit).sum())/len(x)).backward()
        opt.step()
    return np.stack([w.detach().numpy(), opt.state[w]["exp_avg"].numpy(), opt.state[w]["exp_avg_sq"].numpy()])


def replay(d, index, age):
    k = AGES.index(age)
    start, pair, s = d["start"][index, k], d["pair"][index, k], int(d["seeds"][index])
    probes = np.random.default_rng(3469010).normal(size=(1024, 10))
    np.testing.assert_array_equal(pair, roles.candidates(field.unpack(start[0], 16, 10), probes)[:2])
    swapped = roles.exchange(start, pair)
    both = np.column_stack([start, swapped[:, 272:]])
    x = np.random.default_rng([3469011, s, age]).normal(size=(2048, 10))

    def check(w, ref):
        obs = observe(w, x, pair, start[0, pair])
        np.testing.assert_allclose(obs, ref, atol=1e-10, rtol=1e-9)

    end = {}
    for name in "NFBOIM":
        j = ARMS.index(name)
        end[name] = pulse(both, s, age, name)
        check(end[name][0, :432], d["actual"][index, k, j])
        p = pulse(both, s, age, name, True)
        check(p[0, :432], d["forecast"][index, k, 2, j])
    print("Verified actual and independent 64-step updates for NFBOIM", s, age, flush=True)
    for j, (body, head) in enumerate(("NN", "ON", "OO", "NO")):
        readout = end[head][:, 272:432] if head == "N" else end[head][:, 432:]
        w, opt = optimizer(np.column_stack([end[body][:, :272], readout]), age+64)
        rng = np.random.default_rng([3469003, s, age])
        limit = 1024 if age == 8192 else 256
        for t, rate in enumerate(response.rates(16, age+64, limit-64), 65):
            batch, y = inputs(rng)
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad()
            F.cross_entropy(hidden(w, batch) @ w[272:].view(10, 16).T, y).backward()
            opt.step()
            if t == 256:
                check(w.detach().numpy(), d["joint"][index, k, [0, 3, -2, -1][j]])
            if t == 1024:
                check(w.detach().numpy(), d["final"][index, j])
        print("Verified body", body, "readout", head, "through", limit, flush=True)


def score(d):
    np.testing.assert_array_equal(d["seeds"], np.arange(3460000, 3460096))
    ci = Paired(96, np.random.default_rng(3469013))
    actual = d["actual"]
    print("64 steps at 4096 and 8192. Columns", ARMS)
    for label, k in (("activity", 3), ("fit", 2)):
        def contrast(z):
            v = np.log(.001+z[..., k]) if k == 3 else z[..., k]
            return v-v[..., :1]

        v = contrast(actual)
        late = v[:, 1:]
        ref = late[..., 3]
        err = (late-ref[..., None])**2
        print(label, "mean changes", late.mean((0, 1)).round(6))
        for name in "FBOMIXGPRSZQW":
            j = ARMS.index(name)
            ci.show(name+" MSE / no effect", ci.ratio(err[..., j], ref**2))
        ci.show("change under exchange", ci.mean(ref))
        ci.show("change under F", ci.mean(late[..., 1]))
        ci.show("Q / I", ci.ratio(err[..., 12], err[..., 4]))
        ci.show("W at 1024", ci.ratio((v[:, 0, 13]-v[:, 0, 3])**2, v[:, 0, 3]**2))
        truth = late[..., LATE]
        forecast = contrast(d["forecast"][:, 1:])[..., LATE]
        for j, block in enumerate((4, 2, 1)):
            ci.show(f"forecast block {block} / zero", ci.ratio((forecast[:, :, j]-truth)**2, truth**2))
        average = (truth.sum(0)-truth)/(len(truth)-1)
        ci.show("mean of other starts / zero", ci.ratio((average-truth)**2, truth**2))
    winner = actual[:, 1:, :, 0]
    pred = d["forecast"][:, 1:, 2, :, 0]
    hit = pred[..., LATE] == winner[..., LATE]
    copy = pred[..., :1] == winner[..., LATE]
    print("winner hits, copy native and total", hit.sum(), copy.sum(), hit.size)
    ci.show("winner hit", ci.mean(hit))
    ci.show("winner advantage", ci.mean(hit.astype(float)-copy))
    ci.show("exchange changed detector", ci.mean(winner[..., 3] != winner[..., 0]))
    print("winner mismatch with swap", (winner != winner[..., 3:4]).mean((0, 1)).round(5))
    print("unmatched steps for P R S Z G by age", d["missing"].sum(0).tolist())
    print("late accuracy with native vs swapped readout", d["acc"][:, 1:, 0].mean(), d["swap_acc"][:, 1:].mean())
    for t, z in [(256, d["joint"][:, -1][:, [0, 3, -2, -1]]), (1024, d["final"])]:
        print(t, "after 8192, columns N O K Y")
        print("detector changes vs N", (z[..., 0] != z[:, :1, 0]).sum(0))
        print("detector changes vs K", (z[..., 0] != z[:, 2:3, 0]).sum(0))
        print("assignment changes vs N", (z[..., 1] != z[:, :1, 1]).sum(0))
        e = (z[..., 2]-z[:, 2:3, 2])**2
        ci.show("Y / N", ci.ratio(e[:, 3], e[:, 0]))
        ci.show("O / N", ci.ratio(e[:, 1], e[:, 0]))
        ci.show("Y / O", ci.ratio(e[:, 3], e[:, 1]))
    print("accuracy at +1024 N O K Y", d["end_acc"].mean(0).round(6))


if __name__ == "__main__":
    with np.load(FILE) as z:
        data = dict(z)
    if "--replay" in sys.argv:
        torch.set_num_threads(1)
        replay(data, int(sys.argv[2]), int(sys.argv[3]))
    else:
        score(data)
