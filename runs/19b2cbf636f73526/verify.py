"""Autograd and second-order verification independent of the response routine."""
import sys

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

from az import response
from base import AT, DEV, POST, PRE, R, RELEASE, STOPS, log, read
from geometry import gradient, greedy, largest, metric, unpack
from replay import labels


def neural(w, inputs):
    a, r, o = w.split((16, 256, 160))
    h = torch.zeros((*inputs.shape[:-1], 16), dtype=w.dtype)
    for x in inputs.unbind(-1):
        h = torch.relu(torch.nn.functional.linear(h, r.reshape(16, 16))+x[..., None]*a)
    return torch.nn.functional.linear(h, o.reshape(10, 16))


def sample(w, x):
    rows = torch.from_numpy(x)
    j = torch.func.vmap(torch.func.jacrev(neural), in_dims=(None, 0))(w, rows)
    p = torch.softmax(neural(w, rows), dim=-1)
    return p, j


def check_local(seed):
    k = read("cut", seed)
    w = k["Z"][0].astype(float)
    x = np.random.default_rng(1859100).normal(size=(41, 10))
    t = torch.tensor(w)
    p, j = sample(t, x)
    h = j.mT @ ((torch.diag_embed(p) - p[..., :, None]*p[..., None, :]) @ j)
    k = j.mT @ ((torch.eye(10, dtype=t.dtype)-.1) @ j)
    n, z = labels(torch.from_numpy(x))
    loss = lambda v: torch.nn.functional.cross_entropy(neural(v, torch.from_numpy(x)), z)
    gt = torch.func.grad(loss)(t).numpy()
    gn = gradient(w, x, z.numpy())
    pi, ji = response.jacobian(unpack(w), x)
    hi, ki = response.curvature(unpack(w), x)
    pairs = [(p.numpy(), pi), (j.numpy(), ji), (h.mean(0).numpy(), hi), (k.mean(0).numpy()/10, ki), (gt, gn)]
    for a,b in pairs:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
    log("distinct torch p,J,H,K,g max absolute", *(float(abs(a-b).max()) for a,b in pairs))


def independent_gram(w, seed):
    x = ndtri(qmc.Sobol(10, seed=seed, scramble=True).random(8192))
    h, k = torch.zeros(2, 432, 432, dtype=torch.float64)
    for block in np.array_split(x, 32):
        p, j = sample(torch.from_numpy(w), block)
        c = j-(p.unsqueeze(-2) @ j)
        j = (j-j.mean(1, keepdim=True)).flatten(0,1)
        k.addmm_(j.T, j)
        c = (c*torch.sqrt(p[..., None])).flatten(0,1)
        h.addmm_(c.T, c)
    return h.numpy()/len(x), k.numpy()/len(x)/10


def second_order(p, h, y, m, eta):
    d = np.stack([y, np.zeros(432)])
    u = np.stack([np.zeros(432), m])
    a = p[:, None]*h
    prev = d
    steps = [d]
    d = (1-.001*eta[0])*d - eta[0]*(.9*u*p+.1*d @ a.T)
    steps.append(d)
    for j in range(1, len(eta)):
        ratio = .9*eta[j]/eta[j-1]
        b = 1-.001*eta[j]
        d, prev = ((b+ratio)*d - .1*eta[j]*(d @ a.T)
                   - ratio*(1-.001*eta[j-1])*prev), d
        if j+1 in AT:
            steps.append(d)
    return np.stack(steps, axis=1)


def check_response(seed, independent=True):
    masks, cut, pred = (read(k, seed) for k in ("mask", "cut", "pred"))
    o = masks["O"]
    z, _, v = cut["Z"].astype(float)
    y, m, _ = cut["C"].astype(float)-cut["Z"]
    y[o], m[o] = 0., 0.
    p = 1/(np.sqrt(v/(1-.999**4160))+1e-8)
    if independent:
        h,k = independent_gram(z, 1844003)
        k *= (p @ np.diag(h))/(p @ np.diag(k))
    else:
        _, h, k, _ = metric(cut["Z"], RELEASE, POST, 1844003)
    for name, gram in zip(("H","K"), (h,k)):
        target = pred["motion_"+name]
        actual = second_order(p, gram, y, m, POST)
        np.testing.assert_allclose(actual, target, rtol=1e-8, atol=1e-11)
        l = actual[0] @ gram @ y/(y @ gram @ y) if name == "H" else actual[0] @ h @ y/(y @ h @ y)
        np.testing.assert_allclose(l, pred["L_"+name], rtol=1e-8, atol=1e-10)
        log("second order", seed, name, "independent gram", independent,
            float(abs(actual-target).max()), float(abs(l-pred["L_"+name]).max()))
    half = second_order(p, h, y, m, POST[:64]*.5)[0]
    np.testing.assert_allclose(half @ (h @ y)/(y @ h @ y),pred["L_half"],atol=1e-10,rtol=1e-8)
    check_scale(seed, masks, z, y, m, p, h, pred)


def check_scale(seed, masks, z, y, m, p, h, pred):
    rng = np.random.default_rng(1859101)
    order = rng.permutation(16)
    c = np.exp2(rng.integers(-2, 3, size=16))
    i = np.r_[order, 16+(order[:,None]*16+order).ravel(),
              272+(16*np.arange(10)[:,None]+order).ravel()]
    s = np.r_[c, (c[:,None]/c).ravel(), np.tile(1/c, 10)]
    gs = h[np.ix_(i,i)]/s/s[:,None]
    ps = p[i]*s*s
    move = second_order(ps, gs, y[i]*s, m[i]/s, POST)
    expected = pred["motion_H"][:,:,i]*s
    np.testing.assert_allclose(move, expected, rtol=1e-8, atol=1e-11)
    x = torch.tensor(rng.standard_normal((4096,10)))
    for w in (z, z+y):
        left = neural(torch.tensor(w), x)
        right = neural(torch.tensor(w[i]*s), x)
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-10)
    log("transport permutation, scales 2^-2..2^2", seed, "max", abs(move-expected).max())



def check_contrast(seed):
    from geometry import contrast_panel
    mask = read("mask",seed)
    w = torch.tensor(read("fork",seed)["fork"][0],dtype=torch.float64,requires_grad=True)
    for i,design in enumerate((1844000,1844001)):
        x = torch.from_numpy(contrast_panel(design)[0])
        w.grad = None
        for block in x.split(4096):
            n,z = labels(block)
            val = neural(w,block)
            (val.gather(1,n[:,None])-val.gather(1,z[:,None])).sum().backward()
        got = w.grad.numpy()/len(x)
        np.testing.assert_allclose(got,mask["g"][i],atol=1e-11,rtol=1e-9)
        log("autograd switched gradient",seed,design,abs(got-mask["g"][i]).max())

def check_mask(seed):
    mask = read("mask", seed)
    init = read("fork", seed)["fork"]
    w, _, v = init.astype(float)
    p = 1/(np.sqrt(v/(1-.999**4096))+1e-8)
    h, _ = independent_gram(w, 1844002)
    g = np.mean(mask["g"], axis=0)
    dp = np.sqrt(p)
    val, rot = np.linalg.eigh(h*dp*dp[:,None])
    mom, d = np.zeros((2, 432))
    u = rot.T @ (dp*g)
    for e in PRE:
        mom = .9*mom+.1*(u+val*d)
        d = (1-.001*e)*d-e*mom
    d = dp*(rot @ d)
    np.testing.assert_allclose(d, mask["d"], rtol=1e-8, atol=1e-11)
    o = R[np.argsort((g*d)[R])[::-1][:16]]
    np.testing.assert_array_equal(o, mask["O"])
    allowed = np.setdiff1d(R, o)
    x = np.zeros(432)
    x[o] = -d[o]
    b = h @ x
    gain = sum(rate*sum(.1*.9**i for i in range(j+1)) for j, rate in enumerate(PRE))
    mat = h+np.diag(1/(gain*p))
    for key in ("S","D"):
        pick = []
        for _ in range(4):
            def improvement(j):
                idx = pick+[j]
                return -np.inf if j in pick else b[idx] @ np.linalg.solve(mat[np.ix_(idx, idx)], b[idx])
            pick.append(max(allowed, key=improvement))
        np.testing.assert_array_equal(pick, mask[key])
        allowed = np.setdiff1d(allowed, pick)
    log("switch displacement and masks spectral and brute force", seed, abs(d-mask["d"]).max())


if __name__ == "__main__":
    if len(sys.argv) == 3:
        seeds = range(*map(int,sys.argv[1:]))
    else:
        seeds = [int(sys.argv[1]) if len(sys.argv)>1 else DEV]
    check_local(seeds[0])
    for seed in seeds:
        check_contrast(seed)
        check_mask(seed)
        check_response(seed)
