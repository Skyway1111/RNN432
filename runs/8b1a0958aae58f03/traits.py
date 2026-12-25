"""Differentiable traits of 432-weight learners, one value per network. Higher means more of the named thing."""
import torch as th

DEV = "cuda"


def sample(seed, n=1200):
    g = th.Generator(DEV).manual_seed(seed)
    x = th.randn(n, 10, generator=g, device=DEV)
    return x, th.randn(n, 10, generator=g, device=DEV)


def forward(w, x):
    a, R, O = w[:, :16], w[:, 16:272].reshape(-1, 16, 16), w[:, 272:].reshape(-1, 10, 16)
    h, zs = x.new_zeros(len(w), len(x), 16), []
    for t in range(10):
        z = h @ R.transpose(1, 2) + x[None, :, t, None] * a[:, None]
        h = th.relu(z)
        zs.append(z)
    f = h @ O.transpose(1, 2)
    return h, th.stack(zs, 1), f - f.mean(-1, keepdim=True)


def readable(h, target, floor=1e-3):
    """Mean R2 of the best linear reading of each target from the final state."""
    c, t = h - h.mean(1, keepdim=True), target - target.mean(0)
    K, B = c.transpose(1, 2) @ c / len(t), c.transpose(1, 2) @ t[None] / len(t)
    K = K + (floor * K.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-10) * th.eye(16, device=DEV)
    return ((B * th.linalg.solve(K, B)).sum(1) / (t ** 2).mean(0)).mean(1)


def traits(w, seed):
    x, extra = sample(seed)
    o = x.argsort(1)
    top, second = o[:, -1], o[:, -2]
    eye = th.eye(10, device=DEV)
    h, z, f = forward(w, x)
    c = h - h.mean(1, keepdim=True)
    O = w[:, 272:].reshape(-1, 10, 16)
    voice = c.std(1) * (O - O.mean(1, keepdim=True)).norm(dim=1)
    share = voice / voice.sum(1, keepdim=True)
    soft = th.sigmoid(-z[:, -1] / (0.1 * z[:, -1].std(1, keepdim=True).detach() + 1e-6)).mean(1)
    X = th.cat([x, x.new_ones(len(x), 1)], 1)
    fit = X @ th.linalg.solve(X.T @ X, X.T[None] @ f)
    m = c * (O - O.mean(1, keepdim=True)).norm(dim=1)[:, None]
    C = m.transpose(1, 2) @ m / len(x)
    # Move one late input from below both earlier leaders to above them. The old leader stood at least four steps before.
    y, rows = x.clone(), th.arange(len(x), device=DEV)
    y[:, 6:] = extra[:, 6:] - 3
    late = 6 + rows % 4
    y[rows, late] = -3
    lead = y[:, :6].argsort(1)
    a, b = lead[:, -1], lead[:, -2]
    ok = (late - a >= 4) & (y[rows, a] > 0.3)
    hi, lo = y.clone(), y
    hi[rows, late] = y[rows, a] + 0.5
    lo = y.clone()
    lo[rows, late] = y[rows, b] - 0.5
    d = lambda q: (lambda v: (v[:, rows, a] - v[:, rows, b]) / v.std((1, 2), keepdim=True)[:, :, 0])(forward(w, q)[2])
    return {
        "lower loss": -th.nn.functional.cross_entropy(f.flatten(0, 1), second.repeat(len(w)), reduction="none").reshape(len(w), -1).mean(1),
        "larger weights": w.norm(dim=1),
        "raw memory of every input": readable(h, x),
        "knows where the runner-up was": readable(h, eye[second]),
        "knows where the leader was": readable(h, eye[top]),
        "neurons that go silent": (share * soft).sum(1),
        "more than adding up": ((f - fit) ** 2).sum((1, 2)) / (f ** 2).sum((1, 2)),
        "dethrones a long-ago leader": (d(hi) - d(lo))[:, ok].mean(1),
        "independent signals": C.diagonal(dim1=1, dim2=2).sum(1) ** 2 / (C ** 2).sum((1, 2)),
    }


def push(W, name, sign, seed, spread, steps=40, step=0.002, part=128):
    """Walk along one trait in small steps, undoing any loss change each time, until it has moved one natural spread."""
    out = []
    for s in range(0, len(W), part):
        w = th.tensor(W[s : s + part], device=DEV)
        g = th.Generator(DEV).manual_seed(seed + s)
        size, goal, ce0, line = step * w.norm(dim=1, keepdim=True), None, None, th.randn(w.shape, generator=g, device=DEV)
        for k in range(steps + 1):
            w.requires_grad_(True)
            T = traits(w, seed + 100 * k)
            ce = T["lower loss"]
            q = T[name] if name in T else None
            C = th.autograd.grad(ce.sum(), w, retain_graph=True)[0]
            G = th.autograd.grad(q.sum(), w)[0] if q is not None else line
            w = w.detach()
            C2 = (C ** 2).sum(1, keepdim=True)
            if k == 0:
                goal, ce0, now = (q + sign * spread).detach() if q is not None else None, ce.detach(), None
            go = th.ones(len(w), 1, device=DEV) if q is None else ((sign * (goal - q)) > 0).float()[:, None]
            if name != "lower loss":
                G = G - (G * C).sum(1, keepdim=True) / C2 * C
                fix = ((ce0 - ce)[:, None] / C2 * C).detach()
                fix = fix * (size / fix.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1)
            else:
                fix = 0
            if k < steps:
                w = w + go * sign * size * G / G.norm(dim=1, keepdim=True).clamp_min(1e-12)
            w = (w + fix).detach()
        out.append(w.cpu())
    return th.cat(out).numpy()


def values(W, seed, part=128):
    out = {}
    with th.no_grad():
        for s in range(0, len(W), part):
            for k, v in traits(th.tensor(W[s : s + part], device=DEV), seed).items():
                out.setdefault(k, []).append(v.cpu())
    return {k: th.cat(v).numpy() for k, v in out.items()}
