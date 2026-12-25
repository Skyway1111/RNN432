"""usage: reader.py train LIVES OUT SEED   Learn to read later accuracy from the weights at 4,096, blind to unit order and unit scale.

A small transformer over the 16 units. Tokens hold each unit's own weights and activity, attention is biased by the weights and correlations between units."""
import sys

import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)
ROWS = np.random.default_rng(3).standard_normal((1500, 10)).astype("f")
DIM, LAYERS, HEADS = 64, 3, 4


def features(w):
    w = np.asarray(w, "f")
    n = len(w)
    a, R, O = w[:, :16], w[:, 16:272].reshape(n, 16, 16), w[:, 272:].reshape(n, 10, 16)
    h, on, mu, sd = np.zeros((n, len(ROWS), 16), "f"), [], [], []
    o = np.sort(ROWS, 1)
    seen = np.c_[ROWS, o[:, -1], o[:, -2]]
    seen = (seen - seen.mean(0)) / seen.std(0)
    for t in range(10):
        z = h @ R.swapaxes(1, 2) + ROWS[None, :, t, None] * a[:, None]
        h = np.maximum(z, 0)
        on.append((z > 0).mean(1))
        mu.append(z.mean(1))
        sd.append(z.std(1))
    c = h.std(1) + 1e-3
    O, R, a = O * c[:, None], R * c[:, None, :] / c[:, :, None], a / c
    H = (h - h.mean(1, keepdims=True)) / c[:, None]
    memory, together = np.einsum("nbi,be->nie", H, seen) / len(ROWS), np.einsum("nbi,nbj->nij", H, H) / len(ROWS)
    unit = [a[..., None], O.swapaxes(1, 2), np.stack(on, 2), np.stack(mu, 2) / c[..., None], np.stack(sd, 2) / c[..., None], memory, np.einsum("nii->ni", R)[..., None]]
    return np.concatenate(unit, 2).astype("f"), np.stack([R, R.swapaxes(1, 2), together], 3).astype("f")


class Reader(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enter = nn.Sequential(nn.Linear(width, DIM), nn.GELU(), nn.Linear(DIM, DIM))
        self.edge = nn.ModuleList(nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, HEADS)) for _ in range(LAYERS))
        self.ask = nn.ModuleList(nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 3 * DIM)) for _ in range(LAYERS))
        self.out = nn.ModuleList(nn.Linear(DIM, DIM) for _ in range(LAYERS))
        self.mlp = nn.ModuleList(nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 2 * DIM), nn.GELU(), nn.Dropout(0.2), nn.Linear(2 * DIM, DIM)) for _ in range(LAYERS))
        self.read = nn.Sequential(nn.LayerNorm(DIM), nn.Dropout(0.2), nn.Linear(DIM, 1))
        for k in ("m", "s"):
            self.register_buffer("token_" + k, torch.zeros(width))
            self.register_buffer("edge_" + k, torch.zeros(3))
        self.register_buffer("scale", torch.zeros(2))

    def forward(self, t, e):
        x = self.enter(((t - self.token_m) / self.token_s).clamp(-5, 5))
        e = ((e - self.edge_m) / self.edge_s).clamp(-5, 5)
        for edge, ask, out, mlp in zip(self.edge, self.ask, self.out, self.mlp):
            q, k, v = ask(x).view(*x.shape[:2], 3, HEADS, -1).unbind(2)
            w = torch.einsum("buhc,bvhc->bhuv", q, k) / (DIM / HEADS) ** 0.5 + edge(e).permute(0, 3, 1, 2)
            x = x + out(torch.einsum("bhuv,bvhc->buhc", w.softmax(3), v).reshape(x.shape))
            x = x + mlp(x)
        return self.read(x.mean(1))[:, 0]


def guess(net, t, e):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(a, b) for a, b in zip(t.split(512), e.split(512))]).numpy() * float(net.scale[1]) + float(net.scale[0])


def load(paths):
    nets = []
    for p in paths:
        z = np.load(p)
        net = Reader(len(z["token_m"]))
        net.load_state_dict({k: torch.tensor(z[k]) for k in z.files})
        nets.append(net)
    return nets


def predict(nets, w):
    t, e = map(torch.tensor, features(w))
    return np.mean([guess(n, t, e) for n in nets], 0)


if __name__ == "__main__":
    from answers import AGES, load as lives

    seed = int(sys.argv[4])
    W, _, F, g = lives(sys.argv[2])
    order = np.random.default_rng(100 + seed).permutation(g.max() + 1)
    held = np.isin(g, order[: len(order) // 8])
    tr, va = np.flatnonzero(~held), np.flatnonzero(held)
    t, e = map(torch.tensor, features(W[:, AGES.index(4096)]))
    torch.manual_seed(seed)
    net = Reader(t.shape[2])
    net.token_m, net.token_s = t[tr].mean((0, 1)), t[tr].std((0, 1)) + 1e-3
    net.edge_m, net.edge_s = e[tr].mean((0, 1, 2)), e[tr].std((0, 1, 2)) + 1e-3
    net.scale = torch.tensor([F[tr].mean(), F[tr].std()]).float()
    y = torch.tensor(((F - F[tr].mean()) / F[tr].std()).astype("f"))
    opt, epochs = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05), 60
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(tr) // 64))
    best = (9.0, None)
    for ep in range(epochs):
        net.train()
        for j in torch.tensor(np.random.default_rng([seed, ep]).permutation(tr))[: len(tr) // 64 * 64].split(64):
            loss = ((net(t[j], e[j]) - y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
        v = ((guess(net, t[va], e[va]) - F[va]) ** 2).mean() / F[va].var()
        if v < best[0]:
            best = (v, {k: q.numpy().copy() for k, q in net.state_dict().items()})
    np.savez_compressed(f"{sys.argv[3]}/reader-{seed}.npz", **best[1])
    print(f"seed {seed}: {len(tr)} lives, R2 on {len(va)} held out for early stopping {1 - best[0]:.3f}", flush=True)
