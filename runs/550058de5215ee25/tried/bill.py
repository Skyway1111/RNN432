"""usage: bill.py OUT LENGTH WIDTH [NETS UPDATES]   How many units stay on for every input early in training, for any length and width. PyTorch, ARC's recipe."""
import sys

import numpy as np
import torch

torch.set_num_threads(1)


def run(n, d, nets, updates, seed=0):
    g = torch.Generator().manual_seed(1000 * n + d + seed)
    size = d + d * d + n * d
    W = (torch.rand(nets, size, generator=g) * 0.5 - 0.25).requires_grad_()
    m, v = torch.zeros_like(W), torch.zeros_like(W)
    P = torch.randn(4096, n, generator=g)

    def forward(w, x, on=False):
        a, R, O = w[:, :d], w[:, d : d + d * d].view(-1, d, d).transpose(1, 2), w[:, d + d * d :].view(-1, n, d).transpose(1, 2)
        h = torch.zeros(len(w), len(x), d)
        for t in range(n):
            z = h @ R + x[None, :, t, None] * a[:, None]
            h = torch.relu(z)
        return ((z > 0).float().mean(1), h @ O) if on else h @ O

    log = []
    for u in range(updates + 1):
        if u % 128 == 0:
            with torch.no_grad():
                on, z = forward(W, P, True)
                y = P.argsort(1)[:, -2]
                acc = (z.argmax(2) == y).float().mean(1)
                loss = -z.log_softmax(2)[:, torch.arange(len(P)), y].mean(1)
                # Dimensions of linear memory the answer uses: singular values of the best linear map from inputs to scores.
                c = z - z.mean(2, keepdim=True)
                L = torch.linalg.svdvals(torch.einsum("bn,kbo->kno", P, c) / len(P))
                log.append(torch.stack([(on >= 0.95).sum(1).float(), ((on > 0.05) & (on < 0.95)).sum(1).float(), acc, loss, (L > 0.1 * L[:, :1]).sum(1).float()], 1).numpy())
        x = torch.randn(1024, n, generator=g)
        y = x.topk(2, 1).indices[:, 1]
        z = forward(W, x)
        loss = torch.nn.functional.cross_entropy(z.flatten(0, 1), y.repeat(nets), reduction="sum") / 1024
        (G,) = torch.autograd.grad(loss, W)
        with torch.no_grad():
            lr = 0.01 * (u + 1) / 16384
            m += 0.1 * (G - m)
            v.mul_(0.999).add_(0.001 * G * G)
            W.mul_(1 - 0.001 * lr).sub_(lr * m / (1 - 0.9 ** (u + 1)) / ((v / (1 - 0.999 ** (u + 1))).sqrt() + 1e-8))
    return np.array(log)


if __name__ == "__main__":
    n, d = map(int, sys.argv[2:4])
    nets, updates = map(int, sys.argv[4:6]) if len(sys.argv) > 4 else (12, 2048)
    r = run(n, d, nets, updates)
    np.save(f"{sys.argv[1]}/bill-{n}-{d}.npy", r)
    q = r[len(r) // 2 :].mean(0)
    print(f"length {n:2d} width {d:2d}  always-on {q[:, 0].mean():5.2f} [{q[:, 0].min():.1f}, {q[:, 0].max():.1f}]  switching {q[:, 1].mean():5.2f}  accuracy at end {r[-1, :, 2].mean():.2f}  linear dimensions {q[:, 4].mean():.1f}", flush=True)
