"""usage: push.py OUT BASE [BASE ...]   At 4,096 move one reading of the answers up or down at equal loss, by the smallest change of weights, then train on."""
import sys

from common import *
import torch

torch.set_num_threads(1)
SIZE = 0.0125  # one standard deviation between starts of the forward reading at 4,096
UP = torch.triu_indices(10, 10, 1)


def read(w, x, y):
    a, R, O = w[:16], w[16:272].view(16, 16), w[272:].view(10, 16)
    h = torch.zeros(len(x), 16)
    for t in range(10):
        h = torch.relu(h @ R.T + x[:, t, None] * a)
    z = h @ O.T
    loss = torch.nn.functional.cross_entropy(z, y)
    z = z - z.mean(1, keepdim=True)
    N = x.T @ z / len(x) / z.std()
    return N[UP[0], UP[1]].mean(), N[UP[1], UP[0]].mean(), loss


def push(w0, which, amount, seed):
    """Newton steps on two constraints (reading moves by amount, loss stays), each the smallest change relative to the size of the weights around it."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(16384, 10, generator=g)
    y = x.argsort(1)[:, -2]
    w0 = torch.tensor(w0)
    v = w0.view(-1) * 0 + 1
    c = w0.clone()
    v[:16], v[16:272], v[272:] = c[:16].pow(2).mean(), c[16:272].pow(2).mean(), c[272:].pow(2).mean()
    with torch.no_grad():
        r0 = read(w0, x, y)
    w = w0.clone()
    for _ in range(12):
        w.requires_grad_()
        r = read(w, x, y)
        J = torch.stack([torch.autograd.grad(r[q], w, retain_graph=True)[0] for q in (which, 2)])
        e = torch.stack([r0[which] + amount - r[which], r0[2] - r[2]]).detach()
        with torch.no_grad():
            # Cap a step at a quarter of the way so the linear model stays good.
            w = w + v * (J.T @ torch.linalg.solve((J * v) @ J.T, e)) * (0.25 if _ < 6 else 1.0)
        w = w.detach()
    with torch.no_grad():
        r = read(w, x, y)
    return w.numpy(), [float(q) for q in r0], [float(q) for q in r]


if __name__ == "__main__":
    for b in map(int, sys.argv[2:]):
        s = live([fresh(birth(b))], b, 0, 4096, keep=(4096,), checks=())[1][4096][0]
        W, R = [s[0]], []
        for which in (0, 1):
            for sign in (1, -1):
                w, r0, r1 = push(s[0], which, sign * SIZE, b)
                W.append(w)
                R.append((r0, r1))
        d = np.stack(W[1:3]) - s[0]
        g = np.random.default_rng([5839200, b])
        v = np.concatenate([np.full(16, s[0, :16].std()), np.full(256, s[0, 16:272].std()), np.full(160, s[0, 272:].std())]) * g.standard_normal(432)
        v *= np.linalg.norm(d, axis=1).mean() / np.linalg.norm(v)
        W += [s[0] + v, s[0] - v]
        acc, kept = live([np.stack([w, *s[1:]]).astype("f") for w in W], b, 4096, keep=(6144, 8192), checks=range(4608, END + 1, 512))
        np.savez(f"{sys.argv[1]}/push-{b}.npz", acc=acc, R=R, W0=np.stack(W), W1=kept[6144][:, 0], W2=kept[8192][:, 0])
        print(b, acc[:, -9:].mean(1).round(3), "moved", np.round([np.linalg.norm(w - s[0]) / np.linalg.norm(s[0]) for w in W[1:]], 3), "reading", np.round([(q[1][0] - q[0][0], q[1][1] - q[0][1], q[1][2] - q[0][2]) for q in R], 4).tolist(), flush=True)
