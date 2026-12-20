"""Pooled by block and equivariant to hidden-unit relabeling. Fit on development only."""
import numpy as np
from scipy.special import softmax

from paths import BASE, CUTS, IDX, ROOT, TMP, sha

BLOCKS = (slice(0, 16), slice(16, 272), slice(272, 432))
METHODS = "FUCQ"


def load(name, tag):
    return np.load(TMP/f"{name}{tag}.npy", mmap_mode="r")


def fields(w):
    return w[..., :16], w[..., 16:272].reshape(*w.shape[:-1], 16, 16), w[..., 272:].reshape(*w.shape[:-1], 10, 16)


def gradient(w, x, y):
    """One independent field at initialization. No learner intermediates."""
    a, r, o = fields(w)
    h = [np.zeros((len(x), 16))]
    for t in range(10):
        h.append((h[-1] @ r.T + x[:, t:t+1]*a).clip(0))
    d = y-softmax(h[-1] @ o.T, axis=1)
    f = d @ o
    dr, da = np.zeros_like(r), np.zeros_like(a)
    for t in range(9, -1, -1):
        f *= h[t+1] > 0
        da += x[:, t] @ f
        dr += f.T @ h[t]
        f = f @ r
    return np.concatenate([da, dr.ravel(), (d.T @ h[-1]).ravel()])/len(x)


def prior(w):
    """Initial parameter, network position and first independent descent field."""
    x = np.random.default_rng(BASE+3300).standard_normal((2048, 10))
    y = np.eye(10)[x.argsort(1)[:, -2]]
    g = np.stack([gradient(f, x, y) for f in w])
    a, r, o = fields(w)
    rr = r.diagonal(axis1=1, axis2=2)
    contrast = o-o.mean(1, keepdims=True)
    c = contrast[:, -1]
    l = contrast[:, -2]
    carry = np.einsum('nij,nj->ni', r, a.clip(0))
    features = (
        [a, abs(a), np.sign(a), rr, c, l, a*c, carry, contrast.std(1)],
        [r, abs(r), r.swapaxes(1, 2), np.eye(16), rr[:, :, None], rr[:, None, :],
         a[:, :, None], a[:, None, :], a[:, :, None]*a[:, None, :],
         (a[:, :, None] > 0)*(a[:, None, :] > 0), c[:, :, None]*a[:, None, :],
         contrast[:, :-1].swapaxes(1, 2) @ contrast[:, 1:], r @ r],
        [o, abs(o), contrast, a[:, None, :], rr[:, None, :], carry[:, None, :],
         c[:, None, :], np.arange(10)[None, :, None], np.arange(10)[None, :, None] == 9,
         (np.arange(10)[None, :, None] == 9)*a[:, None, :]])
    out = []
    for j, f in enumerate(features):
        z = np.stack(np.broadcast_arrays(*f), -1).reshape(len(w), -1, len(f))
        u = g[:, BLOCKS[j]]
        out.append(np.concatenate([z, np.stack([u, np.sign(u), np.sign(u)*np.sqrt(abs(u))], -1)], -1))
    return out


def panel(w0, path):
    """Endpoints are movement since W0, last doubling increment, m and v."""
    w, m, v = path[:, :, 0], path[:, :, 1], path[:, :, 2]
    return np.stack([w-w0[:, None], np.diff(w, axis=1, prepend=w0[:, None]), m, v], axis=2)


def regress(x, y, n):
    p = x.reshape(-1, x.shape[-1])
    z = p[:n*x.shape[1]]
    loc = z.mean(0)
    sd = z.std(0)
    a = (p-loc)/np.where(sd > 1e-13, sd, 1.)
    train = a[:len(z)]
    y = y.reshape(-1, y.shape[-1])
    mu = y.mean(0)
    gram = train.T @ train
    ridge = .015*len(train)
    beta = np.linalg.solve(gram + ridge*np.eye(len(gram)), train.T @ (y-mu))
    return (mu + a[len(z):] @ beta).reshape(len(x)-n, x.shape[1], -1)


def predict(w0, pri, target, sim=None):
    n = len(target)
    shape = (len(w0)-n, len(CUTS), 4, 432)
    out = np.empty(shape)
    sh = np.zeros(shape)
    for j in range(len(CUTS)):
        for k, block in enumerate(BLOCKS):
            x = pri[k]
            y = target[:, j, :, block].transpose(0, 2, 1)
            if sim is not None:
                s = sim[:, j, :, block].transpose(0, 2, 1)
                d, inc, m, v = np.moveaxis(s, -1, 0)
                raw = s[:n]
                shrink = (raw*y).sum((0, 1))/np.maximum((raw**2).sum((0, 1)), 1.e-50)
                sh[:, j, :, block] = (s[n:]*shrink).transpose(0, 2, 1)
                extra = [d, inc, m, v, abs(d), np.sign(d), np.sqrt(v),
                         m/(1e-8+np.sqrt(v)), d*abs(d), np.sign(inc)]
                for age in range(j-1):
                    extra.append(sim[:, age, 0, block])
                x = np.concatenate([x, np.stack(extra, -1)], -1)
            out[:, j, :, block] = regress(x, y, n).transpose(0, 2, 1)
    out[:, :, 3] = out[:, :, 3].clip(0)
    sh[:, :, 3] = sh[:, :, 3].clip(0)
    return out, sh


def arrays(test):
    w0 = np.asarray(load("dev", 0), dtype=float)
    n = len(w0)
    target = panel(w0, load("dev", 1)[:, IDX].astype(float))
    if test:
        w0 = np.concatenate([w0, load("test", 0)])
    pri = prior(w0)
    sim = {}
    for k in METHODS:
        a = load("dev", k)[:, IDX]
        if test:
            a = np.concatenate([a, load("test", k)[:, IDX]])
        sim[k] = panel(w0, a.astype(float))
    return w0, pri, target, sim, n


def trajectory(w0, y, sim, strength=.10, limit=1.5):
    m, t, _, _ = sim.shape
    n = len(y)
    out = np.empty((m-n, t, 2, 432))
    for b in BLOCKS:
        for j in range(t):
            d = sim[:, :j+1, 0, b].transpose(0, 2, 1)
            x = np.concatenate([w0[:, b, None], d], -1)
            e = (d[:n, :, -1]**2).sum(1)
            z = (y[:, j, 0, b]**2).sum(1)
            wt = np.minimum(1., limit/np.maximum(e/np.median(e), z/np.median(z)))
            size = wt.sum()*x.shape[1]
            wt = wt[:, None, None]/size
            loc = (wt*x[:n]).sum((0, 1))
            sc = np.sqrt((wt*(x[:n]-loc)**2).sum((0, 1)))
            f = (x-loc)/sc
            targets = y[:, j, :2, b].transpose(0, 2, 1)
            mu = (wt*targets).sum((0, 1))
            mat = np.einsum('nbi,nbj->ij', wt*f[:n], f[:n])
            rhs = np.einsum('nbi,nbj->ij', wt*f[:n], targets-mu)
            beta = np.linalg.solve(mat+strength*np.eye(len(mat)), rhs)
            out[:, j, :, b] = (mu+f[n:] @ beta).transpose(0, 2, 1)
    return out


def train():
    w0, pri, y, allsim, n = arrays(True)
    out = {"init": predict(w0, pri, y)[0], "mean": np.broadcast_to(y.mean(0), (len(w0)-n, *y.shape[1:]))}
    for k in (*METHODS, "UF", "UQ"):
        s = np.mean([allsim[t] for t in k], axis=0)
        rich, simple = predict(w0, pri, y, s)
        out[k] = simple.copy()
        out[k][:, :, :2] = trajectory(w0, y, s)
        if len(k) == 1:
            out[k+"s"], out[k+"x"], out[k+"r"] = simple, rich, s[n:]
    # Fit through 16384 only. Apply equal relative age coefficients one doubling later.
    s = allsim["U"]
    shifted = np.concatenate([s[:n, :-1], s[n:, 1:]], axis=0)
    transfer = trajectory(w0, y[:, :-1], shifted)[:, -1]
    np.save(TMP/"transfer.npy", transfer)
    print("age transfer", sha(transfer))
    for k, a in out.items():
        assert np.isfinite(a).all()
        print(k, a.shape, sha(a))
        np.save(TMP/f"w-{k}.npy", a)
    # Keep a usable forecast for one entire start in the evidence.
    np.savez_compressed(ROOT/"example.npz", initialization=w0[n], ages=CUTS,
                        mean_weights=w0[n, None]+out["U"][0, :, 0],
                        increment=out["U"][0, :, 1], m=out["U"][0, :, 2],
                        v=out["U"][0, :, 3], virtual_weights=w0[n, None]+out["Ur"][0, :, 0])


def cv():
    w0, p, y, sim, n = arrays(False)
    gt = []
    scores = {}
    for j in range(4):
        idx = np.arange(n) % 4 == j
        ids = np.r_[np.where(~idx)[0], np.where(idx)[0]]
        gt.append(y[idx])
        for k in ["init", *METHODS]:
            pred, sh = predict(w0[ids], [a[ids] for a in p], y[~idx], None if k == "init" else sim[k][ids])
            scores.setdefault(k, []).append(pred)
            if k != "init":
                scores.setdefault(k+"s", []).append(sh)
    g = np.concatenate(gt)
    for k, a in scores.items():
        stat = np.sum((np.concatenate(a)-g)**2, axis=(0, 3))/np.sum(g*g, axis=(0, 3))
        print(k, "4-fold held dev W/inc/m/v SSE vs frozen")
        print(np.round(stat, 5))
    for tag in METHODS:
        s = sim[tag]
        print(tag, "dev ratios pooled ΔW norms, v mean, (sim−truth) projection on truth")
        print(np.round(np.array([np.sqrt(np.sum(s[:, :, 0]**2, (0, 2))/np.sum(y[:, :, 0]**2, (0, 2))),
                                 s[:, :, 3].mean((0, 2))/y[:, :, 3].mean((0, 2)),
                                 ((s[:, :, 0]-y[:, :, 0])*y[:, :, 0]).sum((0, 2))/np.sum(y[:, :, 0]**2, (0, 2))]).T, 5))


if __name__ == "__main__":
    import sys
    train() if sys.argv[1] == "seal" else cv()
