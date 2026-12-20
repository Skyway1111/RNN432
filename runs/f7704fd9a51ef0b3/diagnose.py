"""Assess how much calibration helps on other development starts."""
import numpy as np

from weights import arrays, BLOCKS, regress


def variants(x0, s, j, k):
    d = s[:, :j+1, 0, k].transpose(0, 2, 1)
    z = d[..., -1]
    recent, m, v = s[:, j, 1:, k].transpose(1, 0, 2)
    z0 = x0[..., 0]
    ff = {"trajectory": d,
          "traj+w": np.concatenate([d, z0[..., None]], -1),
          "traj+prior": np.concatenate([d, x0], -1)}
    norms = np.stack([abs(z), np.sign(z), abs(recent), np.sign(recent), np.maximum(abs(z)-1, 0),
                      np.sign(z)*np.maximum(abs(z)-.5, 0)], -1)
    ff["traj+mag"] = np.concatenate([d, z0[..., None], norms], -1)
    ff["traj+p+mag"] = np.concatenate([d, x0, norms], -1)
    ff["traj+mv"] = np.concatenate([d, x0, np.stack([m/np.sqrt(v+1e-15), np.log(v+1e-15)], -1)], -1)
    return ff


def run():
    w0, p, y, sim, n = arrays(False)
    s = sim["U"]
    for j in [2, 4, 5]:
        g = y[:, j, :2]
        print(j, "SSE contributions (%)", np.round([np.sum(g[:, :, k]**2,(0, 2))/np.sum(g**2,(0, 2))*100 for k in BLOCKS], 2))
        pred = {}
        for b, k in enumerate(BLOCKS):
            for name, x in variants(p[b], s, j, k).items():
                for fold in range(4):
                    idx = np.arange(n) % 4 == fold
                    tr = np.where(~idx)[0]
                    z = regress(np.concatenate([x[~idx], x[idx]]), g[tr, :, k].transpose(0, 2, 1), len(tr))
                    a = pred.setdefault(name, np.zeros_like(g))
                    a[idx, :, k] = z.transpose(0, 2, 1)
        for name, est in pred.items():
            def err(k):
                return ((est[:, :, k]-g[:, :, k])**2).sum((0,2))/(g[:, :, k]**2).sum((0,2))
            print(name, np.round(np.array([err(k) for k in (*BLOCKS, slice(None))]).T, 4).ravel())


if __name__ == "__main__":
    run()
