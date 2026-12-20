"""Separate realization noise, a common forecast bias and initialization-specific error."""
import numpy as np

from behavior import EYE, forward, get, labels, panel
from paths import CUTS, IDX, ROOT, TMP, budget
from weights import fields, load, panel as movement


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def cross(x):
    """Delete-one pseudovalues for mean i != j dot(x_i, x_j)."""
    n = len(x)
    row = dot(x, x.sum(0)-x)/(n-1)
    return (2*(n-1)*row-n*row.mean())/(n-2)


def separate(a, b, p, mass=1.):
    # Rows are initializations. A and B are independent conditional on W0.
    u, v, f = (np.asarray(x, float).reshape(len(a), -1) for x in (a,b,p))
    mean = (u+v)*.5
    h = .5*dot(u-v,u-v)
    total = .5*(dot(u,u)+dot(v,v))-cross(mean)
    risk = .5*(dot(f-u, f-u)+dot(f-v, f-v))
    bias2 = cross(mean-f)
    skill = total-risk+bias2
    return np.stack([h, total, total-h, risk, bias2, skill], -1)/mass


def check():
    # Explicit distinct-start comparisons on fixed tiny arrays.
    x = np.arange(24).reshape(6, 4)/4
    y = np.roll(x, 2, 0) + 3
    p = x*.3
    d = separate(x,y,p)
    pairs = [(i,j) for i in range(len(x)) for j in range(len(x)) if i != j]
    h = np.mean([np.sum((a[i]-b[j])**2)*.5 for i,j in pairs for a in (x,y) for b in (x,y)])
    s = np.mean([np.dot(p[i]-p[j], (x[i]+y[i]-x[j]-y[j] - p[i]+p[j])*.5) for i,j in pairs])
    np.testing.assert_allclose(d.mean(0)[[1,5]], [h,s], atol=1e-12)


def audit_weights(out, w0):
    a, b = [movement(w0, load("test", k)[:, IDX].astype(float)) for k in (1, 2)]
    u = np.load(TMP/"w-U.npy")
    for j, tag in enumerate(("W", "inc", "m", "v")):
        out[tag] = np.stack([separate(a[:, t, j], b[:, t, j], u[:, t, j]) for t in range(6)], 1)
    # Rare large negative edges. The union uses outcomes, the virtual column does not.
    w = [w0+t[:, -1, 0] for t in (a, b, u)]
    sim = load("test", "U")[:, -1, 0].astype(float)
    sa, sr, so = fields(sim)
    ra, rb, pred = [fields(t)[1] for t in w]
    mask = (ra < -3) | (rb < -3) | (sr < -3)
    col = np.arange(16)[None, None, :] == sa.argmax(1)[:, None, None]
    col = np.broadcast_to(col, mask.shape)
    for j, label in ((0, "W"), (1, "inc")):
        target1, target2, f = [fields(t[:, -1, j])[1] for t in (a,b,u)]
        mse = .5*((target1-f)**2+(target2-f)**2)
        floor = .5*(target1-target2)**2
        frozen = .5*(target1**2+target2**2)
        for k, region in (("severe", mask), ("column", col), ("all", np.ones_like(mask))):
            out[f"{label}-{k}"] = np.stack([region.sum((1, 2)), (region*mse).sum((1,2)),
                                             (region*floor).sum((1,2)), (region*frozen).sum((1,2))], -1)
    def edge(x):
        return np.argmin(x.reshape(len(x), -1), axis=-1)
    ea, eb, ep = map(edge, (ra, rb, sr))
    out["edge"] = np.stack([.5*((ea==ep)*1.+(eb==ep)), ea==eb, .5*((ea%16==ep%16)*1.+(eb%16==ep%16)),
                            ea%16==eb%16, ea//16==eb//16], -1)
    severe = np.stack([(x.min((1,2)) < -3) for x in (ra,rb,sr)], -1)*1.
    out["spike-indicator"] = severe
    out["spike"] = separate(*severe.T)
    out["concentration"] = np.stack([.5*((ra < -3).sum((1,2))+(rb < -3).sum((1,2))),
                                      .5*((ra**2*(ra < -3)).sum((1,2))+(rb**2*(rb < -3)).sum((1,2))),
                                      .5*((ra**2).sum((1,2))+(rb**2).sum((1,2)))], -1)
    # Named initialized candidate vs the actual high-magnitude edge on each sibling.
    out["virtual-column-and-edge"] = np.stack([sa.argmax(1), ep, ea, eb], -1)
    print("weights, sparse edge accounting", budget())


def audit_choices(out, w0):
    y = labels(panel("eval"))
    u = np.load(TMP/"law-U.npy", mmap_mode="r")
    raw = np.load(TMP/"w-U.npy", mmap_mode="r")
    ch = [get(f"test{k}", "eval").argmax(-1).astype(np.int8) for k in (1,2)]
    role = [get(f"test{k}", "role") for k in (1,2,"U")]
    role_eye = np.eye(17)
    for t in range(len(CUTS)):
        a,b = (c[:,t] for c in ch)
        q = u[:,t].astype(float)
        n = len(y)
        qe = 1-q[:, np.arange(n), y]
        r = {
            "choice": separate(EYE[a], EYE[b], q, n),
            "mistake": separate(a!=y, b!=y, qe, n),
            "role": separate(*(role_eye[g[:,t]] for g in role))}
        for name, value in r.items():
            out.setdefault(name, []).append(value)
    for name in ("choice", "mistake", "role"):
        out[name] = np.stack(out[name], 1)
    # Evaluate the point forecast of the weights as an RNN, without retraining.
    for j in (2,5):
        x = panel("eval")
        choice = np.stack([forward(f, x).argmax(-1) for f in w0+raw[:,j,0]])
        vals = []
        for g in ch:
            t = g[:, j]
            err = t != y
            same = choice == t
            vals.append(np.stack([(choice == y).mean(1),same.mean(1),
                                  (same & err).sum(1)/err.sum(1)], -1))
        out[f"mean-model-{j}"] = np.mean(vals, 0)
    print("choice, error and point-forecast model", budget())


def main():
    check()
    out = {}
    w0 = load("test",0).astype(float)
    audit_weights(out, w0)
    audit_choices(out, w0)
    d = np.load(ROOT/"metrics.npz")
    for tag, key in (("choice", "brier"), ("mistake", "errbrier")):
        np.testing.assert_allclose(out[tag][...,0], d[f"{key}-floor"], atol=1e-10)
        np.testing.assert_allclose(out[tag][...,3], d[f"{key}-U"], atol=1e-10)
    for j, tag in enumerate(("W","inc","m","v")):
        np.testing.assert_allclose(out[tag][...,0], d["sse-floor"][:,:,j], atol=1e-10)
        np.testing.assert_allclose(out[tag][...,3], d["sse-U"][:,:,j], atol=1e-10)
    for j, key in enumerate(("A","G")):
        out[key] = np.stack([separate(get("test1","ag")[:,t,j], get("test2","ag")[:,t,j],
                                      d["ag-Ucal"][:,t,j]) for t in range(6)], 1)
    out["clock"] = separate(*d["clock-ab"].T, d["clock-Ucal"])
    assert all(np.isfinite(a).all() for a in out.values())
    np.savez_compressed(ROOT/"detail.npz", **out)
    print("All accounting identities pass", budget())


if __name__ == "__main__":
    main()
