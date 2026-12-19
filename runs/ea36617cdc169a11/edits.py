"""Weight, optimizer-state and update interventions in the sign-ordered two-unit model."""
import numpy as np
from scipy.special import expit

from az import centers as c, overlap as o

POWER = {
    "N": (9,9,9,0,0), "U0": (0,0,9,0,0), "U-": (-1,-1,9,0,0), "U+": (1,1,9,0,0),
    "R0": (9,9,0,0,0), "R-": (9,9,-1,0,0), "R+": (9,9,1,0,0),
    "viaP": (9,9,2,0,0), "viaA": (9,9,3,0,0),
    "both": (0,0,0,0,0), "law": (1,1,-1,0,0),
    "Ulen": (0,0,9,1,0), "Rlen": (9,9,0,1,0),
    "Ufix": (0,0,9,2,0), "Rfix": (9,9,0,2,0),
    "drop": (9,9,9,0,1), "double": (9,9,9,0,2), "sham": (9,9,9,0,3),
}
RHO = .10


def orient(x):
    j = (x[:, 0, 0] < 0).astype(int)
    order = np.c_[j, 1-j]
    rr = (order[:, :, None]*2 + order[:, None, :]).reshape(-1, 4)
    return np.c_[order, 2+rr, 6+order, 8+order]


def reference(x, age):
    """Keep S, mean λ and geometric mean input. Enforce reflection symmetry of W,m,v."""
    t, _, v = c.pack(x, age)
    A, B, l, _ = c.coord(t)
    t[:, :2] = np.sqrt(np.prod(t[:, :2], 1))[:, None]
    t = c.rebuild(t, (A+B)/2, (A+B)/2, np.repeat(l.mean(1,keepdims=True),2,1),
                  np.tile([1.,-1.], (len(t),1)))
    h = np.zeros_like(x)
    h[:, 0, :2] = x[:, 0, :2]
    h[:, 0] = c.expand(h[:,0], t)
    v = np.sqrt(v * v[:, [1,0,3,2,7,6,5,4]]) * (1-.999**age)
    h[:, 2][np.arange(len(t))[:,None], orient(h)] = v[:, [0,1,4,5,6,7,2,3,2,3]]
    return h


def shift(x, age, dx, dy):
    t = c.pack(x, age)[0]
    A, B, l, h = c.coord(t)
    C = (A+B)*expit(np.log(A/B)+dx+dy)
    t[:, :2] *= np.exp([dx/2, -dx/2])
    z = c.rebuild(t, C, A+B-C, l, h)
    u = x.copy()
    u[:, 0] = c.expand(x[:,0], z)
    return u


def gauge(x, target, sign, common=False):
    """Positive unit scaling. Match the full ten-weight displacement to a specified edit."""
    s = np.ones((len(x), 2)) if common else np.sign(x[:, 0, :2])
    dist = ((target[:,0]-x[:,0])**2).sum(1)

    def change(k):
        m = np.exp((sign*k[:,None])*s)
        r = (m[:,:,None]/m[:,None,:]).reshape(-1,4)
        return x[:,0] * np.c_[m,r,1/m,1/m]

    lo, hi = np.zeros(len(x)), np.ones(len(x))
    for _ in range(54):
        mid = (lo+hi)/2
        above = ((change(mid)-x[:,0])**2).sum(1)>dist
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    u = x.copy()
    u[:,0] = change(hi)
    np.testing.assert_allclose(((u[:,0]-x[:,0])**2).sum(1), dist, atol=1e-12, rtol=1e-11)
    return u


def bias(x, dx, dy):
    """Multiplier exp(dx) in the ratio of inverse RMS input moments, exp(dy) on readouts."""
    u = x.copy()
    s = np.sign(x[:,0,:2])
    u[:,2,:2] *= np.exp(-dx*s)
    u[:,2,6:] *= np.tile(np.exp(-dy*s), (1,2))
    return u


def cross(x, k):
    u = x.copy()
    if k == "R":
        u[:,2,2:6] = x[:,2,2:6][:,::-1]
    else:
        j = 1 if k == "M" else 2
        for a in [0,6,8]:
            u[:,j,a:a+2] = (1 if j==2 else -1)*x[:,j,a:a+2][:,::-1]
    return u


def forks(x, age, family):
    sym = family == "sym"
    base = reference(x, age) if sym else x
    arms, cfg = {}, []
    def add(name, state, policy="N"):
        assert name not in arms
        arms[name] = state
        cfg.append(POWER[policy])
    add("start", base)
    if family == "real":
        for tag in ["V","M","R"]:
            add("cross"+tag, cross(x, tag))
        for tag in ["U0","U-","U+","R0","R-","R+","Ulen","Rlen","both","law","drop","double","sham"]:
            add(tag, x, tag)
    for sign, suffix in [(-1., "-"),(1., "+")]:
        a = sign*RHO
        d = shift(base, age, a, a)
        for name, state in [("D",d), ("X",shift(base,age,2*a,0)), ("Y",shift(base,age,0,2*a)),
                            ("G",gauge(base,d,sign)), ("C",gauge(base,d,sign,True)),
                            ("V",bias(base,a,a)), ("J",bias(base,a,-a)),
                            ("with",bias(d,a,a)), ("against",bias(d,-a,-a))]:
            add(name+suffix,state)
        if sym:
            for tag in POWER:
                if tag!="N":
                    add(tag+suffix,d,tag)
    states = np.stack(list(arms.values()),1)
    policy = np.array(cfg,np.int32)
    W = states[:,:,0].reshape(-1,10)
    raw = np.broadcast_to(base[:,None,0],states[:,:,0].shape).reshape(-1,10)
    assert o.oriented(W).all()
    diff = o.mass(W,raw)
    assert np.max(diff[:,3:5]) < 1e-12
    for name in ["margin", "cut", "lambda0"]:
        u,v = o.solve(W)[name], o.solve(raw)[name]
        if name=="margin":
            u,v = u.sum(1),v.sum(1)
        np.testing.assert_allclose(u,v,atol=1e-11,rtol=1e-11)
    return np.array(list(arms)), states, policy
