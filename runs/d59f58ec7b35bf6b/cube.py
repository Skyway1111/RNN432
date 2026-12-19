"""Fixed 16 cases. Columns order −h,−l,l,h inside each signed prefix."""
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache'
SIGNS = np.array(list(product((-1, 1), repeat=2)))
PREF = SIGNS.prod(1)
TAIL = np.array([-8, -5, 5, 8])
X = np.column_stack(((SIGNS*[6, 9]).repeat(4, 0), np.tile(TAIL, 4)))
Y = np.array([np.where((PREF[:, None]*np.array([1, -1, 1, -1])).ravel() == t, 0, 2)
              for t in (1, -1)]+[X.argsort(1)[:, 1]])
L, H = 5/9, 8/9
CENSOR = 1025


def initial(seeds):
    from az.zoo import flat, initialize
    return np.array([flat(initialize(int(seed), (4, 3))) for seed in seeds])


def unpack(weights):
    a, r, o = np.split(weights, (4, 20), axis=-1)
    return a, r.reshape(*a.shape, 4), o.reshape(*a.shape[:-1], 3, 4)


def prefix(weights):
    a, r, _ = unpack(weights)
    h = np.maximum(a[..., None, :]*(SIGNS[:, :1]*(6/9)), 0)
    t = np.maximum(a[..., None, :]*SIGNS[:, 1:]+h@r.swapaxes(-2, -1), 0)
    return h, t, t@r.swapaxes(-2, -1)


def sector(weights):
    a, _, _ = unpack(weights)
    q = prefix(weights)[2]
    m = abs(a[..., None, :])
    z = np.where(abs(q) < L*m, 0, np.where(abs(q) > H*m, 2, 1))
    band = z == 1
    ext = (PREF[:, None]*np.sign(q)*(z == 2)).sum(-2)
    blind = ~(band.any((-2, -1)) | (ext != 0).any(-1))
    return blind, band, ext, z


def contrast(weights):
    """Closed form P−Q descent including both uses of R and all three of a."""
    a, r, o = unpack(weights)
    s, t, q = prefix(weights)
    c = o[..., 0, :]-o[..., 2, :]
    _, band, ext, _ = sector(weights)
    dq = -PREF[:, None]*band*(c*np.sign(a))[..., None, :]/16
    dt = (dq@r)*(t > 0)
    ds = (dt@r)*(s > 0)
    direct = (ext*(L-H)+L*(PREF[:, None]*np.sign(q)*band).sum(-2))/16
    da = direct*c+(SIGNS[:, 1:]*dt+(6/9)*SIGNS[:, :1]*ds).sum(-2)
    dr = dq.swapaxes(-1, -2)@t+dt.swapaxes(-1, -2)@s
    dc = direct*a-np.sign(a)*(PREF[:, None]*band*q).sum(-2)/16
    return np.concatenate((da, dr.reshape(*a.shape[:-1], 16), dc, dc*0, -dc), -1)


def logits(weights, x=X/9):
    a, r, o = unpack(weights)
    h = 0
    for j in range(3):
        h = np.maximum(x[..., j, None]*a[..., None, :]+(h@r.swapaxes(-2, -1) if j else 0), 0)
    return h@o.swapaxes(-2, -1)


def quick(weights, teacher=0):
    z = logits(weights)
    gap = z[..., 0]-z[..., 2]
    sign = 1-Y[teacher]
    y = z[..., np.arange(16), Y[teacher]]
    m = np.minimum(gap*sign, y-z[..., 1])
    return dict(acc=(m > 0).mean(-1), strict=(m > 0).all(-1), T=(gap*sign).mean(-1),
                margin=m.min(-1), correct=((m > 0).reshape(*m.shape[:-1], 4, 4).all(-1)).mean(-1))
