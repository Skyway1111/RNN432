"""Rank exchange for iid Gaussian inputs. The last axis indexes descending ranks."""
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '.cache'
SEED = 875000
CUT = 16384
END = 20480
ARMS = 'NEXHIJRK'
POST = 'NEUV'
TIMES = (128, 512, 1024, 2048, 4096, 8192, 12288, CUT)
AFTER = (16, 64, 128, 256, 512, 1024, 2048, 4096)
KEYS = [('N', 0)] + [(a, t) for t in TIMES for a in ARMS] + [(a, CUT+t) for t in AFTER for a in POST]
LR = [.01*(min(t/16384, 1.)*max(.01**(2*t/2**20), .01)) for t in range(END)]


def rank_mean(n):
    """E[mass on maximum] = 1 - (q+1) integral_0^1 w^(q+1)/(q-(q-1)w) dw."""
    with localcontext() as ctx:
        ctx.prec = 60
        q = Decimal(n-2)
        if q == 1:
            return float(1/3)
        v = q.ln()/(q-1)
        for m in range(1, n):
            v = (q*v-Decimal(1)/m)/(q-1)
        return float(1-(q+1)*v)


R = rank_mean(10)


def masses(u, q=8):
    m, s, t = np.moveaxis(u, -1, 0)
    a = q*(1-m)/(s+q*(1-m))
    b = t/(t+q*(1-s))
    return np.stack((a, (1-a)-b, b), -1)


def ranks(x):
    order = x.argsort(axis=1)[:, -1:-4:-1].copy()
    return order, masses(ndtr(np.take_along_axis(x, order, 1)), x.shape[1]-2)


def probs(x):
    order, v = ranks(x)
    out = np.zeros_like(x)
    np.put_along_axis(out, order, v, 1)
    return out
