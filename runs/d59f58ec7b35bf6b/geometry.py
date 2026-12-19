"""Initializations and exact state decompositions."""
import numpy as np

from cube import H, L, TAIL, Y, prefix, unpack
from engine import coords, expand, with_channel


def paired(seeds, equal=False):
    a = np.stack([np.random.default_rng([int(i), 3]).uniform(-1, 1, 5) for i in seeds])
    x = np.zeros((len(a), 7))
    r = .2*a[:, 0]+.25
    x[:, 0] = np.log(r/(.9-r))
    x[:, 1:3] = (L+H)/2+a[:, 1:3]*(H-L)/2
    if equal:
        x[:, 1:3] = x[:, 1:3].mean(1)[:, None]
    x[:, 5:7] = abs(a[:, 3:5])*[1., -1.]
    return x, x[:, 1:3].mean(1)*(6/9)


def odd(x, y):
    a = np.column_stack((x, y, -y, -x))
    return a/np.linalg.norm(a, axis=1, keepdims=True)


def direction(m, r, alpha=1., left=None):
    """m = v times the initial sign mass. Exchanging the first two sender entries negates alpha."""
    if left is None:
        left = odd(-r, np.ones_like(r))
    tilt = alpha*(2+m+r*m)/(m-r*m)
    right = odd(1-tilt, 1+tilt)
    return left[:, :, None]*right[:, None]


def basis(seeds):
    x, m = paired(seeds, equal=True)
    x[:, 5:] = [1., -1.5]
    y = coords(x, m)
    net = expand(y)
    q = np.c_[net[:, :4], y[:, [0, 1, 1, 0]], y[:, 2:6], net[:, 20:], np.zeros(len(seeds))]
    return q, m, y[:, 1]


def channel_logits(x, first, last):
    net = with_channel(x, first)
    a, _, o = unpack(net)
    k = prefix(net)[1]
    r = unpack(with_channel(x, last))[1]
    q = k@r.swapaxes(1, 2)
    return decode(q, a, o)


def decode(q, a, o, tail=TAIL/9):
    h = np.maximum(q[..., None, :]+a[..., None, None, :]*tail[..., None], 0)
    return h.reshape(*q.shape[:-2], -1, 4)@o.swapaxes(-1, -2)


def strict(z, teacher=0):
    target = Y[teacher]
    margin = z[..., np.arange(16), target]-np.maximum(z[..., 1], z[..., np.arange(16), 2-target])
    return margin > 0
