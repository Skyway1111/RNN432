"""Frozen support forecasts and an independent angular derivative check."""
from hashlib import sha256
from itertools import pairwise
from math import atan, cos, pi, sin, sqrt
from pathlib import Path

import numpy as np

from az import tiny
from experiments.tiny_forecast import q

HERE = Path(__file__).resolve().parent
SEEDS = np.arange(943000, 945048)
CUT = 1536


def angular(w, first=None):
    """Integrate the weak CE term and its gradient. If first is given, keep it fixed."""
    a, R, O = tiny.unpack(w)
    d = O[1] - O[0]
    b = a if first is None else first
    total = 0.
    g = np.zeros_like(w)
    ga, gR, gO = tiny.unpack(g)
    for s in (-1, 1):
        prev = np.maximum(s*b, 0)
        c = R @ prev
        # x=s*r*cos(theta), y=r*sin(theta). Split at all gates and y=x.
        cuts = {-pi/2, s*pi/4, pi/2, *(atan(-cj/aj) for aj, cj in zip(a, c) if aj)}
        for lo, hi in pairwise(sorted(cuts)):
            mid = (lo+hi)/2
            t = 1 if mid > s*pi/4 else -1
            gate = a*sin(mid) + c*cos(mid) > 0
            dy, dx = t*(cos(lo)-cos(hi)), t*(sin(hi)-sin(lo))
            z = gate * (a*dy + c*dx)
            total += d @ z
            gO[0] -= z
            gO[1] += z
            ga[:] += gate*d*dy
            gR[:] += np.outer(gate*d, prev)*dx
            if first is None:
                ga[:] += ((gate*d) @ R) * (s*b > 0) * s*dx
    k = sqrt(pi/2)/(4*pi)  # E[r] times angle density times CE slope
    return total*k, g*k


def check_angular():
    w = np.stack([tiny.initial(i) for i in range(32)])
    zeros = w[:4].copy()
    zeros[:2, 0] = 0
    zeros[2:, 2:6] = -np.eye(2).ravel()
    rows = np.vstack([w, zeros])
    for feedback in (True, False):
        gradients = tiny.teacher(rows, feedback)
        numeric = []
        for x in w:
            b = None if feedback else x[:2]
            numeric.append([(angular(x+h, b)[0]-angular(x-h, b)[0])/2e-6 for h in 1e-6*np.eye(10)])
        exact = np.array([angular(x, None if feedback else x[:2])[1] for x in rows])
        err = abs(gradients-exact).max()
        diff = abs(gradients[:len(w)]-numeric).max()
        print(f'feedback={feedback} angular gradient (32 starts + 4 kinks) max {err:.3g}, '
              f'central differences (32 starts x 10 at 1e-6) max {diff:.3g}')
        assert err < 2e-15 and diff < 1e-8


def side(w):
    return np.sign(w[:, :2]).mean(1)


def predictions():
    x = np.stack([tiny.initial(int(i)) for i in SEEDS])
    full, det = [tiny.forecast(x, feedback=f) for f in (True, False)]
    F, H = side(full), side(det)
    assert np.isin([F, H], [-1, 0, 1]).all()
    print('sha256 flat initial and stacked [full, detached] f64',
          sha256(x.tobytes()).hexdigest(), sha256(np.stack([full, det]).tobytes()).hexdigest())
    print('forecast F to H, rows/columns + 0 -')
    for f in (1, 0, -1):
        print(f, *[np.sum((F == f) & (H == h)) for h in (1, 0, -1)])
    print('G', sum(F != H), 'net detached minus ordinary predicted both', np.mean(H == 0)-np.mean(F == 0))
    return x, full, det


def freeze():
    check_angular()
    x, full, det = predictions()
    table = np.column_stack([SEEDS, side(full), side(det), q(x), side(x)])
    body = 'seed,F,H,q,a\n' + ''.join('%d,%d,%d,%d,%d\n' % tuple(row) for row in table)
    target = HERE/'forecasts.csv'
    if target.exists():
        assert target.read_text() == body
    else:
        target.write_text(body)
    print('forecasts.csv sha256', sha256(body.encode()).hexdigest())


if __name__ == '__main__':
    freeze()
