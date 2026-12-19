"""Initial-state forecasts, using eight signs and all six magnitude assignments."""
from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from az import field, teachers
import signs
from train import GRID

ORDERS = np.array(list(permutations(range(3))))
R = slice(4, 20)
FSEED = 1650200


@lru_cache(maxsize=1024)
def panel(seed, power=4):
    u = qmc.Sobol(3, scramble=True, seed=seed).random_base2(power)
    x = ndtri(.5+.5*u)[:, ORDERS].reshape(-1,3)
    x = (x[:,None]*signs.SIGNS[None]).reshape(-1,3)
    return x, signs.labels(x)


def moment(w, design, arm):
    x, y = design
    h, p = field.states(w, x)

    def g(k):
        adj = -p
        adj[np.arange(len(x)), y[k]] += 1
        return np.array(field.minibatch(w, x, h, adj))

    if arm == 'H-':
        ans = g('P')
        ans[:, R] = g('Q')[:, R]
        return ans
    return g(arm)


def predict(p, stops, seed=FSEED):
    """G is predicted from H at both signs, no data from G used."""
    w = field.unpack(p, 4, 3)
    result = {}
    for arm, end in stops.items():
        def at(net, j):
            return moment(net, panel(seed+j), arm)
        times = [t for t in GRID if 0 < t <= end]
        path = field.evolve(w, times, teachers.schedule(4, end), at)
        result[arm] = np.vstack([p, path])
    for k in 'PQLDNZ':
        g, v = moment(w, panel(seed+2000, 10), k)
        result['g'+k] = g
        result['v'+k] = g / (np.sqrt(v)+1e-8)
    return result
