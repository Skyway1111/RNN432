"""Numerical and exact checks on the crossing-face derivation."""
import sys
from pathlib import Path

import numpy as np

from az import tiny
from experiment import edit
from field import KAPPA, R, limit, polar
from recount import side


def audit(meta, states):
    errors = []
    for row, state in zip(meta, states):
        _, _, j, p, _ = row
        arms = edit(row, state)[:, 0]
        center = arms[8]
        q, g, weak, constants = limit(center, j, p)
        for i, r in enumerate(R):
            near = center.copy()
            near[j], near[2+3*j] = -p*1.e-11, r
            exact = polar(near, j, p, 56, 96)
            label = p*tiny.teacher(near[None])[0, j]
            w = arms[3*i].copy()
            w[j] *= -1
            first = polar(w, j, p)
            second = polar(w, j, p, 56, 96)
            errors.append([abs(exact[0]-q[i]), abs(exact[1]-g[i]), abs(weak[i]-label),
                           *abs(np.subtract(first, second))])
    return np.asarray(errors)


def tests(z):
    root = (np.sqrt(4+2*np.sqrt(2))-np.sqrt(2))/2
    witness = np.array([1.e-4, 1., 1., -.5, 0., -1., 0., 0., -1., 0.])
    assert side(witness) == 1
    _, _, _, c = limit(witness, 0, 1)
    print("isolated full root analytic/numeric, G(1)", root, c[-2], c[-1])
    np.testing.assert_allclose(c[-2:], [root, KAPPA], atol=1e-12, rtol=0)
    errors = audit(z["meta"], z["state"])
    print("max absolute errors: Q limit, total limit vs A=-1e-11, weak vs teacher, Q and total finite quadrature")
    print("rows", len(errors), errors.max(axis=0))
    assert errors.max() < 1.e-6
    return errors


if __name__ == "__main__":
    errors = tests(np.load(sys.argv[1]))
    if len(sys.argv) > 2:
        np.save(Path(sys.argv[2]), errors)
