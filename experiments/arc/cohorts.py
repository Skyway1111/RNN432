"""Cohort identities, paired perturbations and disjoint input streams."""

from functools import cache
from hashlib import sha256
from io import BytesIO
from typing import NamedTuple

import numpy as np

from az import evidence, field, model

EXPECTED = {
    "ordinary": "71ddccbea63ad292b88ef07dcca80b4cbff6232d2167f004da580dd62951babd",
    "transfer": "a80d64eefb86d018b0d5d5b96618831ffd942753a1e58dbc1d3b805222ce8960",
}
FIXED_SEED = 5310000
SCALES = np.array([0.002, 0.004])


class Cohort(NamedTuple):
    offset: int
    units: int
    directions: int
    batch: int
    draws: int = 2**22


GROUPS = {
    "ordinary": Cohort(0, 192, 4, 16),
    "transfer": Cohort(192, 48, 4, 16),
    "clean": Cohort(240, 6, 0, 6, 2**26),
    **{k: Cohort(246 + 384 * j, 384, 1, 64) for j, k in enumerate(model.NAMES)},
}


def shards():
    for name, c in GROUPS.items():
        for j in range(0, c.units, c.batch):
            yield f"{name}-{j:03}", name, range(j, j + c.batch)


@cache
def trained(name):
    data = evidence.blob("arc-starts", name + ".npz")
    if sha256(data).hexdigest() != EXPECTED[name]:
        raise ValueError("checkpoint archive differs from precommitment")
    with np.load(BytesIO(data), allow_pickle=False) as z:
        start = 5300000 if name == "ordinary" else 5301000
        np.testing.assert_array_equal(z["init"], np.arange(GROUPS[name].units) + start)
        np.testing.assert_array_equal(z["steps"], [0, 16384, 65536, 1048576])
        np.testing.assert_array_equal(z["data_keys"], z["init"])
        expected = (
            16384
            if name == "ordinary"
            else np.random.default_rng(5179999).permutation(np.repeat([8192, 32768], 24))
        )
        np.testing.assert_array_equal(z["warmup"], expected)
        w = z["W"].astype(np.float64)
    if w.shape != (GROUPS[name].units, 432) or not np.isfinite(w).all():
        raise ValueError("invalid checkpoint")
    return w


@cache
def named(name):
    return field.pack(model.load(name)).astype(np.float64)


def perturb(w, uid, directions):
    z = np.random.default_rng([5330000, uid]).standard_normal((directions, 432))
    return np.vstack([w, (w + z[:, None, :] * SCALES[None, :, None]).reshape(-1, 432)])


def weights(name, i):
    c = GROUPS[name]
    if not 0 <= i < c.units:
        raise IndexError(i)
    w = trained(name)[i] if name in EXPECTED else named(model.NAMES[i] if name == "clean" else name)
    uid = c.offset + i
    return uid, perturb(w, uid, c.directions)


def grid_key(uid):
    return 5311000 + 5 * uid


def ref_key(uid, half):
    return [5340000, uid, half]


if __name__ == "__main__":
    # Schema check uses only development weights.
    tickets = [GROUPS[k].offset + i for _, k, s in shards() for i in s]
    assert tickets == list(range(2550))
    assert len({grid_key(i) + j for i in tickets for j in range(5)}) == 5 * len(tickets)
    assert grid_key(tickets[-1]) + 4 < 5330000
    print(len(list(shards())), "shards", len(tickets), "independent blocks")
