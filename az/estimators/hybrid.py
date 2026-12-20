"""Balance the last arrival among the top three by placement and integrate late arrivals."""

import ctypes
from functools import cache
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri

from az import field
from az.estimators import flow, refine
from az.native import F64, I32, INT, kernel

HIGH = 5.5
TOP = ndtr(HIGH)
ROLES = np.array(
    [(a, b, k) for i, j, k in combinations(range(10), 3) for a, b in ((i, j), (j, i))], np.int32
)
K = np.arange(2, 10)
MULT = K * (K - 1)
BASE_K = ROLES[:, 2] - 2
EARLY = MULT[:4].sum() / len(ROLES)
SETUP = 24_000
LINE = 720
NODE = 36
POWER = 1.25
POINTS = np.array([4, 4, 5, 5, 5, 6, 7, 9])
# Per-arrival prices from the first 32 development starts.
GC = np.array([24901, 20486, 16431, 12809, 9673, 6966, 4806, 3446])
PC = np.array([16728, 14953, 13174, 11385, 9596, 7811, 6048, 4323])
PREFIX = LINE + 17 + 222 * (K - 1)
POINT_COST = PREFIX + (PC - PREFIX) * POINTS / 8


def schedule(cap, costs):
    price = np.sqrt(costs)
    return np.maximum(1, np.rint(cap * 0.94 / (price @ MULT) / price)).astype(int)


def split(cap):
    """Separate caps prevent a slow early row from starving the late integral."""
    base = schedule(cap, GC)
    nominal = GC * MULT * base
    early_cap = SETUP + int((cap - 2 * SETUP) * nominal[:4].sum() / nominal.sum())
    cost = POINT_COST[:4]
    scale = 0.94 * (early_cap - SETUP) / np.sum(np.sqrt(cost) * MULT[:4])
    count = np.maximum(1, np.rint(scale / np.sqrt(cost))).astype(int)
    while count @ (MULT[:4] * cost) > 0.998 * (early_cap - SETUP) and count.max() > 1:
        count[np.argmax(count * np.sqrt(cost) * (count > 1))] -= 1
    late, early = base.copy(), base.copy()
    early[4:] = late[:4] = 0
    return early_cap, cap - early_cap, early, np.r_[count, np.zeros(4, int)], late


class Grid(NamedTuple):
    x: np.ndarray
    idx: np.ndarray
    widths: np.ndarray
    weight: np.ndarray
    tilt: np.ndarray


class Query(NamedTuple):
    grid: Grid
    cap: int
    spec: np.ndarray | None = None
    trial: np.ndarray | None = None

    @property
    def setup(self):
        return (
            SETUP + LINE * len(self.grid.x) + (NODE * len(self.trial) if self.trial is not None else 0)
        )

    def run(self, w, *, charge_all=False, unlimited=False):
        """Return accuracy, paid work, done, planned, setup, trials and work through the last full row."""
        limit = 2**48 if unlimited else self.cap - self.setup
        if limit <= 0:
            raise ValueError("setup exceeds cap")
        x, idx, _, weight, tilt = self.grid
        if self.trial is None:
            z = refine.sweep(field.unpack(w, 16, 10), x, idx, HIGH, limit, charge_all=charge_all)
            hit = z[:, :3].sum(1)
            price = z[:, 3]
        else:
            hit, price = points(w, x, self.spec, self.trial, limit, charge_all).T
        done = np.count_nonzero(price)
        if not done or price[done:].any():
            raise ArithmeticError("no valid prefix of completed rows")
        spend = self.setup + int(price.sum())
        if not unlimited and spend > self.cap:
            raise ArithmeticError("budget exceeded")
        paid = self.cap if done < len(x) else spend
        mass = weight[:done]
        value = 1 - np.sum(mass * ((1 - hit[:done]) * tilt[:done])) / np.sum(mass)
        return (
            value,
            paid,
            done,
            len(x),
            self.setup,
            0 if self.trial is None else len(self.trial),
            spend,
        )


def stratified(gen, rows, count, dim):
    """Each axis fills all bins within each role and all sub-bins across the group."""
    shape = (dim, rows, count)
    latin = gen.permuted(np.broadcast_to(np.arange(count), shape), axis=2)
    subs = gen.permuted(np.broadcast_to(np.arange(rows)[None, :, None], shape), axis=1)
    return (latin + (np.take_along_axis(subs, latin, axis=2) + gen.random(shape)) / rows) / count


@cache
def groups(repeats):
    return [np.flatnonzero(np.asarray(repeats)[BASE_K] == m) for m in np.unique(repeats)]


def lines(repeats, gen, power=POWER):
    """Stratify all ten axes within each role. Tilt the gap and reweight errors by the Jacobian."""
    parts, coords, seq, weights = [], [], [], []
    for where in groups(tuple(repeats)):
        m = repeats[BASE_K[where[0]]]
        if not m:
            continue
        u = stratified(gen, len(where), m, 10)
        coords.append(u.reshape(10, -1))
        parts.append(np.repeat(ROLES[where], m, axis=0))
        seq.append(((np.arange(m) + gen.random((len(where), m))) / m).ravel())
        weights.append(np.full(m * len(where), 1 / m))
    order = np.argsort(np.concatenate(seq))
    v = np.concatenate(coords, axis=1)[:, order]
    idx = np.ascontiguousarray(np.concatenate(parts)[order])
    coef = np.concatenate(weights)[order]
    d = 1 - np.sqrt(1 - v[1] ** power)
    b = (1 - d) * v[2]
    f = refine.fourth(v[0])
    x = refine.fill_ranks(idx, v.T, f, d, b)
    q = np.column_stack([b, d, 1 - b - d])
    return Grid(ndtri(x * TOP), idx, q, coef, power * v[1] ** (power - 1))


@cache
def engine():
    return kernel(
        __file__, "points", (F64, INT, F64, I32, F64, ctypes.c_longlong, INT, F64), *flow.FLAGS
    )


def points(w, x, spec, trial, limit=2**48, dense=False):
    if (
        w.shape != (432,)
        or x.shape != (len(x), 10)
        or spec.shape != (len(x), 2)
        or (spec[:, 0] < 1).any()
        or ((spec[:, 1] < 2) | (spec[:, 1] > 9)).any()
        or trial.shape != (spec[:, 0].sum(), 3)
    ):
        raise ValueError("expected a 432-weight model and compatible prefix and trial arrays")
    result = np.zeros((len(x), 2))
    engine()(w, len(x), x, spec, trial, int(limit), int(dense), result)
    return result


def divide(q, count):
    rows = np.arange(len(q))
    c = np.ones(q.shape, dtype=int)
    for i in range(3, int(count.max())):
        best = (q * q / (c * (c + 1))).argmax(1)
        c[rows, best] += count > i
    return c


def trials(x, idx, size, gen, counts=8, curve=0.0, latin=False, top=TOP):
    """Stratify within true-label bands and optionally move cuts toward ties."""
    k = idx[:, 2]
    count = np.broadcast_to(counts, k.shape).astype(int)
    c = divide(size, count)
    nr = len(k)
    row, band = np.divmod(np.repeat(np.arange(nr * 3), c.ravel()), 3)
    serial = np.arange(len(row)) - np.repeat(np.cumsum(c.ravel()) - c.ravel(), c.ravel())
    a = serial / c[row, band]
    b = (serial + 1) / c[row, band]
    if curve:

        def warp(u):
            # Third-arrival band borders just one true tie, the middle borders two.
            return u + curve * u * (1 - u) * np.where(band == 0, 1, np.where(band == 1, 2 * u - 1, -1))

        a, b = warp(a), warp(b)
    start = np.c_[np.zeros(nr), size[:, 0], 1 - size[:, 2]]
    mass = (b - a) * size[row, band]
    jitter = gen.random(len(row))
    if latin == "edge":
        # Jitter away from the nearest label boundary. Separate cells that touch
        # the same edge from cells in the interior, then balance offsets per class.
        left = (serial == 0) & (band != 0)
        right = (serial + 1 == c[row, band]) & (band != 2)
        group = 4 * band + 2 * left + right
        perm = gen.permutation(len(group))
        order = perm[np.argsort(group[perm], kind="stable")]
        group_n = np.bincount(group)
        offset = (np.cumsum(group_n) - group_n)[group]
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        jitter = (rank - offset + jitter) / group_n[group]
    u = start[row, band] + a * size[row, band] + jitter * mass
    f = ndtr(x[np.arange(nr), k])[row]
    value = ndtri(f + (top - f) * u)
    label = idx[row, (band + 1) % 3]
    spec = np.column_stack([count, k]).astype(np.int32)
    return spec, np.column_stack([value, label, mass])


def point_query(grid, cap, rng, *, plain=False):
    spec, trial = trials(
        grid.x,
        grid.idx,
        grid.widths,
        rng,
        POINTS[grid.idx[:, 2] - 2],
        0.0 if plain else 0.65,
        False if plain else "edge",
    )
    return Query(grid, cap, spec, trial)


def all_points(cap, seed):
    """All-point reference using the same role allocation and edge offsets."""
    counts = schedule(cap, POINT_COST)
    if cap == 2160000:
        counts[-2:] = 2
    grid = lines(counts, np.random.default_rng([seed, int(cap), 4]))
    return point_query(grid, cap, np.random.default_rng([seed, int(cap), 5]))


def layout(budget, seed):
    if not np.isfinite(budget) or budget < 900000:
        raise ValueError("minimum arithmetic cap 900000")
    ce, cl, _, pe, gl = split(int(budget))
    a, b, c = (np.random.default_rng([seed, int(budget), i]) for i in range(3))
    return point_query(lines(pe, a), ce, b), Query(lines(gl, c), cl)


def combine(early, late):
    return EARLY * early[0] + (1 - EARLY) * late[0], early[1] + late[1]


def estimate(w, budget, *, seed=5219000):
    """Return estimated accuracy and paid arithmetic, with grid generation charged on every call."""
    theta = flow.weights(w)
    if not np.isfinite(theta).all():
        raise ValueError("expected finite weights")
    early, late = layout(budget, seed)
    return combine(early.run(theta), late.run(theta))
