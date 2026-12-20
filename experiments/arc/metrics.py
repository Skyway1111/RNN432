"""Paired, reference-corrected losses. The first axis always indexes resampling units."""

from dataclasses import dataclass, fields

import numpy as np

from az import model

from .cohorts import GROUPS, shards
from .forecast import CAPS, COLUMNS, MATCH, METHODS, validate
from .run import path
from .sampling import counts as row_counts

CONDITIONS = ("clean", ".002", ".004", "delta002", "delta004")


def read(root, name):
    data = []
    for tag, k, indices in shards():
        if k != name:
            continue
        with np.load(path(root, "forecast", tag)) as f, np.load(path(root, "reference", tag)) as r:
            for key, expected in zip(
                ("caps", "methods", "columns", "rows", "pairs"),
                (CAPS, METHODS, COLUMNS, row_counts(), MATCH),
            ):
                np.testing.assert_array_equal(f[key], expected)
            for key in ("uid", "hashes"):
                np.testing.assert_array_equal(f[key], r[key])
            np.testing.assert_array_equal(f["uid"], GROUPS[name].offset + np.array(indices))
            value = f["value"]
            validate(value)
            direct = f["direct"]
            hits = np.diff(direct, prepend=0, axis=-1)
            if np.any(hits < 0) or np.any(hits > np.diff(row_counts(), prepend=0)):
                raise ArithmeticError("direct sampler returned impossible counts")
            data.append((value, f["cost"], direct, r["counts"], f["matched"]))
    return tuple(np.concatenate(items) for items in zip(*data))


def target(scores, n, subset, delta):
    """Per-sequence mean and sample variance, including covariance for changes."""
    good, both, same = scores.transpose(3, 0, 1, 2).astype(float)
    wrong = n // 2 - good - good[:, :, :1] + both
    if (
        np.any(scores < 0)
        or np.any(wrong < 0)
        or np.any(good < both)
        or np.any(good[:, :, :1] < both)
        or np.any(same < both)
        or np.any(same > both + wrong)
        or np.any(good[:, :, 0] != both[:, :, 0])
        or np.any(same[:, :, 0] != n // 2)
    ):
        raise ArithmeticError("inconsistent joint counts")
    halves = (good[:, :, subset] - (good[:, :, :1] if delta else 0)) * (2 / n)
    mean = halves.mean(1)
    second = (
        (good[:, :, subset] + good[:, :, :1] - 2 * both[:, :, subset]).sum(1) / n if delta else mean
    )
    var = (second - mean**2) * n / (n - 1)
    if (var < 0).any():
        raise ArithmeticError("negative reference variance")
    return halves, mean, var, 1 - same[:, :, subset].sum(1) / n


@dataclass
class Stats:
    truth: np.ndarray
    variance: np.ndarray
    changed: np.ndarray
    bias: np.ndarray
    risk: np.ndarray
    cross: np.ndarray
    paid: np.ndarray
    stopped: np.ndarray
    completed: np.ndarray
    realized: np.ndarray
    oracle: np.ndarray
    spent: np.ndarray
    matched: np.ndarray
    sampled: np.ndarray

    def take(self, ix):
        return Stats(*(getattr(self, f.name)[ix] for f in fields(Stats)))


def summarize(raw, n, condition):
    value, cost, direct, scores, pairs = raw
    idx = CONDITIONS.index(condition)
    delta = idx >= 3
    take = slice(0, 1) if idx == 0 else slice(1 + (idx + 1) % 2, None, 2)
    halves, p, var, changed = target(scores, n, take, delta)
    v = value[:, take]
    a = v[..., 0] - (value[:, :1, ..., 0] if delta else 0)
    err = a - p[..., None, None]
    risk = err**2 - var[..., None, None] / n
    cross = np.prod(a[:, None] - halves[..., None, None], axis=1)
    price = v[..., 1]
    # Pairs with a common input bank pay the same row count on both models.
    if delta:
        price = np.maximum(price, value[:, :1, ..., 1])
    paid = var[..., None, None] / (price // model.SAMPLE_OPS)
    stopped = np.where(np.isnan(v[..., 2]), np.nan, (v[..., 2] < v[..., 3]).astype(float))
    completed = v[..., 2] / v[..., 3]
    realized = v[..., METHODS.index("active"), 2]
    per = cost[:, take]
    if delta:
        per = np.maximum(per, cost[:, :1])
    oracle = var[..., None] / ((CAPS - 512) // per[..., None])
    a0 = pairs[:, take, ..., 0] - (pairs[:, :1, ..., 0] if delta else 0)
    q = a0[..., ::2] - p[..., None, None]
    jitter = a0[..., 1::2] - a0[..., ::2]
    full_cost = pairs[:, take, ..., 1]
    if delta:
        full_cost = np.maximum(full_cost, pairs[:, :1, ..., 1])
    ma = q**2 - var[..., None, None] / n
    mb = (q + jitter) ** 2 - var[..., None, None] / n
    matched = np.stack(
        (
            ma,
            mb,
            jitter**2,
            2 * q * jitter,
            full_cost[..., ::2],
            full_cost[..., 1::2],
            pairs[:, take, :, ::2, 2],
        ),
        -1,
    )
    np.testing.assert_allclose(mb - ma, matched[..., 2] + matched[..., 3], rtol=1e-12, atol=1e-16)
    # First bank axis varies across units. Second axis is conditional on the same four banks.
    fp = direct[:, :, :, take].astype(float)
    if delta:
        fp -= direct[:, :, :, :1]
    loss = (fp / row_counts() - p[:, None, None, :, None]) ** 2 - var[:, None, None, :, None] / n
    return Stats(
        *(
            x.mean(1)
            for x in (
                p,
                var,
                changed,
                err,
                risk,
                cross,
                paid,
                stopped,
                completed,
                realized,
                oracle,
                price,
                matched,
            )
        ),
        loss.mean(3),
    )


def pool(*groups):
    return Stats(*(np.concatenate([getattr(s, k.name) for s in groups]) for k in fields(Stats)))
