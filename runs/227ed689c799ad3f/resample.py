"""Resample paired directions within each of the six checkpoint neighborhoods."""

import csv

import numpy as np
from study import BOOT, OFFSET, OUT, read

import data


def stack(name, *keys):
    files = [read(f"{name}{b}") for b in range(len(data.NAMES))]
    values = tuple(np.stack([f[k] for f in files]) for k in keys)
    for f in files:
        f.close()
    return values if len(values) > 1 else values[0]


def resample(stat):
    # Each input starts base, scale, perturbation. Bootstrap the means once, then take ratios.
    B, S, N = next(iter(stat.values())).shape[:3]
    assert all(x.shape[:3] == (B, S, N) for x in stat.values())
    parts = [x.swapaxes(1, 2).reshape(B, N, -1) for x in stat.values()]
    offsets = np.cumsum([0] + [p.shape[-1] for p in parts])

    def unpack(z):
        return {
            k: z[:, lo:hi].reshape(BOOT + 1, S, *x.shape[3:])
            for (k, x), lo, hi in zip(stat.items(), offsets[:-1], offsets[1:])
        }

    pooled = np.zeros((BOOT + 1, offsets[-1]))
    for b, name in enumerate(data.NAMES):
        rng = np.random.default_rng([OFFSET + 5000, b, N])
        x = np.ascontiguousarray(np.column_stack([p[b] for p in parts]), np.float64)
        z = np.empty_like(pooled)
        z[0] = x.mean(0)
        for i in range(1, BOOT + 1, 1024):
            size = min(1024, BOOT + 1 - i)
            count = rng.multinomial(N, np.full(N, 1 / N), size=size)
            z[i : i + size] = (count.astype(float) @ x) / N
        pooled += z
        yield name, unpack(z)
    yield "pool", unpack(pooled / B)


def interval(z):
    q = np.quantile(z[1:], [0.025, 0.975], axis=0)
    return np.stack([z[0], *q], -1)


def simultaneous(z):
    se = z[1:].std(0, ddof=1)
    t = np.abs(z[1:] - z[0]) / np.where(se > 0, se, 1)
    cut = np.quantile(t.reshape(BOOT, -1).max(1), 0.95)
    return np.stack([z[0], z[0] - cut * se, z[0] + cut * se], -1), cut


class Table:
    def __init__(self, name, header):
        self.name = name
        self.rows = [header.split()]

    def add(self, *row):
        assert len(self.rows[0]) == len(row), (self.name, self.rows[0], row)
        self.rows.append([f"{x:.10g}" if isinstance(x, (np.floating, float)) else x for x in row])

    def write(self):
        with open(OUT / (self.name + ".tsv"), "w") as file:
            csv.writer(file, delimiter="\t", lineterminator="\n").writerows(self.rows)
        print("table", self.name, len(self.rows) - 1, flush=True)
