"""Predict a stock RNN432 training run from flat initial weights, without its batches."""

import argparse
from functools import lru_cache

import numpy as np
from scipy.special import ndtri, softmax
from scipy.stats import qmc

from az import learner
from az.field import unpack
from az.model import DATA

AGES = (1024, 2048, 4096, 8192, 16384, 32768)
BLOCKS = (slice(0, 16), slice(16, 272), slice(272, 432))
SEED = 5570000


def _batches(steps):
    """Visit every ordered top pair once per 90 examples, in a fixed shuffled order."""
    pairs = np.argwhere(~np.eye(10, dtype=bool))
    np.random.default_rng(SEED + 3100).shuffle(pairs)
    streams = [qmc.Sobol(12, seed=SEED + 3000 + k) for k in range(90)]
    # 2048 cycles fit exactly into 720 batches, so the grid can be streamed.
    for start in range(0, steps, 720):
        n = min(720, steps - start)
        rows = np.empty((2048, 90, 10), np.float32)
        for k, (i, j) in enumerate(pairs):
            h = streams[k].random(len(rows))
            first = np.maximum(h[:, 10], 2**-31) ** 0.1
            second = first * np.maximum(h[:, 11], 2**-31) ** (1 / 9)
            u = h[:, :10] * second[:, None]
            u[:, i], u[:, j] = first, second
            rows[:, k] = ndtri(np.maximum(u, 2**-53))
        yield rows.reshape(-1, 256, 10)[:n].transpose(0, 2, 1).copy()


def _initial(w):
    w = np.asarray(w, np.float32)
    if w.shape != (432,) or not np.isfinite(w).all():
        raise ValueError("expected 432 finite initial weights, in input, recurrent and readout order")
    return w


def simulate(initial, ages=AGES):
    """Uncalibrated batch-256 trajectory. Returns (age, W/m/v, coordinate)."""
    ages = np.asarray(ages)
    if (
        ages.ndim != 1
        or not ages.size
        or ages.dtype.kind not in "iu"
        or not 0 <= ages[0]
        or ages[-1] > 2**20
        or np.any(ages[1:] <= ages[:-1])
    ):
        raise ValueError("supply strictly increasing update counts from 0 to 1048576")
    state = np.zeros((3, 432), np.float32)
    state[0] = _initial(initial)
    out = np.empty((len(ages), *state.shape), np.float32)
    start = i = 0
    if ages[0] == 0:
        out[0] = state
        i += 1
    for batch in _batches(int(ages[-1])):
        base, end = start, start + len(batch)
        while start < end:
            stop = min(int(ages[i]), end)
            learner.advance(state, start, batch[start - base : stop - base])
            start = stop
            if start == ages[i]:
                out[i] = state
                i += 1
    return out


@lru_cache
def _tables():
    with np.load(DATA / "forecast.npz") as z:
        return dict(z)


def _rms(w0, delta, variance):
    # Calibration groups by coordinate type, movement quantile and strongest input.
    kind = np.r_[np.zeros(16), (1 + np.eye(16)).ravel(), np.full(144, 3), np.full(16, 4)].astype(int)
    leader = (w0[:16] + delta[:, 0, :16]).argmax(-1)
    source = leader[:, None, None] == np.arange(432) % 16
    magnitude = np.empty(delta.shape, int)
    for layer in BLOCKS:
        a = abs(delta[..., layer])
        cuts = np.quantile(a, [0.5, 0.9, 0.98], axis=-1, keepdims=True)
        magnitude[..., layer] = (a > cuts).sum(0)
    group = 8 * kind + 2 * magnitude + source
    return np.sqrt(np.take_along_axis(variance, group, axis=-1))


def _decisions(x, path, dev, law):
    eye = np.eye(10)
    ranks = x.argsort(1)
    basis = [np.full_like(x, 0.1), *(eye[ranks[:, k]] for k in (-2, -1, -3))]

    def logits(w):
        a, r, o = unpack(w.astype(float), 16, 10)
        h = np.zeros((len(x), 16))
        for t in x.T:
            h = np.maximum(0, h @ r.T + t[:, None] * a)
        return (h @ o.T).astype("f4")

    def choices(z):
        yield eye[z.argmax(-1)]
        for temp in (0.05, 0.25, 1.0, 4.0):
            yield softmax(z.astype(float) / temp, axis=-1)

    for j, w in enumerate(path):
        c = law[j]
        z = np.stack([logits(v) for v in dev[:, j]])
        p = sum(q * a for q, a in zip(basis, c[:4]))
        p += sum(q.mean(0) * a for q, a in zip(choices(z), c[4:9]))
        yield p + sum(q * a for q, a in zip(choices(logits(w)), c[9:]))


def forecast(initial, x=None, *, through=32768):
    """Conditional means at validated ages. Optional (rows, 10) inputs give future choice probabilities."""
    if through not in AGES:
        raise ValueError(f"choose a calibrated endpoint in {AGES}, or use simulate")
    w0 = _initial(initial)
    ages = np.asarray(AGES[: AGES.index(through) + 1])
    if x is not None:
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != 10 or not np.isfinite(x).all():
            raise ValueError("expected finite queries of shape (rows,10)")
    path = simulate(w0, ages).astype(float)
    w = path[:, 0]
    delta = np.stack([w - w0, np.diff(w, axis=0, prepend=w0[None])], axis=1)
    tables = _tables()
    out = np.empty_like(delta)
    moments = np.empty_like(delta)
    for j in range(len(ages)):
        for k, layer in enumerate(BLOCKS):
            design = np.stack([np.ones_like(w0[layer]), w0[layer], *delta[: j + 1, 0, layer]])
            out[j, :, layer] = tables["beta"][j, k, :, : j + 3] @ design
            moments[j, :, layer] = path[j, 1:, layer] * tables["shrink"][j, k, :, None]
    rms = _rms(w0, delta, tables["variance"][: len(ages)])
    result = {
        "ages": ages,
        "weights": w0 + out[:, 0],
        "increment": out[:, 1],
        "m": moments[:, 0],
        "v": moments[:, 1].clip(0),
        "weight_rms_error": rms[:, 0],
        "increment_rms_error": rms[:, 1],
        "virtual_weights": w,
    }
    if x is not None:
        prob = np.empty((len(ages), *x.shape))
        for i in range(0, len(x), 1024):
            block = x[i : i + 1024]
            prob[:, i : i + 1024] = np.stack(list(_decisions(block, w, tables["dev"], tables["law"])))
        result.update(
            prob=prob, choice=prob.argmax(-1), error=1 - prob[:, np.arange(len(x)), x.argsort(1)[:, -2]]
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial", help="flat W0 .npy")
    p.add_argument("output", help="forecast .npz")
    p.add_argument("--queries", help="optional n-by-10 .npy")
    p.add_argument("--through", type=int, choices=AGES, default=AGES[-1])
    args = p.parse_args()
    x = np.load(args.queries) if args.queries else None
    np.savez(args.output, **forecast(np.load(args.initial), x, through=args.through))
