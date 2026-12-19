"""Combine disjoint blocks. Check every intervention and score each warmup endpoint twice."""
import argparse
from pathlib import Path

import numpy as np

from audit import tests
from check import invariance
from experiment import PAIR, batch, digest, edit, suffix
from experiments.tiny_forecast import score
from field import PHI0, canon, limit, nodes, polar
from scipy.special import expit
from recount import sides


def sectors(w):
    result = np.array([score(row) for row in w.reshape(-1, 10)]).reshape(*w.shape[:-1], 3)
    np.testing.assert_array_equal(sides(w), result[..., 0])
    return result


def read(paths):
    groups = []
    for path in paths:
        with np.load(path) as z:
            groups.append(dict(z))
    return {k: np.concatenate([x[k] for x in groups]) for k in groups[0]}


def alternative(arms, j, p):
    w = arms[8, 0]
    _, b, _, e, _, u, v, _ = canon(w, j, p)
    g, h = nodes(112)
    y = 6*(g+1)
    slope = -e*PHI0*np.sum(6*h*PHI0*np.exp(-y*y/2)*expit(e*b*y))
    radii = np.array([.25, 1., 1.75])
    _, base, _, _ = limit(w, j, p, radii)
    shifts = -base/slope
    values = []
    for i, delta in enumerate([-.75, .75]):
        x = arms[10+i, 0].copy()
        _, actual, _, _ = limit(x, j, p, radii)
        if u < 0:
            np.testing.assert_allclose(actual, base+slope*delta, rtol=0, atol=1.e-13)
        x[j] *= -1
        values.append([base[1]+slope*delta, *polar(x, j, p)])
    return values, shifts


def diagnostics(data):
    independent, errors, alt, shifts = [], [], [], []
    for meta, state, pre, early in zip(data["meta"], data["state"], data["pre"], data["early"]):
        seed, t, j, p, _ = meta
        xy = batch(suffix(seed, t, False), 1)[0]
        arms = edit(meta, state)
        errors.append(invariance(meta, arms, xy, pre))
        values, delta = alternative(arms, j, p)
        alt.append(values)
        shifts.append(delta)
        independent.append([polar(w, j, p) for w in early[0, PAIR]])
    return dict(grad1=np.array(independent), edit_error=np.array(errors),
                vprobe=np.array(alt), vshift=np.array(shifts))


def pack(src, paths, repeat, alt):
    data = dict(np.load(src))
    rows = read(paths)
    np.testing.assert_array_equal(data["meta"], rows["meta"])
    if repeat:
        replay = np.load(repeat)
        n = len(replay["meta"])
        for k in replay.files:
            np.testing.assert_array_equal(replay[k], rows[k][:n])
        print("repeat first", n, "all snapshots, gradients, moments, signs, max step error bitwise")
    if alt:
        alt = np.load(alt)
        n = len(alt["meta"])
        np.testing.assert_array_equal(rows["meta"][:n], alt["meta"])
        data.update(alt=alt["final"], alt_sectors=sectors(alt["final"]))
        print("alternate suffix", n, "seed+4100000, 22 arms")
    rows["post"] = rows["post"][:, PAIR]
    data.update(rows)
    data.update(diagnostics(data))
    print("checks max |logit| diff, affine gradient error, distance spread",
          data["edit_error"].max(0), "step norm error", data["norm_err"].max())
    print("sha256 final, early, events", digest(data["final"], data["early"], data["events"]))
    data["audit"] = tests(data)
    data["sectors"] = sectors(data["final"])
    assert all(np.isfinite(a).all() for a in data.values())
    print("all warmup support exactly agrees by integer rays and rational sectors. All arrays finite.")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("cuts", type=Path)
    parser.add_argument("blocks", type=Path, nargs="+")
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--alt", type=Path)
    args = parser.parse_args()
    arrays = pack(args.cuts, args.blocks, args.repeat, args.alt)
    np.savez_compressed(args.output, **arrays)
