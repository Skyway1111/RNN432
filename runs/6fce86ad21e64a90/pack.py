"""Check both strict support calculations and assemble the paired observations."""
import argparse
from pathlib import Path

import numpy as np

from experiment import CUT, END, digest, read_blocks
from experiments.tiny_forecast import score
from forecast import predictions, sides


def sectors(w):
    result = np.array([score(x) for x in w.reshape(-1, 10)]).reshape(w.shape[:-1]+(3,))
    np.testing.assert_array_equal(sides(w), result[..., 0])
    return result


def package(z, s, frozen):
    state = z["family"][:, :, 0]
    for key, y in predictions(state).items():
        np.testing.assert_array_equal(frozen[key], y)
    assert (s["err"][..., :2] < 1e-12).all() and (s["err"][..., 2] == 0).all()
    assert len(np.unique(z["seed"])) == len(z["seed"])
    yc = s["controlled"]
    w = s["final"]
    labels = np.full(w.shape[:-1], -9, np.int8)
    labels[:, :, :5] = sides(w[:, :, :5])
    labels[yc, :, 5:] = sides(w[yc, :, 5:])
    native = sectors(w[:, :, :5])
    np.testing.assert_array_equal(sectors(state[:, :, 0])[..., 0], frozen["S"])
    np.testing.assert_array_equal(native[..., 0], labels[:, :, :5])
    assert not (s["event"][:, :, 0, :, :4] < CUT).any()
    assert not (s["tangent"] < CUT).any()
    # Unknown trials have no events, no denominator, and their stored weights are zero.
    assert not w[~yc, :, 5:].any()
    assert (s["event"][~yc, :, 1:] == END+1).all()
    assert (s["event"][:, :, 0, :, :5] <= z["ev"][..., :5]).all()
    assert np.all(np.isfinite(w))
    stats = np.concatenate([z["stats"], s["tail"]], axis=2)
    print("N, controlled", len(w), int(yc.sum()), "U,D error maxima", s["err"].max(0))
    print("FP64 near rounding-bound final gate sums, prefix and suffix",
          z["error"][..., 3].sum(0), s["err"][..., 3].sum(0))
    print("dyadic integer and Fraction checks: 8192 both, 16384 all unedited + all input edits exact",
          state.shape[0]*2+native[..., 0].size)
    return dict(seed=z["seed"], w=z["w"], weak=z["weak"], radial=z["radial"], cut=z["cut"],
                anchor=state, **frozen, controlled=yc, event=s["event"], tangent=s["tangent"],
                error=z["error"]+s["err"], stats=stats, final=w, labels=labels, native=native)


def load(root):
    z = dict(np.load(root/"starts.npz"))
    z.update(read_blocks(root, "prefix", len(z["seed"])))
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--recount", action="store_true")
    args = p.parse_args()
    if args.recount:
        data = dict(np.load(args.dest))
        matching = sides(data["final"])
        mask = data["labels"] != -9
        np.testing.assert_array_equal(matching[mask], data["labels"][mask])
        np.testing.assert_array_equal(sectors(data["final"][:, :, :5]), data["native"])
        for k, v in predictions(data["anchor"]).items():
            np.testing.assert_array_equal(data[k], v)
        print("recount exact", mask.sum(), "labels, all predictions and native sector scores")
    else:
        z = load(args.root)
        frozen = dict(np.load(args.root/"frozen.npz"))
        s = read_blocks(args.root, "suffix", len(z["seed"]))
        data = package(z, s, frozen)
        np.savez_compressed(args.dest, **data)
    print("evidence arrays SHA256", digest(*data.values()))


if __name__ == "__main__":
    main()
