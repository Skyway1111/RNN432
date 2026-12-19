"""Compact per-model effects for review. Regenerate held cases in seconds."""
import sys
from pathlib import Path

import numpy as np

from design import ROOT, design
from factorial import KINDS
from probe import models
from study import NAMES, summarize

DATA = Path(__file__).with_name("paired.npz")
PHASES = ("held", "repeat")
SIGNED = ("path", "leaders", "position", "B_slot", "A_slot", "row_align", "row_position")
ABSOLUTE = ("same", "random", "nearest", "pulse", "row_shuffle")
COLUMNS = SIGNED + tuple("abs_"+k for k in ABSOLUTE) + ("mae", "mae_sec04", "mae_sec01", "mae_zero")


def compact(s):
    gain = s["gain"][..., [NAMES.index(k) for k in SIGNED]]
    sham = s["magnitude"][..., [NAMES.index(k) for k in ABSOLUTE]]
    mae = s["mae"][..., :3, :].mean(-1)
    return np.concatenate((gain, sham, mae, s["zero"].mean(-1, keepdims=True)), axis=-1)


def load(phase):
    with np.load(ROOT/f"scores-{phase}.npz") as z:
        return compact(z)


def slot_check(phase):
    # Paired contrast of the two reduced position tables on identical clean bases.
    with np.load(ROOT/f"factorial-{phase}.npz") as z:
        table = z["data"][:, :, 0]
    n = table[:, 0, 0]
    a, b = (10+2*KINDS.index(k) for k in ("A_slot", "B_slot"))
    effect = np.stack((table[:, :, b]-table[:, :, a],
                       table[:, :, a+1]-table[:, :, b+1]), axis=2).reshape(len(n), -1)
    boot = np.random.default_rng(5158005).multinomial(len(n), np.full(len(n), 1/len(n)),
                                                     size=20000).astype(float)
    print("Position contrasts B-A low, A-B high at .01 then .04. Pointwise 95%, seed 5158005.")
    print("mean", effect.sum(axis=0)/n.sum(), "positive starts", (effect > 0).sum(axis=0))
    print(np.quantile((boot @ effect)/(boot @ n)[:, None], [.025, .975], axis=0))


def check(mode):
    w = models()
    with np.load(DATA) as data:
        np.testing.assert_array_equal(data["columns"], COLUMNS)
        for phase in PHASES:
            y = data[phase]
            print(phase, "models 2160016..2160191, rows .01 then .04")
            print(" ".join(COLUMNS))
            print(y.mean(axis=0))
            if mode == "quick":
                for i in (16, 157):
                    d, _ = design(w[i], phase, i)
                    check = compact(summarize(w[i], d))
                    np.testing.assert_allclose(check, y[i-16], atol=1e-10, rtol=0)
                print("Fresh paired outcomes matched at starts 2160016 and 2160157.")
            else:
                slot_check(phase)
                np.testing.assert_allclose(load(phase), y, atol=1e-10, rtol=0)
                print("All archived effects matched. Same forecast digest",
                      (ROOT/f"{phase}.sha").read_text() == str(data[phase+"_sha"]))


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        np.savez_compressed(DATA, columns=COLUMNS, **{p: load(p) for p in PHASES},
                            **{p+"_sha": (ROOT/f"{p}.sha").read_text() for p in PHASES})
    else:
        check(sys.argv[1])
