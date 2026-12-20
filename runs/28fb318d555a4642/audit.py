"""Check saved metrics against newly generated grids or a complete replay."""
import sys
import numpy as np

from align import FRESH, intervention
from design import HERE, TEST, TMP, trial
from replay import direct
from score import load
from transfer import INDEX, analyze

ARCHIVES = ("forecast", "trial", "align-forecast", "align-test", "transfer", "tilt",
            "proposal-forecast", "proposal-test", "quadratic", "replay", "contrast", "scalar-forecast", "scalar-test")


def match(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=2e-10, rtol=0, err_msg=k)


def quick():
    data = load(HERE/"trial.npz")
    fc = load(HERE/"align-forecast.npz")
    alt = load(HERE/"align-test.npz")
    rep = load(HERE/"replay.npz")
    for j in (0, -1):
        match(trial(TEST[j], 32), {k: v[j, :32] for k, v in data.items()})
        maps = {k: v[j] for k, v in fc.items()}
        match(intervention(FRESH[j], maps, 64), {k: v[j, :, :64] for k, v in alt.items()})
        match(direct(TEST[j], 4, 8), dict(primary=rep['primary'][j, :4], align=rep['align'][j, :8]))
    print("primary, intervention and independent replay prefixes agree on both outer learners")
    masks = load(HERE/"transfer.npz")
    match(analyze(90), {name: row[INDEX.index(90)] for name, row in masks.items()})
    print("regenerated all 12 weight masks on resumed learner 90")
    for key in ARCHIVES:
        assert all(np.all(np.isfinite(a)) for a in load(HERE/f"{key}.npz").values())
    print("all archive arrays finite")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for key in sys.argv[1:]:
            match(load(TMP/f"{key}.npz"), load(HERE/f"{key}.npz"))
            print("reproduced", key)
    else:
        quick()
