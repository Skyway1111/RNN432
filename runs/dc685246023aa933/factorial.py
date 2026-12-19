"""Split the already sealed interventions by midpoint and identify single-gate main effects."""
import sys
import time

import numpy as np

from design import ROOT, SAMPLES, indices, layout
from probe import models
from study import DOSES, NAMES, arms, response, simple

KINDS = ("path", "same", "nearest", "pulse", "A_slot", "B_slot", "position", "row_align")
GROUPS = ("all clean", "pulse i", "pulse j", "neither")


def summarize(w, d, dose):
    u = d["u"]
    mid = d["ints"][:, 0].mean(1)
    clean = simple(d["ints"], u)
    pulse = d["chosen"][NAMES.index("pulse"), :, 0]
    i, j = d["chosen"][0].T
    which = np.select((i == pulse, j == pulse), (1, 2), 3)
    split = []
    for k in KINDS:
        y = arms(w, d, dose, NAMES.index(k))
        low = response(y, u, mid)
        high = response(y, u)-low
        split.append(np.stack((low, high), axis=1))
    opp, same = split[:2]
    # Average the effect of one sign over both assignments of the other sign.
    one, two = (opp+same)/2, (opp-same)/2
    features = np.column_stack([np.ones(len(u)), one, two, abs(one), abs(two),
                                same[:, 1]-same[:, 0], *split])
    groups = np.stack([clean & ((which == k) if k else True) for k in range(4)])
    return groups.astype(float) @ features


def display(table, phase, dose, bootstrap):
    print("midpoint factorial", phase, "dose", dose, "PCG64 5158003, pointwise 95%")
    print("rows show halves for gate i raised and j lowered, averaged over the other gate's sign.")
    print("Signed low/high for i, -j, absolute low/high for i, -j, high-low interaction.")
    for k, name in enumerate(GROUPS):
        t = table[:, k, :]
        total = t.sum(0)
        sample = bootstrap @ t
        lim = np.quantile(sample[:, 1:]/sample[:, :1], [.025, .975], axis=0)
        print(name, int(total[0]), "lines,", np.sum(t[:, 0] > 0), "models")
        print("mean", total[1:10]/total[0])
        print("low ", lim[0, :9])
        print("high", lim[1, :9])
        if k == 0:
            print("clean base conditional G by half, low then high")
            for j, mode in enumerate(KINDS):
                lo = 10+2*j
                print(f"{mode:14s}", total[lo:lo+2]/total[0],
                      "limits", lim[:, lo-1:lo+1].T.ravel())


def main(phase):
    start = time.process_time()
    w = models()
    values = []
    for i in indices(phase):
        with np.load(layout(phase, i)) as z:
            d = dict(z)
        values.append([summarize(w[i], d, dose) for dose in DOSES])
    x = np.array(values)
    n = len(values)
    boot = np.random.default_rng(5158003).multinomial(n, np.full(n, 1/n), size=20000).astype(float)
    for j, dose in enumerate(DOSES):
        display(x[:, j], phase, dose, boot)
    np.savez_compressed(ROOT/f"factorial-{phase}.npz", data=x)
    if (ROOT/f"scores-{phase}.npz").exists():
        with np.load(ROOT/f"scores-{phase}.npz") as z:
            np.testing.assert_allclose(x[:, :, 0, 10:12]/SAMPLES[phase], z["edges"][:, :, :2], atol=1e-12)
    print("factorial CPU", round(time.process_time()-start, 3))


if __name__ == "__main__":
    np.set_printoptions(precision=7, linewidth=160)
    main(sys.argv[1])
