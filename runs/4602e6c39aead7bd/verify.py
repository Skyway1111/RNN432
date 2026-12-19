"""Check the serialized primary scores from raw counts and independent half-panel products."""

import csv

import numpy as np
from panels import CAPS, NAMES, OUT, REF, SCALE


def check():
    with open(OUT / "matches.tsv") as fh:
        table = {
            (q["base"], float(q["sigma"]), int(q["cap"]), q["comparator"]): q
            for q in csv.DictReader(fh, delimiter="\t")
        }
    with np.load(OUT / "timing.npz") as t:
        times = t["single"]
        n = t["counts"][..., 0]
        up = np.median(times[..., 0] / times[..., 1], axis=(3, 4))
        paid = np.maximum(n, 8 * np.ceil(n * up / 8))
        np.testing.assert_array_equal(paid, t["paid"][..., 0])
    with np.load(OUT / "forecast.npz") as z:
        y = z["y"][..., 0]
    panels = []
    for b in range(6):
        with np.load(OUT / f"truth{b}.npz") as z:
            panels.append(z["truth"].astype(float) * (2 / REF))
    p, q = np.stack(panels)[..., None].transpose(3, 0, 1, 2, 4)
    v = ((p + q) / 2) * (1 - (p + q) / 2) * REF / (REF - 1)
    e = (y - (p + q) / 2) ** 2 - v / REF
    split = (y - p) * (y - q)
    v2 = (p * (1 - q) + q * (1 - p)) / 2
    for label, counts in [("cap", CAPS // 2880), ("warm64", paid[:, :, None, :])]:
        reference = v / counts
        ratio = e.mean(2) / reference.mean(2)
        cross = split.mean(2) / (v2 / counts).mean(2)
        pool = e.mean((0, 2)) / reference.mean((0, 2))
        full = np.concatenate((ratio, pool[None]), axis=0)
        upper = []
        for b, name in enumerate((*NAMES, "all")):
            for s, sigma in enumerate(SCALE):
                for k, cap in enumerate(CAPS):
                    row = table[name, sigma, cap, label]
                    assert abs(full[b, s, k] - float(row["ratio"])) < 5e-9
                    upper.append(float(row["simultaneous_upper"]))
        print(
            label,
            "serialized scores verified. Max ratios by sigma, all-cell max joint upper and max change from split correction",
            ratio.max((0, 2)),
            max(upper),
            np.abs(ratio - cross).max(),
        )
        print(
            "First and second half max ratios by sigma",
            *[
                (a.mean(2) / b.mean(2)).max((0, 2))
                for a, b in zip(np.array_split(e, 2, axis=2), np.array_split(reference, 2, axis=2))
            ],
        )
    # Linear throughput approximation only. Cache the geometry for repeated queries in a cell.
    warm, cold = [np.median(times[..., i], axis=(3, 4)) for i in (0, 7)]
    allowance = warm * (1 / ratio - 1)
    if allowance.min() > 0:
        for extra in [0.0, 43.0]:
            calls = np.ceil((cold - warm + extra * 1e9) / allowance)
            print(
                "Illustrative query break-even by cap at measured warm rates, minimum/median/maximum across base and sigma, extra setup seconds",
                extra,
            )
            print(np.percentile(calls, [0, 50, 100], axis=(0, 1)))


if __name__ == "__main__":
    check()
