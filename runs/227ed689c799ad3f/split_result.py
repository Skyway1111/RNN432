"""Conditional and model scores of the separately frozen split intervention."""

import sys

import area
import numpy as np
from conditional import panels
from replicate import copies
from resample import Table, interval, resample, simultaneous, stack
from split import BASE, RULES
from study import OFFSET, REF, read, save

import data


def observe(b):
    data.setup_rank()
    p = read(f"split{b}")["cells"]
    tab = area.geometry(8)
    near = tab[:, 15] > 0
    ws = copies(b)
    assert data.digest(ws) == read(f"repeat{b}")["weights"][0]
    local = np.empty(p.shape[:-1])
    for s, x in enumerate(ws):
        for j, w in enumerate(x):
            truth, _ = panels(w, tab, [OFFSET + 8000, b, s, j])
            error = p[s, j][None] - truth[:, None, near].sum(-1)
            local[s, j] = (error[0] * error[1]).mean(-1)
    save(f"cellref{b}", local=local)


def score():
    t = Table(
        "split",
        "base sigma method local lo hi align_minus_method lo_cond hi_cond model_7p2M lo_m hi_m model_spend model_delta lo_d hi_d cost maxcost median_us",
    )
    y, c, ns = stack("split", "y", "c", "ns")
    p = stack("pcg", "hit").sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    loss = (y - p[..., None]) ** 2 - v[..., None] / REF
    full = v / (BASE // 2880)
    actual = v[..., None] / (c // 2880)
    stats = {"local": stack("cellref", "local"), "loss": loss, "full": full, "actual": actual}
    for b, z in resample(stats):
        a = z["local"]
        x = interval(a)
        delta = a[..., 1:2] - a
        bounds = interval(delta)
        ratio = z["loss"] / z["full"][..., None]
        risk = interval(ratio)
        model_delta = interval(ratio[..., 1:2] - ratio)
        paid = z["loss"][0] / z["actual"][0]
        mask = slice(None) if b == "pool" else [data.NAMES.index(b)]
        if b == "pool":
            limits, cut = simultaneous(delta[..., 2:])
            bounds[:, 2:] = limits
            print("joint local order", RULES, x[:, :, 0])
            print("max-t", cut, "aligned minus midpoint and reflected", limits)
            print("model ratio to 7.2M iid", risk[:, :, 0])
            print("ratio to actual work iid", paid)
            print("model delta", model_delta[:, 0])
        for s, sigma in enumerate(data.SIGMAS):
            for j, label in enumerate(RULES):
                k = mask, s, slice(None), j
                t.add(
                    b,
                    sigma,
                    label,
                    *x[s, j],
                    *bounds[s, j],
                    *risk[s, j],
                    paid[s, j],
                    *model_delta[s, j],
                    c[k].mean(),
                    c[k].max(),
                    np.median(ns[k]) * 0.001,
                )
    t.write()


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "score":
            score()
        else:
            observe(int(key))
