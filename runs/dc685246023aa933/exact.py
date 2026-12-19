"""Exact rational endpoints on the first history of each model. Only mass uses floats."""
import sys
import time
from fractions import Fraction as Q
from math import inf

import numpy as np

from audit import discrepancy
from design import FAMILIES, indices, layout
from probe import models, trace, velocity
from study import arms, simple


def integer_line(w, x, t, u, delta):
    # The affine state after k inputs has common denominator V*B^k.
    B = max(v.as_integer_ratio()[1] for v in w)
    V = max(v.as_integer_ratio()[1] for v in np.r_[x, delta])
    weight = np.array([int(y*B) for y in w], dtype=object)
    a, R, o = weight[:16], weight[16:272].reshape(16, 16), weight[272:].reshape(10, 16)
    states = [(Q(float(u)), inf, np.zeros((16, 2), object))]
    for k, value in enumerate(x):
        drive = np.zeros((16, 2), object)
        if k == t:
            drive[:, 0] = -a*np.array([int(v*V) for v in delta], dtype=object)
            drive[:, 1] = a*V
        else:
            drive[:, 0] = a*int(value*V)
        drive *= B**k
        segments = []
        for l, h, prev in states:
            z = R @ prev + drive
            cuts = {Q(-p, q) for p, q in z if q}
            stops = [l] + sorted(c for c in cuts if l < c < h) + [h]
            for lo, hi in zip(stops, stops[1:]):
                m = lo+1 if hi == inf else (lo+hi)/2
                mask = z[:, 0]*m.denominator+z[:, 1]*m.numerator > 0
                segments.append((lo, hi, z*mask[:, None]))
        states = segments
    wins = []
    for l, h, state in states:
        for j, (p, q) in enumerate((o[t]-o) @ state):
            if q > 0:
                l = max(l, Q(-p, q))
            elif q < 0:
                h = min(h, Q(-p, q))
            elif p < 0 or (p == 0 and j < t):
                h = l
            if h <= l:
                break
        if l < h:
            if wins and wins[-1][1] == l:
                wins[-1][1] = h
            else:
                wins.append([l, h])
    return wins


def example(w):
    # An illustrative gate pair chosen by unedited properties, before comparing its edits.
    with np.load(layout("held", 16)) as z:
        d = dict(z)
    pair = d["chosen"][0]
    eligible = simple(d["ints"], d["u"]) & (d["t"] <= 7)
    pos = np.flatnonzero(eligible & (pair[:, 0] == d["chosen"][FAMILIES.index("pulse"), :, 0]))[0]
    x, t, u = d["x"][pos], int(d["t"][pos]), d["u"][pos]
    i, j = pair[pos]
    print("Illustration 2160016 first clean t<=7 with i=pulse, history", pos, "t", t, "U", u, "X marked zero", x)
    print("i,j", i, j, "q_i,q_j", d["source"][pos], "alpha by next receiver", d["alpha"][pos])
    for b in d["ints"][pos, 0]:
        p = np.array([t])
        scores, g = trace(w, x[None], p, d["z"][pos:pos+1], np.array([b]))
        scores[0, t] = -np.inf
        rival = scores.argmax(1)
        v = velocity(w, p, rival, [gate > 0 for gate in g])[0]
        print("border", b, "rival", rival[0], "v_i,v_j", v[0, [i, j]])
    for first, second in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
        step = np.zeros(16)
        step[i], step[j] = first*.01, second*.01
        bounds = integer_line(w, x, t, u, step)
        print("dose .01 signs", first, second, "rational borders rounded", np.asarray(bounds, float))


def main(phase):
    start = time.process_time()
    w = models()
    total = count_diff = 0
    error = 0.
    for i in indices(phase):
        with np.load(layout(phase, i)) as d:
            v = {k: d[k][:1] for k in ("x", "t", "u", "z", "ints")}
            v["chosen"] = d["chosen"][:, :1]
        x, t, u = [v[k][0] for k in ("x", "t", "u")]
        pair = v["chosen"][0, 0]
        jobs = [(v["ints"][0], np.zeros(16))]
        for k in (0, 1):
            a, b = arms(w[i], v, .01, k)
            step = np.zeros(16)
            step[pair] = (.01, -.01 if not k else .01)
            jobs.extend(((a[0], step), (b[0], -step)))
        for y, step in jobs:
            exact = integer_line(w[i], x, int(t), u, step)
            want = np.asarray(exact, dtype=float).reshape(-1, 2)
            total += 1
            count_diff += len(exact) != np.isfinite(y[:, 0]).sum()
            error = max(error, discrepancy(want, y, u))
    print("dyadic arithmetic using exact stored weights, histories and float64 dose .01", phase,
          "first history/model, base and four corners. Lines", total, "count mismatches", count_diff,
          "max symmetric difference after float conversion", error, "CPU", round(time.process_time()-start, 3))
    assert count_diff == 0 and error < 1e-9
    if phase == "held":
        example(w[16])


if __name__ == "__main__":
    main(sys.argv[1])
