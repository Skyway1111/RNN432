"""Summarize held paired contrasts, keeping independent learners as the sampling units."""
import sys

import numpy as np

from design import FAMILIES, ROOT, RULES, SAMPLES, indices
from study import CASES, DOSES, NAMES


def report(phase, source=ROOT):
    with np.load(source/f"scores-{phase}.npz") as z:
        s = dict(z)
    np.testing.assert_array_equal(s["init"], 2160000+np.array(list(indices(phase))))
    assert all(np.isfinite(v).all() for v in s.values())
    n = len(s["init"])
    print("\n", phase, "init", s["init"][0], "..", s["init"][-1], "histories", n*SAMPLES[phase])
    print("natural fractions none, multiple, single two interior borders, flat q",
          s["shape"].mean(0))
    print("positive pulse unit is max q, min q, positive q, negative q", s["pulse"].mean(0))
    print("at least one opposing row, mean negative and positive row counts",
          s["opponents"].mean(0))
    rows = []

    def add(title, x, y=None, op=None, limit=None):
        rows.append((title, x, np.ones(n) if y is None else y, op, limit))

    for j, eps in enumerate(DOSES):
        g, m = s["gain"][:, j], s["magnitude"][:, j]
        at = {k: g[:, h] for h, k in enumerate(NAMES)}
        ab = {k: m[:, h] for h, k in enumerate(NAMES)}
        path = at["path"]
        mae, zero = s["mae"][:, j], s["zero"][:, j]
        q, wide, small = mae[:, :3].sum(axis=2).T
        print("\ndose", eps, "action, mean G, mean |G|, fraction G < -1e-12,"
              " fraction path beats |G|, ordered source pair match")
        for k, name in enumerate(NAMES):
            match = "-" if k >= len(FAMILIES) else f"{s['matches'][:, k].mean():.5f}"
            print(f"{name:14s} {g[:, k].mean(): .7f} {m[:, k].mean():.7f}"
                  f" {s['adverse'][:, j, k].mean():.5f} {s['point_wins'][:, j, k].mean():.5f} {match}")
        print("path increase +d, decrease -d, fraction of contrary responses to +d, -d",
              s["unilateral"][:, j].mean(0))
        print("mean signed predictions for aligned, shuffle, direct, sec04, sec01 rows",
              s["row_prediction"][:, j].mean(0))
        print("path, same, random MAE then pooled relative to zero")
        for k, rule in enumerate((*RULES, "cap", "zero")):
            loss = (mae[:, k] if k < len(RULES) else s["bounded"][:, j] if rule == "cap" else zero)
            print(rule, loss.mean(0), round(loss.mean()/zero.mean(), 7))
        print("sign hits active |G|>1e-10 path/same/random", s["signs"][:, j].sum(0)/s["active"][:, j].sum(0),
              "active", s["active"][:, j].mean(0))
        case = s["case"][:, j].mean(0)
        print("path groups, fraction, share of total absolute prediction error, group MAE, group mean |G|")
        for k, name in enumerate(CASES):
            f, er, obs = case[:, k]
            print(f"{name:10s} {f:.7f} {er/case[1].sum():.7f} {er/f:.7f} {obs/f:.7f}")
        print("nonwinner to changed |G|>1e-10 per all lines", s["new"][:, j].mean())
        clean = s["shape"][:, 2]
        e = s["edges"][:, j].T
        print("clean natural interval, low/high G, low/high abs same, within, separated, advantage,"
              " both expand, predictions, MAE, mean abs, predicted both", e.mean(1)/clean.mean())
        print("single interior interval in all three conditions, signed outward paired boundary shifts"
              " low/high in X, absolute, positive fractions, mass changes",
              s["location"][:, j].mean(0)/case[0, 3:].sum())
        ts = s["timing"][:, j]
        print("arrival t, count, signed path, row_align, row_direct, row_shuffle, row_position")
        for k, freq in enumerate(s["slot"].mean(0)):
            print(k+2, round(freq*n*SAMPLES[phase]),
                  ts[:, k, [NAMES.index(v) for v in ("path", "row_align", "row_direct",
                                                     "row_shuffle", "row_position")]].mean(0)/freq)
        print("models with path > abs same", np.count_nonzero(path > ab["same"]), "/", n,
              "model path quantiles 0,5,50,95,100", np.quantile(path, [0,.05,.5,.95,1]))
        tag = f"{eps:.2f} "
        add(tag+"P1 path / abs same", path, ab["same"], ">", [1.20, 1.10][j])
        if not j:
            add(tag+"P1 path", path, None, ">", .005)
            for label, target in [("random", 1.30), ("nearest", 1.10), ("pulse", 1.10)]:
                add(tag+"P1 path / abs "+label, path, ab[label], ">", target)
            add(tag+"P2 leaders / path", at["leaders"], path, ">", .60)
            add(tag+"P2 leaders / abs random", at["leaders"], ab["random"], ">", 1.10)
            add(tag+"P3 MAE / zero", q, zero.sum(1), "<", .35)
            add(tag+"P3 MAE / sec04", q, wide, "<", .90)
        for label in ("path", "leaders", "position", "row_align", "row_shuffle", "row_position"):
            add(tag+label, at[label])
        add(tag+"abs same", ab["same"])
        add(tag+"path minus abs same", path-ab["same"])
        add(tag+"MAE / sec01", q, small)
        add(tag+"position / path", at["position"], path)
        add(tag+"B_slot minus A_slot", at["B_slot"]-at["A_slot"])
        add(tag+"B_slot / path", at["B_slot"], path)
        add(tag+"position minus swap", at["position"]-at["swap"])
        add(tag+"path minus sec01", path-at["sec01"])
        add(tag+"path minus sec04", path-at["sec04"])
        add(tag+"path minus rank", path-at["rank"])
        add(tag+"row_align / path", at["row_align"], path)
        add(tag+"row_align / abs shuffle", at["row_align"], ab["row_shuffle"])
        add(tag+"row_position / row_align", at["row_position"], at["row_align"])
        add(tag+"row_align minus row_sec04", at["row_align"]-at["row_sec04"])
        add(tag+"row_align minus row_sec01", at["row_align"]-at["row_sec01"])
        early = s["slot"][:, :-1].sum(1)
        for name in ("row_align", "row_direct"):
            add(tag+name+" t<=7", ts[:, :-1, NAMES.index(name)].sum(1), early)
        for h, name in [(0, "low"), (1, "high"), (7, "both positive")]:
            add(tag+"clean "+name, e[h], clean)
        add(tag+"clean within / advantage", e[4], e[6])
        add(tag+"clean separated / advantage", e[5], e[6])
    if phase == "dev":
        return
    seed = 5158000+int(phase == "repeat")
    count = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=20000).astype(float)
    a = np.stack([r[1] for r in rows], axis=1)
    b = np.stack([r[2] for r in rows], axis=1)
    point = a.mean(0)/b.mean(0)
    boot = (count @ a)/(count @ b)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    primary = np.array([bool(r[3]) for r in rows])
    sd = boot.std(0)
    z = np.quantile(abs((boot[:, primary]-point[primary])/sd[primary]).max(1), .95)
    print("\nPaired model bootstrap PCG64", seed, "draws 20000, estimate [pointwise 95%]."
          " Registered tests first. Extra joint max-standardized band critical value", round(z, 5))
    hits = 0
    for k in np.argsort(~primary, kind="stable"):
        label, _, _, op, limit = rows[k]
        result = ""
        if op:
            passed = lo[k] > limit if op == ">" else hi[k] < limit
            hits += int(passed)
            result = (f"{op}{limit} {'pass' if passed else 'MISS'}"
                      f" joint [{point[k]-z*sd[k]:.7f},{point[k]+z*sd[k]:.7f}]")
        print(f"{label:35s} {point[k]: .7f} [{lo[k]: .7f},{hi[k]: .7f}] {result}".rstrip())
    print("pointwise strict passes", hits, "/", primary.sum())


if __name__ == "__main__":
    np.set_printoptions(precision=7, linewidth=150)
    report(sys.argv[1])
