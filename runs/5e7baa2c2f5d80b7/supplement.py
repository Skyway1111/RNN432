"""Check and summarize the preselected supplementary trials."""
from pathlib import Path
import argparse

import numpy as np

from experiment import PAIR, digest
from pack import read, sectors
from recount import select, sides
from report import summarize, directed
from transfer import TAGS, candidates
from long import choose
from terminal import ARMS


def dense(z, resolved):
    pred = np.sign(resolved).mean(-1).astype(int)
    y = z["sectors"][:, :8, 0]
    orig = z["pred"][0, :, :8]
    exact = (orig == y).mean(1)
    print("\nSupplement: Euler integration at single updates. Actual m,v at T. 4 nodes per gate AND label "
          "interval, radial logistic moments. Second source mean^2 vs mean^2+Var/1024.")
    print("predictor    signed hits, all 8, L-H flagged, exact changes, adj flagged, exact changes, sham changes")
    rows = {}
    proposals = [("blocked", orig)]
    for i, name in enumerate(["mean", "variance"]):
        for j, horizon in [(-2, 1536), (-1, 4096)]:
            proposals.append((name+str(horizon), pred[i, :, :, j]))
    for name, f in proposals:
        hit = f == y
        flagged = f[:, 0] != f[:, 3]
        group, t, s = select(f)
        correct = hit[group, t] & hit[group, t+1]
        control = y[group, s] != y[group, s+1]
        print(name, hit.sum(), hit.all(1).sum(), flagged.sum(), (flagged & hit[:, PAIR].all(1)).sum(),
              len(group), correct.sum(), control.sum())
        rows[name+" signed"] = hit.mean(1)
        if name != "blocked":
            rows[name+" minus blocked"] = hit.mean(1)-exact
    rows["variance minus mean at 4096"] = rows["variance4096 signed"]-rows["mean4096 signed"]
    summarize(rows)


def horizon(z, extra):
    print("\nSupplement: propagated variance field to the actual warmup horizon. L,H,ZL,ZH,V-,V+")
    w = extra["horizon"]
    pred = np.sign(w[..., :2]).mean(-1)
    strict = sides(w)
    y = z["sectors"][:, ARMS, 0]
    late = z["events"][:, ARMS, 2] > 4096
    latehat = extra["crossings"][:, :, 2] > 4096
    earlier = np.sign(extra["resolved"][1][:, PAIR, -1]).mean(-1)
    print("signed input hits, forecast strict hits by arm", (pred == y).sum(0), (strict == y).sum(0))
    print("last change >4096 observed, predicted, TP", late.sum(0), latehat.sum(0), (late & latehat).sum(0))
    scores = {"warm vs +4096 signed lift L,H >.15":
              (pred[:, :2] == y[:, :2]).mean(1)-(earlier == y[:, :2]).mean(1),
              "late rate H-L": late[:, 1].astype(float)-late[:, 0],
              "late signed prediction L,H": (latehat[:, :2] == late[:, :2]).mean(1)}
    for k, name in enumerate(["L,H", "ZL,ZH", "V-,V+"]):
        ix = slice(k*2, k*2+2)
        truth, f = y[:, ix], pred[:, ix]
        switch = f[:, 0] != f[:, 1]
        print(name, "changes flagged, actual, exact changes, reverse changes", switch.sum(),
              (truth[:, 0] != truth[:, 1]).sum(), (switch & directed(f, truth)).sum(),
              (switch & directed(f[:, ::-1], truth)).sum())
        scores[name+" signs"] = (f == truth).mean(1)
        scores[name+" strict"] = (strict[:, ix] == truth).mean(1)
        scores[name+" always bilateral"] = (truth == 0).mean(1)
        scores[name+" signs minus always bilateral"] = scores[name+" signs"]-scores[name+" always bilateral"]
    summarize(scores)


def pulse(z, extra):
    ix = extra["tr_ix"]
    warm = extra["tr_warm"].reshape(-1, len(TAGS), 2, 10)
    np.testing.assert_array_equal(ix, candidates(z)[:len(ix)])
    truth = z["sectors"][ix, :, 0][:, PAIR]
    target = z["pred"][0, ix][:, PAIR]
    actual = truth[:, 0] != truth[:, 1]
    print("\nTransfer of edited gradients at C for 1536 steps, then ordinary. Preselected radial L,H changes,",
          len(ix), "of which observed changes", actual.sum())
    print("Ordered matches with actual L,H both, each arm, switch count, signed forecast hits, "
          "ordered matches on observed changes (post hoc)")
    y = sides(warm)
    metrics = {}
    for name, pair in zip(TAGS, y.transpose(1, 0, 2)):
        both = directed(pair, truth)
        print(name, both.sum(), (pair == truth).sum(), (pair[:, 0] != pair[:, 1]).sum(),
              directed(pair, target).sum(), both[actual].sum())
        metrics[name+" joint"] = both
    for name in TAGS[2:]:
        metrics["j joint minus "+name] = metrics["j joint"].astype(float)-metrics[name+" joint"]
    summarize(metrics)


def persistence(z, extra):
    ix = extra["short_indices"]
    np.testing.assert_array_equal(ix, choose(z)[:len(ix)])
    warm = z["sectors"][ix][:, PAIR, 0]
    y = sides(extra["short_checkpoints"])
    nf = len(extra["full_indices"])
    np.testing.assert_array_equal(ix[:nf], extra["full_indices"])
    yf = sides(extra["full_checkpoints"])
    print("\nLong continuations. N, 2-arm label changes from warmup, pairs switching L,H there, "
          "L,H warm switches retained with side / warm switches")
    for i, group in enumerate(("first", "radial flagged after first")):
        for j, (n, labels) in enumerate([(len(ix), y[:, 0]), (len(ix), y[:, 1])] +
                                       [(nf, f) for f in yf.transpose(1, 0, 2)]):
            ref = warm[i:n:2]
            new = labels[i::2]
            change = ref[:, 0] != ref[:, 1]
            print(group, 2**(j+15), len(ref), (new != ref).sum(),
                  (new[:, 0] != new[:, 1]).sum(), (change & directed(ref, new)).sum(), "/", change.sum())
        summarize({group+" per-arm change by 65536": (y[i::2, 1] != warm[i::2]).mean(1)})
    print("Seeds with any late support changes at these checkpoints")
    for i in range(len(ix)):
        row = np.vstack([warm[i], y[i], yf[i] if i < nf else np.empty((0, 2))]).astype(int)
        if (row != row[0]).any():
            print(z["meta"][ix[i], 0], row.tolist())


def assemble(z, resolved, terminal, transfers, short, full):
    r = np.load(resolved)
    np.testing.assert_array_equal(r["meta"], z["meta"])
    extra = dict(resolved=r["resolved"], **dict(np.load(terminal)))
    for name, inputs in [("tr", read(transfers)), ("short", np.load(short)), ("full", np.load(full))]:
        extra.update({name+"_"+k: v for k, v in inputs.items()})
    for k in ("tr_warm", "short_checkpoints", "full_checkpoints"):
        sectors(extra[k])
    assert all(np.isfinite(v).all() for v in extra.values())
    return extra


def summary(z, extra):
    print("Supplementary endpoints SHA256 resolved, tr_warm, short and full checkpoints",
          digest(*(extra[k] for k in ("resolved", "tr_warm", "short_checkpoints", "full_checkpoints"))))
    dense(z, extra["resolved"])
    horizon(z, extra)
    pulse(z, extra)
    persistence(z, extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("main", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("resolved", type=Path)
    parser.add_argument("terminal", type=Path)
    parser.add_argument("short", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("transfers", nargs="+", type=Path)
    args = parser.parse_args()
    data = dict(np.load(args.main))
    extra = assemble(data, args.resolved, args.terminal, args.transfers, args.short, args.full)
    summary(data, extra)
    np.savez_compressed(args.output, **extra)
