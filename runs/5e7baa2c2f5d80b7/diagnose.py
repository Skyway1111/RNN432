"""Post-score checks. H is the high self-edge arm at r=1.75."""
import argparse
import ctypes as ct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiment import FLAGS, HERE, LR, digest, edit, kernel
from field import polar
from long import path
from pack import sectors
from recount import sides
from report import summarize
from resolve import build, lookup
from terminal import run

TAGS = ("mean", "all", "j", "k", "row j", "row k", "v", "read j", "read k", "minus j", "minus v",
        "minus row k", "minus read j")


def selected(z):
    y = z["sectors"][:, :, 0]
    weak = (y[:, 3] == 0) & ((z["sectors"][:, 3, 1] > .01) | (z["sectors"][:, 3, 2] < .99))
    ix = np.flatnonzero((y[:, 0] != y[:, 3]) | weak)
    initial = np.concatenate([z["final"][ix][:, [0, 3], None], z["post"][ix]], axis=2)
    lib = kernel()
    pairs = zip(z["meta"][ix, 0], initial)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda row: path(lib, *row, range(15, 17))[0], pairs))
    return ix, np.stack(results)


def audit(z, forecast):
    """Actual CE gradient at the coarse forecast's H endpoint, independent of correctness."""
    coarse, fine = build(), build(True)
    table = lookup()
    checks = []
    for w, (_, _, j, p, _) in zip(forecast, z["meta"]):
        values = []
        for lib in (coarse, fine):
            g = np.empty((2, 10))
            lib.field(w, table, g[0], g[1])
            values.append(p*g[0, j])
        checks.append([*values, *(polar(w, j, p, n, 80)[1] for n in (128, 320))])
    return np.asarray(checks)


def shocks(z, count, self_only=False):
    with tempfile.TemporaryDirectory() as tmp:
        so = tmp+"/shock.so"
        subprocess.run(["g++", *FLAGS.split(), "-DREFINE=1", HERE/"shock.cpp", "-o", so], check=True)
        lib = ct.CDLL(so)
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.noisy.argtypes = [ct.c_int]*3+[index]+[array]*4+[index]
    lib.noisy.restype = None
    table = lookup()
    steps = np.arange(1, 16385)
    rates = np.column_stack([1-.001*LR[:16384], LR[:16384]/(1-.9**steps), 1/np.sqrt(1-.999**steps)])

    def one(i):
        meta = z["meta"][i]
        seed, t, j, _, _ = meta
        k = 1-j
        noise = np.random.default_rng(seed+5100000).standard_normal((16384-t, 8))
        rowj, rowk, v, rj = 3 << (2+2*j), 3 << (2+2*k), 1 << (4-j), 1 << (6+j)
        masks = np.array([0, 255, 1 << j, 1 << k, rowj, rowk, v, rj, 1 << (6+k),
                          255 ^ (1 << j), 255 ^ v, 255 ^ rowk, 255 ^ rj], np.int32)
        if self_only:
            kk = 1 << (2+3*k)
            masks = np.array([0, 255, kk, 255 ^ kk, rowk], np.int32)
        work = np.repeat(edit(meta, z["state"][i])[3:4], len(masks), 0)
        last = np.zeros(len(work), dtype=np.int32)
        lib.noisy(len(work), t, j, masks, rates, table, noise, work, last)
        assert np.isfinite(work).all()
        return work[:, 0], last

    with ThreadPoolExecutor(2) as pool:
        return map(np.stack, zip(*pool.map(one, range(count))))


def report(z, aux, extra):
    print("\nPost hoc numerical and noise audit. All H endpoints, same forecast optimizer and clock.")
    ix, future = extra["chosen"], extra["future"]
    y = z["sectors"][:, 3, 0]
    if len(ix):
        keep = (sides(future) == z["sectors"][ix][:, None, [0, 3], 0]).all(2)
        warm, ties, acc = z["sectors"][ix, 3].T
        changed = warm != z["sectors"][ix, 0, 0]
        print("On observed L,H warm switches ONLY. Number retaining both labels at 32768 and 65536",
              keep[changed].sum(0), "of", changed.sum())
        print("exceptions", z["meta"][ix[changed & ~keep.all(1)], 0])
        print("H both with ties>.01 or accuracy<.99 at warmup. Postselected. Seed, [side,tie,acc] at 16384,32768,65536")
        for k in np.flatnonzero((warm == 0) & ((ties > .01) | (acc < .99))):
            print(z["meta"][ix[k], 0], z["sectors"][ix[k], 3].tolist(), sectors(future[k, :, 1]).tolist())
    g, f, ref, truth = extra["angular"].T
    print("Gradient at coarse H endpoint. Direct polar 128 vs 320 GL mean/max discrepancy",
          np.mean(abs(ref-truth)), np.max(abs(ref-truth)))
    summarize({"uniform 4 nodes abs gradient error": abs(g-truth),
               "split near logit roots abs gradient error": abs(f-truth),
               "uniform sign hit": g*truth > 0, "split sign hit": f*truth > 0})
    names = ("uniform", "both halves", "X<0", "X>0")
    print("Refinement on high-slope sectors: name, predicted both by input signs, hits, strict hits, late exits")
    w = np.concatenate([aux["horizon"][None, :, 1], extra["fine"]])
    late = np.concatenate([aux["crossings"][None, :, 1, 2], extra["late"]])
    for label, point, exits in zip(names, w, late):
        pred = np.sign(point[:, :2]).mean(1)
        print(label, (pred == 0).sum(), (pred == y).sum(), (sides(point) == y).sum(), (exits > 4096).sum())
    simulation = extra["sampled"]
    hits = sides(simulation)
    n = len(hits)
    print("Synthetic independent Gaussian gradient fluctuations, one draw per start, opposite readout rows.")
    print("First", n, "H, actual both", (y[:n] == 0).sum(), "actual late", (z["events"][:n, 3, 2] > 4096).sum())
    print("Coordinates, strict both, strict hits, last change after +4096")
    for tag, values, last in zip(TAGS, hits.T, extra["sampled_last"].T):
        print(tag, (values == 0).sum(), (values == y[:n]).sum(), (last > 4096).sum())
    correct = (hits == y[:n, None]).astype(float)
    scores = {("all vs "+tag if i < 9 else "removal cost "+tag[6:]): correct[:, 1]-correct[:, i]
              for i, tag in enumerate(TAGS) if i != 1}
    summarize({**scores, "noise all vs always bilateral": correct[:, 1]-(y[:n] == 0)})
    print("High self-edge missed one-sided outcomes vs false alarms under all coordinate noise",
          ((hits[:, 1] == 0) & (y[:n] != 0)).sum(), ((hits[:, 1] != 0) & (y[:n] == 0)).sum())


def diagnostics(z, aux, n, pilot):
    chosen, future = (np.empty(0, int), np.empty((0, 2, 2, 10))) if pilot else selected(z)
    if len(chosen):
        sectors(future)
    angular = audit(z, np.ascontiguousarray(aux["horizon"][:, 1]))
    trials = [run(z["meta"], z["state"], None, mode, [3]) for mode in (1, 2, 3)]
    fine = np.stack([w[:, 0] for w, ev in trials])
    late = np.stack([ev[:, 0, 2] for w, ev in trials])
    sampled, sampled_last = shocks(z, n)
    print("Separate no-noise arithmetic vs split mean. Max final |weight| difference, support mismatches",
          abs(fine[0, :n]-sampled[:, 0]).max(), (sides(fine[0, :n]) != sides(sampled[:, 0])).sum())
    print("Post hoc SHA256 fine,late,sampled,sampled_last", digest(fine, late, sampled, sampled_last))
    return dict(chosen=chosen, future=future, angular=angular, fine=fine,
                late=late, sampled=sampled, sampled_last=sampled_last)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("terminal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    z = dict(np.load(args.source))
    aux = dict(np.load(args.terminal))
    if args.pilot:
        aux = {k: v[:len(z["meta"])] for k, v in aux.items()}
    extra = diagnostics(z, aux, args.n, args.pilot)
    report(z, aux, extra)
    np.savez_compressed(args.output, **extra)
