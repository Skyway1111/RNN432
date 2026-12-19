"""Paired fresh layouts. Only score.py opens their reference estimates."""
from ctypes import c_double, c_long
from functools import cache
from pathlib import Path
from time import perf_counter
import argparse
import tempfile

import numpy as np
from scipy.special import ndtri

from az import field
from az.estimators import refine
from az.native import F64, I32, INT, kernel
from experiments import conditional_integral as ci
from design import AC, GC, PC, PREFIX, family, lines, schedule
from rules import FAMILY, LINE, NODE, RADIUS, SETUP, inputs, points, trials
from stats import HERE, LEVEL, rng

NAMES = ("G", "A", "P", "F", "E8", "J", "A0", "Pair", "DG", "DP", "DF", "F720", "PlainP")
COLUMNS = ("estimate", "paid", "done", "planned", "setup", "points", "finished_work")
P = np.array([4,4,5,5,5,6,7,9])
TILT = 1.25
REPS = 4


@cache
def dense_kernel():
    """Price all 16 columns AND the same support tests. The underlying values are unchanged."""
    src = Path(refine.__file__).with_suffix(".cpp").read_text()
    line = "charge(16 + (1 + int(Both)) * R * count);"
    assert src.count(line) == 1
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"dense.cpp"
        path.write_text(src.replace(line, line.replace("count", "16")))
        return kernel(path, "sweep", (INT,c_double,F64,F64,F64,F64,I32,c_long,F64,INT),
                      "-march=native","-mprefer-vector-width=512","-fno-math-errno")


def integrate(w, x, idx, limit, *, angular=False, dense=False):
    model = field.unpack(w, 16, 10)
    if dense:
        assert not angular
        out = np.zeros((len(x), 8))
        dense_kernel()(len(x), 5.5, *(np.ascontiguousarray(v.T) for v in model),
                       x, idx, int(limit), out, 0)
    else:
        out = refine.sweep(model, x, idx, 5. if angular else 5.5, int(limit), angular=angular)
    return np.stack([out[:, :3].sum(1), out[:, 3]], 1)


def normalized(x, idx):
    radius = np.sqrt(np.sum(x*x, 1)-x[np.arange(len(x)), idx[:, 2]]**2)
    return np.ascontiguousarray(x/radius[:, None])


def rates(n):
    g = schedule(n, GC)
    a = schedule(n, AC)
    p = schedule(n, PREFIX+(PC-PREFIX)*P/8)
    if n == 1:
        p[-2:] = 2
    return g, a, p


def record(out, cap, setup, coef=1., imp=1., npt=0):
    # Collapse equal-weight repeats within each placement. On interruption the surviving
    # design keeps its original relative masses. An attempted partial row spends the cap.
    m = len(out)
    done = np.count_nonzero(out[:, 1])
    assert 0 < done <= m and setup < cap
    spent = int(out[:, 1].sum()) + setup
    assert spent <= cap and not out[done:].any()
    c = np.broadcast_to(coef, (m,))[:done]
    err = (1-out[:done, 0])*np.broadcast_to(imp, (m,))[:done]
    estimate = 1-np.sum(c*err)/np.sum(c)
    assert np.isfinite(estimate)
    return [estimate, cap if done < m else spent, done, m, setup, npt, spent]


def evaluate(b, rep, n, smoke=False):
    pair = inputs()[b]
    cap = 2160000*n
    root = 5190030 if smoke else 5191000
    def gen(j):
        return rng(root+j, b, rep, n)

    table = {}
    def sweep(name, x, idx, coef=1., imp=1., angular=False, dense=False):
        setup = SETUP + len(x)*(LINE+RADIUS*angular)
        x = np.ascontiguousarray(x)
        z = [integrate(w,x,idx,cap-setup,angular=angular,dense=dense) for w in pair]
        table[name] = [record(y, cap, setup, coef, imp) for y in z]
        if smoke:
            for w, y, item in zip(pair,z,table[name]):
                allrows = integrate(w,x,idx,2**45,angular=angular,dense=dense)
                end = np.searchsorted(np.cumsum(allrows[:, 1]), cap-setup, side="right")
                assert end == item[2]
                np.testing.assert_array_equal(y[:end], allrows[:end])
                if dense:
                    active = integrate(w,x,idx,2**45)
                    np.testing.assert_array_equal(active[:, 0], allrows[:, 0])
                    assert np.all(active[:, 1] <= allrows[:, 1])
        return z

    def nodes(name, x, args, coef=1., imp=1., fixed=LINE, dense=False, single=False):
        spec, trial = args
        setup = SETUP + fixed*len(x) + (0 if single else NODE*len(trial))
        z = [points(w,x,spec,trial,cap-setup,dense) for w in pair]
        table[name] = [record(y,cap,setup,coef,imp,len(trial)) for y in z]
        if smoke:
            rows = np.repeat(np.arange(len(x)), spec[:, 0])
            assert len(rows) == len(trial)
            check = x[rows]
            check[np.arange(len(rows)), spec[rows, 1]] = trial[:, 0]
            assert np.isfinite(check).all()
            np.testing.assert_array_equal(np.argsort(check,axis=1)[:, -2], trial[:, 1])
            np.testing.assert_allclose(np.bincount(rows, trial[:, 2]), 1., atol=1e-14, rtol=0)
            for w, y, item in zip(pair,z,table[name]):
                allrows = points(w,x,spec,trial,dense=dense)
                end = np.searchsorted(np.cumsum(allrows[:, 1]), cap-setup, side="right")
                assert end == item[2]
                np.testing.assert_array_equal(y[:end], allrows[:end])
                np.testing.assert_array_equal(allrows[:, 0], points(w,x,spec,trial,dense=not dense)[:, 0])
        return z

    g, a, p = rates(n)
    for name, r in zip(("G","A","P"),(g,a,p)):
        # Equal schedules share every random number. Role counts differ by work allocation.
        unit, idx, q, coef, role, imp = lines(r, gen(0), TILT)
        if smoke:
            np.testing.assert_allclose(np.bincount(role,coef), 1., rtol=0, atol=1e-13)
        if name == "A":
            sweep(name, normalized(ndtri(unit),idx), idx, coef, imp, angular=True)
            continue
        x = ndtri(unit*ci.TOP)
        if name == "G":
            sweep(name,x,idx,coef,imp)
            sweep("DG",x,idx,coef,imp,dense=True)
        else:
            count = P[idx[:, 2]-2]
            args = trials(x,idx,q,gen(1),count,.65,"edge")
            nodes(name,x,args,coef,imp)
            nodes("DP",x,args,coef,imp,dense=True)
            nodes("PlainP",x,trials(x,idx,q,gen(1),count),coef,imp)

    # Original joint histories and eight points. A0 gets the same untruncated quantiles.
    x, idx, q = ci.histories(n,"joint",gen(2))
    sweep("J",x,idx)
    u, check, _ = ci.histories(n,"joint",gen(2),top=1.)
    if smoke:
        np.testing.assert_array_equal(idx,check)
    sweep("A0",normalized(u,idx),idx,angular=True)
    nodes("E8",x,trials(x,idx,q,gen(3)))

    for name, mode in [("F","min"),("Pair","pair")]:
        x, spec, trial, imp = family(n,gen(4),mode,1.3)
        args = spec,trial
        nodes(name,x,args,imp=imp,fixed=FAMILY,single=True)
        if name == "F":
            nodes("DF",x,args,imp=imp,fixed=FAMILY,dense=True,single=True)
            nodes("F720",x,args,imp=imp,fixed=720,single=True)
    return np.array([table[k] for k in NAMES]).transpose(1,0,2)


def active_iid(b, smoke=False):
    # A cost diagnostic only. Use the same price for hidden masks, readout and first sign.
    count = 8192
    x = rng(5190040 if smoke else 5191100,b).standard_normal((count,10))
    spec = np.tile(np.array([1,9],np.int32),(count,1))
    trial = np.column_stack([x[:,9], np.argsort(x,axis=1)[:, -2], np.ones(count)])
    return np.array([points(w,x,spec,trial)[:,1].mean() for w in inputs()[b]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke","collect","recheck"])
    parser.add_argument("start", type=int, nargs="?", default=32)
    parser.add_argument("end", type=int, nargs="?", default=192)
    args = parser.parse_args()
    if args.mode == "smoke":
        print("Schedule by cap for G A P")
        for n in LEVEL:
            print(n, *rates(int(n)))
        for b in [1,13]:
            for n in (1,4,16,64):
                tic = perf_counter()
                d = evaluate(b,0,n,True)
                print("smoke", b,n,"wall",round(perf_counter()-tic,4),
                      "spent and done", np.mean(d[...,1]/(2160000*n)),np.min(d[...,2]/d[...,3]),flush=True)
            print("active mean iid forward", active_iid(b,True))
        return
    assert 32 <= args.start < args.end <= 192
    path = HERE / f"raw-{args.start}-{args.end}.npz"
    if args.mode == "recheck":
        with np.load(path) as f:
            data, iid = f["data"], f["iid"]
        for b in dict.fromkeys([args.start, args.end-1]):
            np.testing.assert_array_equal(iid[b-args.start],active_iid(b))
            for j,n in enumerate(LEVEL):
                y = evaluate(b, 0, int(n))
                np.testing.assert_array_equal(y,data[b-args.start,0,j])
        print("Bitwise rerun all four levels and every method at both slice endpoints",path.name)
        return
    tic = perf_counter()
    data = []
    iid = []
    for b in range(args.start,args.end):
        iid.append(active_iid(b))
        data.append([[evaluate(b,rep,int(n)) for n in LEVEL] for rep in range(REPS)])
        if b==args.start or (b+1)%4 == 0:
            print("computed",2160000+b, "elapsed",round(perf_counter()-tic,3),flush=True)
    np.savez_compressed(path,data=data,iid=iid,methods=NAMES,columns=COLUMNS,
                        starts=2160000+np.arange(args.start,args.end),level=LEVEL)
    print("saved",path.name, np.shape(data))


if __name__ == "__main__":
    main()
