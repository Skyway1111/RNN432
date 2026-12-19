"""Predict from W, then measure on independent reference streams. See run.sh."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import process_time, perf_counter
import sys

import numpy as np
import torch

from az.estimators import race_local
from az.model import NAMES, SAMPLE_OPS, load, noisy
from controls import point_grid, points, lattice_grid, qmc
from diagnose import diagnose, intervention, old
from iid import CODES, draw, reference, sparse
from refine import LEVEL, LINE, SETUP, estimate, grid, solve

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/".cache"
CACHE.mkdir(exist_ok=True)
LEVELS = tuple(2**j for j in range(9))
CAPS = np.array(LEVELS)*LEVEL
K = CAPS//SAMPLE_OPS
METHODS = ("exact","old","lattice","stagger","gauss","plain","oldplain","three","frozen","terminal","secant")
DIAG = ("YL","FDZ","FDZYL","L","Y","F","D","Z","P","FDZYLP","H","m","M")
MODES = ("three","frozen","terminal")
ALT = tuple(range(2144100,2144108))
COND = ("exact","lattice","stagger","gauss","three","terminal")
SIGMA = (.002,.004,0.)
COPIES = 96
EXTRA = 24
FULL = 8
IID = 4
NREF = 2**22
NCLEAN = 2**24


def digest(data):
    h = sha256()
    for k in sorted(data):
        a = np.ascontiguousarray(data[k])
        for val in (k,a.dtype.str,str(a.shape)):
            h.update(val.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def model_id(w):
    return sha256(b"".join(v.tobytes() for v in w)).hexdigest()


def panel(g,b):
    w = load(NAMES[b])
    if g==2:
        return [w]
    return noisy(w,SIGMA[g],COPIES,2140000+10*g+b)


def role(code):
    p,q,r = code//100,code//10%10,code%10
    k = np.maximum.reduce([p,q,r])
    return 3*(k-2)+2*(k==p)+(k==q)


def summarize(hit,mass,idx):
    i,j,k = idx.T
    tags = np.column_stack([100*i+10*j+k,100*i+10*k+j,100*k+10*i+j])
    h = np.bincount(tags.ravel(),weights=hit.ravel(),minlength=1000)[CODES]
    v = np.bincount(tags.ravel(),weights=mass.ravel(),minlength=1000)[CODES]
    assert np.all(v>0)
    return h/v


def grouped(x):
    return np.bincount(role(CODES),weights=x)/np.bincount(role(CODES))


def forecast(w,j):
    all_rows,counts,split = [],[],[]
    for n in LEVELS:
        cap = n*LEVEL
        x,idx,_,sp,f,hi = grid(n)
        rec = n in (8,256)
        p,c,info,a = solve(w,cap,detail=True)
        v,d,meta = old.solve(w,cap)
        row = [(p,c),(v,d)]
        counts.append((*info[:-1],*meta[:-1]))
        out = qmc(w,n,rec)
        row.append(out[:2])
        if rec:
            cond = [summarize(f*a[:,:3],f*sp,idx),out[2]]
        for method in ("stagger","gauss"):
            out = points(w,n,method,rec)
            row.append(out[:2])
            if rec:
                cond.append(summarize(out[2],f*sp,idx))
        row += [(info[-1],c),(meta[-1],d)]
        for m in MODES:
            z = old.integrate(w,x,idx,mode=m,high=hi)
            cost = SETUP+LINE*len(x)+z[:,3].sum()
            row.append((np.sum(f*z[:,:3]),cost))
            if rec and m!="frozen":
                cond.append(summarize(f*z[:,:3],f*sp,idx))
        if rec:
            split.append(np.array([grouped(u) for u in cond]))
        row.append(race_local.solve(w,n,"secant") if n<=8 else (np.nan,0))
        all_rows.append(row)
    layers = np.array(all_rows)
    assert layers.shape == (9,len(METHODS),2)
    valid = layers[:,:,1]>0
    assert np.isfinite(layers[:,:,0][valid]).all()
    assert (layers[:,0,1]<=CAPS).all() and (layers[:,3:5,1]<=CAPS[:,None]).all()
    changes = np.full((len(DIAG),2),np.nan)
    for h,flag in enumerate(DIAG if j<EXTRA else DIAG[:3]):
        changes[h] = diagnose(w,flag,high=8. if flag=="H" else 4.)
    record = dict(model=model_id(w),forecast=layers,counters=np.array(counts),role=split,changes=changes)
    if j<FULL:
        record["family"] = np.asarray(cond)
        record["layout"] = np.array([[[solve(w,n*LEVEL,seed=s)[0],old.solve(w,n*LEVEL,seed=s)[0]]
                                      for n in (1,8,256)] for s in ALT])
    return record


def observed(w,g,b,j,n,base=2140000):
    hist = np.array([reference(w,n//2,[base+1000,g,b,j,i]) for i in range(2)])
    h = np.array([[np.bincount(role(CODES),weights=v) for v in half] for half in hist], np.int64)
    draws = np.array([np.cumsum(draw(w,int(K[-1]),[base+2000,g,b,j,r]))[K-1] for r in range(IID)])
    x = np.random.default_rng([base+4200,g,b,j]).standard_normal((10,8192))
    ops = sparse(w,x)
    record = dict(model=model_id(w),hist=h,draw=draws,sparse=np.array([ops.mean(),ops.std()]))
    if j<FULL:
        record["family_hist"] = hist.astype(np.int32)
    return record


def combine(records):
    return {key:np.array([row[key] for row in records if key in row]) for key in records[0]}


def stack(rows):
    return {key:np.concatenate([row[key] for row in rows]) for key in rows[0]}


def read(path):
    with np.load(path) as z:
        return {k:z[k] for k in z.files}


def precompute():
    for n in LEVELS:
        grid(n)
        old.rule(n)
        lattice_grid(n)
        point_grid(n,"gauss")
        point_grid(n,"stagger")
    for s in ALT:
        for n in (1,8,256):
            grid(n,s)
            old.rule(n,s)
    for flag in DIAG:
        intervention(flag)


def task(mode,g,b):
    ws = panel(g,b)
    if mode=="forecast":
        action = lambda j: forecast(ws[j],j)
    else:
        pred = read(CACHE/f"forecast_{g}_{b}.npz")
        np.testing.assert_equal(pred["model"],[model_id(w) for w in ws])
        action = lambda j: observed(ws[j],g,b,j,NCLEAN if g==2 else NREF)
    started = process_time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(action,range(len(ws))))
    data = combine(records)
    np.savez_compressed(CACHE/f"{mode}_{g}_{b}.npz",**data)
    print(mode,g,NAMES[b],len(ws),digest(data),"CPU",round(process_time()-started,2),flush=True)


def collect(mode):
    rows = [read(CACHE/f"{mode}_{g}_{b}.npz") for g in range(3) for b in range(6)]
    data = stack(rows)
    assert len(data["model"])==12*COPIES+6
    np.savez_compressed(ROOT/f"{mode}.npz",**data)
    print(mode,"SHA",digest(data),"shapes",{k:v.shape for k,v in data.items()})
    if mode=="forecast":
        x,c = data["forecast"].transpose(3,0,1,2)
        counters = data["counters"]
        print("Stops exact,old",(counters[:,:,0]!=counters[:,:,1]).sum(),(counters[:,:,6]!=counters[:,:,7]).sum())
        print("Max cost/cap",dict(zip(METHODS,np.round((c/CAPS[None,:,None]).max((0,1)),5).tolist())))
        print("Mean forecast by group",x[:-6,:,0].reshape(2,-1,9).mean(1))
    else:
        pred = read(ROOT/"forecast.npz")
        np.testing.assert_equal(pred["model"],data["model"])
        print("nRef",np.unique(data["hist"][:,:,0].sum((1,2)),return_counts=True))


def trial():
    torch.set_num_threads(1)
    precompute()
    # All trial streams stay in the development range.
    ws = [noisy(load(name),.002,1,2153670+b)[0] for b,name in enumerate(NAMES)]
    record = forecast(ws[0],0)
    print("Shapes",[(k,np.shape(v)) for k,v in record.items()])
    print("Dev example",METHODS)
    print(record["forecast"][:,:,0].round(6))
    print("cost/cap",np.round(record["forecast"][:,:,1]/CAPS[:,None],3))
    for arm in (0,FULL,EXTRA):
        start,cpu = perf_counter(),process_time()
        with ThreadPoolExecutor(max_workers=2) as p:
            runs = list(p.map(lambda w:forecast(w,arm),ws))
        print("Dev six forecast j",arm,"wall",round(perf_counter()-start,3),"CPU",round(process_time()-cpu,3))
        assert (runs[0]["forecast"][:-1,0,0]==record["forecast"][:-1,0,0]).all()
    test = observed(ws[0],0,0,0,2**19,2150000)
    assert test["hist"][:,0].sum()==2**19
    for i in range(2):
        start,cpu = perf_counter(),process_time()
        with ThreadPoolExecutor(max_workers=2) as p:
            results = list(p.map(lambda j:reference(ws[j],2**21,2153660+j),range(2)))
        print("Two dev half references",np.sum(results,axis=(1,2)),"wall",round(perf_counter()-start,3),
              "CPU",round(process_time()-cpu,3))


if __name__=="__main__":
    torch.set_num_threads(1)
    start = perf_counter()
    action = sys.argv[1]
    if action=="trial":
        trial()
    elif action=="collect":
        collect(sys.argv[2])
    elif action in ("forecast","observed"):
        if action=="forecast":
            precompute()
        for z in range(*map(int,sys.argv[2:4])):
            task(action,*divmod(z,6))
    else:
        raise ValueError(action)
    print(action,"CPU",round(process_time(),3),"wall",round(perf_counter()-start,3))
