"""Shared numerics for the cut and all autonomous continuations."""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import ctypes as ct
import subprocess
import tempfile
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from az import tiny
from experiments.tiny_feedback import design

HERE = Path(__file__).resolve().parent
ROOT = HERE / ".cache"
CUT, END, BATCH, CHUNK = 1536, 16384, 1024, 512
RELEASE = np.array([[0, 0], [CUT, CUT]], np.int32)
assert os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ["OPENBLAS_NUM_THREADS"]=="1"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        h.update(np.ascontiguousarray(value))
    return h.hexdigest()


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def parts(z, i):
    return {k: v[i] for k, v in z.items()}


def paired(fn, inputs):
    """Main thread pairs with just one other CPU worker."""
    it = iter(inputs)
    with ThreadPoolExecutor(1) as pool:
        for first in it:
            second = next(it, None)
            if second is None:
                yield fn(first)
                break
            future = pool.submit(fn, second)
            yield fn(first)
            yield future.result()


def sectors(w):
    """Knot and tail signs in exact integer arithmetic after clearing dyadic denominators."""
    f = [float(x).as_integer_ratio() for x in w]
    unit = max(q for _, q in f)
    a,b,r,u,v,h,c,d,e,t = [p*(unit//q) for p,q in f]
    def margin(x,y):
        return (e-c)*max(0,x) + (t-d)*max(0,y)
    values = [margin(a,b),margin(-a,-b)]
    for sign in (-1,1):
        x = max(0,sign*a)
        y = max(0,sign*b)
        g,l = r*x+u*y,v*x+h*y
        values.append(margin(g,l))
        if a:
            values.append(margin(0,(a*l-b*g)*(1 if a>0 else -1)))
        if b:
            values.append(margin((b*g-a*l)*(1 if b>0 else -1),0))
    return int(min(values)<0) - int(max(values)>0) if any(values) else 2


def sides(w):
    return np.fromiter(map(sectors,w.reshape(-1,10)),np.int8).reshape(w.shape[:-1])


@cache
def build():
    tiny._kernel()
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/"step.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-ffast-math",
                        "-fopenmp-simd", "-fPIC", "-shared", HERE/"step.cpp", "-o", so], check=True)
        lib = ct.CDLL(str(so))
    a = np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    lib.advance.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,i]+[a]*6
    lib.advance.restype = ct.c_int
    lib.history.argtypes = [ct.c_int,a,a,a]
    lib.history.restype = None
    return lib


def prefix(seed, start, weak, donor=False):
    train = tiny._kernel()
    arm = int(weak[0]==0)
    p = int(weak[arm])
    assert abs(p)==1 and weak[1-arm]==0
    rng = np.random.default_rng(int(seed)+3100000)
    state = np.zeros((2,3,10))
    state[:,0] = start
    out = np.empty((CHUNK,2,10))
    path = np.empty((CHUNK,10))
    q = np.zeros(2)
    for t,stop in ((0,512),(512,1024),(1024,1472),(1472,CUT)):
        n = stop-t
        data = rng.standard_normal((n,2,BATCH))
        path[0] = state[arm,0]
        if t==CUT-64 and not donor:
            # Accumulate only the last 64 v terms using precisely the native pre-step weights.
            shadow = np.tile(state,(2,1,1))
            shadow[2:,2] = 0
            mask = np.tile(RELEASE,(2,1))
            for h,batch in enumerate(data):
                path[h] = shadow[arm,0]
                shadow[2:,:2] = shadow[:2,:2]
                train(t+h,1,4,batch,shadow,out,mask)
            state = shadow[:2].copy()
            recent = shadow[2:]
        else:
            if t==CUT-64:
                recent = state.copy()
                recent[:,2] = 0
                train(t,n,2,data,recent,out,RELEASE)
            train(t,n,2,data,state,out,RELEASE)
            path[1:n] = out[:n-1,arm]
        build().history(n,path,data,q)
    k = int(np.argmax(abs(state[arm,0,:2])))
    return dict(seed=seed,start=start,weak=weak,arm=arm,p=p,k=k,duo=state,tail=recent[:,2],
                q=q,rng=json.dumps(rng.bit_generator.state))


def suffix_rng(row, alternate=False):
    rng = np.random.default_rng(int(row["seed"])+4100000)
    if not alternate:
        rng.bit_generator.state = json.loads(str(row["rng"]))
    return rng
