"""Shared streams, checkpoints and metering for #2738."""
import hashlib
import resource
from pathlib import Path
import time
import threading
INIT_LOCK = threading.Lock()

import numpy as np
from az.learner import advance, initial
from az.panel import choices
from experiments.lessons.choose import select

HERE = Path(__file__).resolve().parent
B, BEGIN, STEP, END, FORK = 1024, 8192, 512, 24576, 2048
RULES = ("easy", "-easy", "iid")
CHUNK = 128
KEY = 5650000

def key(i, k):
    return (KEY + 1000*k + i) if i < 1000 else (KEY + 9000 + (i-1000)*10 + k)

def rng(i,k):
    return np.random.default_rng(key(i,k))

def elapsed():
    return np.array([time.thread_time(), time.perf_counter()])

def cost():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(f"CPU self {time.process_time():.5f} children {child.ru_utime+child.ru_stime:.5f} "
          f"RSS KiB {resource.getrusage(0).ru_maxrss} maxchild {child.ru_maxrss}",flush=True)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def candidates(g):
    return g.standard_normal((CHUNK,2,10,B),dtype="f")

def grade(w, panels):
    x = np.concatenate([g.normal(size=(16384,10)) for g in panels])
    pred, y = choices(w,x)
    return (pred==y).reshape(*w.shape[:-1],2,16384).sum(-1,dtype=np.int32)

def prefix(i):
    start = elapsed()
    with INIT_LOCK:
        w = np.stack([initial(key(i,0))]*3)
    setup = elapsed()-start
    pair = rng(i,1)
    bits = hashlib.sha256()
    states = []
    meter = np.zeros((BEGIN//STEP,4,2))
    for t in range(0,BEGIN,CHUNK):
        dates = meter[t//STEP]
        a = elapsed()
        x = candidates(pair)
        dates[0] += elapsed()-a
        for j,rule in enumerate(RULES):
            a = elapsed()
            if j<2:
                chosen = select(w[j],t,x,rule)
                bits.update(np.packbits(chosen).tobytes())
            else:
                advance(w[j],t,x[:,0].copy())
            dates[1+j] += elapsed()-a
        if (t+CHUNK)%STEP==0:
            assert np.isfinite(w).all()
            states.append(w.copy())
    return dict(i=i, start=key(i,0), states=np.array(states), selections=bits.hexdigest(), meter=meter, setup=setup)

def warm():
    w = initial(5659000)
    select(w,0,np.empty((0,2,10,B),"f"),"easy")
    advance(w,0,np.empty((0,10,B),"f"))
    choices(w[0],np.zeros((32,10)))

def save(path,**data):
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as f:
        np.savez(f,**data)
    tmp.replace(path)

def load(path):
    with np.load(path) as d:
        return dict(d)
