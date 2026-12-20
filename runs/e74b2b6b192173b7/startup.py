"""One genuine first public call. Print timing only."""
import time
start = time.perf_counter_ns()
import sys
import subprocess
import json
import ctypes as ct
from pathlib import Path
import numpy as np

mode = sys.argv[1]
if mode=="switch":
    from az.estimators import strata
if mode=="rivals":
    from az.estimators import rivals
if mode=="lattice":
    from az.estimators import lattice
    lattice.th.set_num_threads(1)
if mode=="joint":
    from experiments import conditional_integral as ci
    from az.estimators import refine
imports = time.perf_counter_ns()
with np.load("data/models.npz") as archive:
    w = tuple(archive["example."+k].astype(float) for k in ("Wi","Wh","Wo"))
weights = np.concatenate([x.ravel() for x in w])
data = time.perf_counter_ns()
original = subprocess.run
compile_ns = 0
def compiler(*args,**kwargs):
    global compile_ns
    before = time.perf_counter_ns()
    out = original(*args,**kwargs)
    compile_ns += time.perf_counter_ns()-before
    return out
subprocess.run = compiler
begin = time.perf_counter_ns()
if mode in ("switch","rivals","lattice"):
    ({"switch":lambda: strata.estimate(w,900000),"rivals":lambda: rivals.estimate(w,900000),
      "lattice":lambda: lattice.estimate(w,900000)})[mode]()
elif mode=="joint":
    x,idx,q = ci.histories(1,"joint",np.random.default_rng([5412000,0,1]))
    out = refine.sweep(w,x,idx,ci.H,2160000-24000-720*240)
    assert out[0,3]>0
    out[:,:3].sum()/np.count_nonzero(out[:,3])
else:
    so = ct.CDLL(str(Path(__file__).parent/".cache"/"race.so"))
    p,i = ct.c_void_p,ct.c_int
    so.measure.argtypes = i,i,p,p,p,i,i,p,ct.c_uint64,i,p
    so.measure.restype = None
    z = np.empty(11)
    bank = np.empty((11,320),"f")
    state = np.random.default_rng(5419980).bit_generator.random_raw(32)
    for m in ([5] if mode=="fresh" else [3,0]):
        so.measure(m,4,weights.ctypes.data,bank.ctypes.data,None,320,0,state.ctypes.data,0,1,z.ctypes.data)
stop = time.perf_counter_ns()
print(json.dumps([mode,imports-start,data-imports,compile_ns,stop-begin,stop-start]))
