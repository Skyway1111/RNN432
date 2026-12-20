"""Rebuilt #2410 competitors, unmodified double kernel, and timing inputs."""
import ctypes as ct
from functools import cache
import os
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
from fast import fn, P, I, h, CAPS, pack, run
from check import models


class NativeQuery(ct.Structure):
    _fields_ = [(name, P) for name in "x weight tilt trial spec".split()] + [
        (name, I) for name in "n setup cap".split()
    ]


@cache
def double_fn():
    return fn("controls", "original64", P, P, I, P)


class Original:
    def __init__(self, *plan):
        self.plan = plan
        self.ptr = (NativeQuery * len(plan))()
        for raw, q in zip(self.ptr, plan):
            x, idx, _, weight, tilt = q.grid
            spec = q.spec if q.trial is not None else idx
            for v in (x, weight, tilt, q.trial):
                assert v is None or (v.flags.c_contiguous and v.dtype == float)
            assert spec.flags.c_contiguous and spec.dtype == np.int32
            raw.x, raw.weight, raw.tilt = [v.ctypes.data for v in (x, weight, tilt)]
            raw.trial = q.trial.ctypes.data if q.trial is not None else None
            raw.spec = spec.ctypes.data
            raw.n, raw.setup, raw.cap = len(x), q.setup, q.cap

    def __call__(self, w):
        z = np.empty((len(self.plan), 4))
        ns = double_fn()(w.ctypes.data, self.ptr, len(z), z.ctypes.data)
        return ns, z


@cache
def iid_fn():
    return fn("controls", "iid", I, I, P, P, I, P, P)


def iid(mode, w, n, state, bank=None, tile=4):
    assert n%16 == 0 and (mode in (1,5) or bank.shape == (11,n))
    z = np.empty(3,np.int32)
    ns = iid_fn()(mode,tile,w.ctypes.data,None if bank is None else bank.ctypes.data,
                  n,state.ctypes.data,z.ctypes.data)
    return ns, z[0]


def bank(w, n, state):
    t = clock()
    x = np.empty((11,n),'f')
    iid(3,w,n,state,x)
    gen = clock()-t
    t = clock()
    den = np.abs(x[0].astype(float))
    ratio = np.divide(x[1],den,out=np.copysign(np.full(n,np.inf),x[1]),where=den>0)
    y = np.ascontiguousarray(x[:,np.lexsort((ratio,x[0]>0))])
    return x,y,gen,clock()-t


def load_ticks():
    a = np.array([row.split()[1:9] for row in Path("/proc/stat").read_text().splitlines()
                  if row.startswith("cpu") and row[3].isdigit()],float)
    return np.c_[a.sum(1),a[:,3]+a[:,4]]


def pin(before,avoid=-1):
    dt = load_ticks()-before
    busy = 1-dt[:,1]/np.maximum(dt[:,0],1)
    sibling = [list(map(int,Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
                        .read_text().strip().split(","))) for i in range(len(busy))]
    allowed = [i for i in os.sched_getaffinity(0) if avoid not in sibling[i]]
    cpu = min(allowed,key=lambda i: busy[i]+busy[sibling[i]].sum())
    os.sched_setaffinity(0,{cpu})
    print("cpu",cpu,"siblings",sibling[cpu],"recent load",busy.round(2),"host",os.getloadavg(),flush=True)
    return cpu


def timed_weights(root=5464000):
    w = models()
    e = np.random.default_rng(root).standard_normal(w.shape)
    return np.stack([w,w+.002*e,w+.004*e],1).reshape(-1,432)


def verify():
    from az import panel
    from fast import all_points
    before=load_ticks()
    rng = np.random.default_rng(5460010)
    state = rng.bit_generator.random_raw(32)
    orig = state.copy()
    w = models()[1]
    q = h.layout(CAPS[-1],5460011)
    p = all_points(CAPS[-1],5460011)
    pin(before)
    x,y,_,_ = bank(w,512,state)
    for j in (4,8):
        s = orig.copy()
        fresh = iid(5,w,512,s,tile=j)[1]
        assert fresh == iid(0,w,512,state,x,j)[1] == iid(6,w,512,state,y,j)[1]
        np.testing.assert_array_equal(s,state)
    n=1<<15
    x,y,_,_ = bank(w,n,state)
    for bank0 in (x,y):
        target = np.argsort(-bank0[:10],axis=0,kind='stable')[1]
        np.testing.assert_array_equal(target,bank0[10])
    diff=[]
    for w in models():
        for mode,x0 in ((0,x),(6,y)):
            a,b = panel.choices(w,x0[:10].T.astype(float))
            diff.append(int(iid(mode,w,n,state,x0)[1]-np.sum(a==b)))
    print('bank vs double absolute hit differences',diff)
    assert np.max(np.abs(diff)) <= 3
    for qs in (q,(p,)):
        fn64 = Original(*qs)
        start=clock()
        for w in timed_weights(5460012):
            t,z = fn64(w)
            actual = np.array([b.run(w) for b in qs])[:,[0,1,2,6]]
            np.testing.assert_allclose(z,actual,rtol=0,atol=1e-12)
        print("native double",t/1e6,"ms", (clock()-start)/1e9,"s incl compiler")
    print("verified direct and optimized double controls")


if __name__=="__main__":
    verify()
