"""Separate page-hot layout construction, loading, first calls and per-model prices."""
from dataclasses import replace
from cases import *
from supplement import mixed_nodes,fast_grid,center
import audit
import time
import json
import sys
import subprocess


def measure_once(f):
    start = time.perf_counter_ns()
    out = f()
    return time.perf_counter_ns()-start,out


def cold(source,cap,price=2488):
    for f in (lattice.latin_inputs,lattice.inputs):
        f.cache_clear()
    if source=="first":
        lattice._cdf_t.cache_clear()
        lattice.latin_families.cache_clear()
    return regular(cap,price)


def layouts(cap):
    ws = models()
    s = rng(5419800,cap).bit_generator.random_raw(32)
    jobs = {j.name:j for j in cases(cap)}
    w = ws[0]
    callbacks = {}
    def store(name, fn):
        callbacks[name] = fn
    if cap in LADDER:
        k = LADDER.index(cap)
        g = jobs["rivals"].x
        empty = np.empty_like(g)
        def setup_rivals():
            rivals.geometry.cache_clear()
            return rivals.geometry(k)
        def generated():
            replace(jobs["rivals"],mode=13,x=empty).run(w,s)
            return empty
        np.testing.assert_array_equal(g,generated())
        store("rivals_layout",setup_rivals)
        store("layout_native_wrapper",generated)
        store("stagger_pack",lambda:make(g,cap,k))
        store("lattice_first",lambda:cold("first",cap))
        store("lattice_cdf_resident",lambda:cold("cached",cap))
        store("family_first",lambda:cold("first",cap,3000))
        store("lattice2_first",lambda:cold("first",2*cap))
        store("rivals_api",lambda:rivals.estimate(w,cap))
        if k<4:
            def compressed():
                strata.layout.cache_clear()
                return strata.layout(cap,"switch")
            def build_live():
                center.layout.cache_clear()
                return center.layout(cap//900000)
            store("switch_layout",compressed)
            store("switch_api",lambda:strata.estimate(w,cap))
            store("live_from_indices",build_live)
    else:
        n = cap//2160000
        def joint():
            data = ci.histories(n,"joint",rng(5412000,0,n))
            assert len(data[0]) == 240*(cap//2160000)
            return data
        x,idx,q = joint()
        def points():
            return eight_nodes(x,idx,q,rng(5412000,1,n))
        v,l,m = points()
        store("joint_layout",joint)
        store("joint_layout_marginal",lambda: ci.histories(n,"single",rng(5412000,0,n)))
        store("joint_layout_raw",lambda: ci.histories(n,"raw",rng(5412000,0,n)))
        store("joint32_pack",lambda:fast_grid(x,idx,q,cap))
        store("eight_nodes",points)
        store("eight_pack",lambda:share(v,l,m,idx))
        store("mixed_pack",lambda:mixed_nodes(v,l,m,idx))
        store("flat_pack",lambda:padded(v,l,m))
        store("shift_geometry",lambda:padded(*shifted(n,rng(5412000,2,n))))
        store("joint_api",lambda:refine.sweep(field.unpack(w,16,10),x,idx,ci.H,cap-24000-720*len(x)))
    nominal = audit.round_up(cap/2880)
    store("prelabel_alloc",lambda:audit.make_bank(nominal,w,s))
    for j in jobs.values():
        if j.mode in (0,2,6,7,9,12):
            path = TMP / f"blob-{j.name}.bin"
            a = j.x.tobytes()+(b"" if j.idx is None else j.idx.tobytes())
            path.write_bytes(a)
            assert a==path.read_bytes()
            store("raw_"+j.name,lambda path=path:path.read_bytes())
    # Preload any compiler and per-process libraries. First means geometry only.
    for f in callbacks.values(): f()
    return callbacks


def measure(quick=False):
    core,_ = audit.pin()
    g = rng(5419801)
    rows = []
    for cap in ([900000,2160000] if quick else g.permutation(LADDER+JOINT)):
        cap = int(cap)
        f = layouts(cap)
        for rep in range(2 if quick else 11):
            for name in g.permutation(list(f)):
                ns,out = measure_once(f[name])
                rows.append((cap,str(name),rep,ns))
                del out
        print(cap,"setup us", {name:round(float(np.median([ns for k,j,_,ns in rows if k==cap and j==name]))/1e3,2)
                                for name in f},flush=True)
    first = []
    for r in range(1 if quick else 3):
        for name in g.permutation(["switch","rivals","joint","fresh","bank","lattice"]):
            begin = time.perf_counter_ns()
            q = subprocess.check_output([sys.executable,str(D/"startup.py"),name],text=True)
            row = json.loads(q)
            first.append([*row,time.perf_counter_ns()-begin])
            print("full first ns mode imports data compile first total subprocess",first[-1],flush=True)
    if not quick:
        audit.write_raw(D/"setup.npz",times=np.array(rows,dtype=[("cap","i8"),("name","U32"),("rep","i4"),("ns","i8")]),
                        first=np.array(first,dtype=object).astype("U32"),core=core)


if __name__=="__main__":
    measure("--quick" in sys.argv)
