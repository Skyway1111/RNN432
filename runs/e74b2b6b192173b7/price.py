"""Read archived curves without PyTorch, a compiler or access to the ledger."""
import argparse
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
DEFAULTS = {"switch":"npz","rivals":"generated"}
RAW = {"switch":"rawswitch","rivals":"rawrivals"}


def read(name):
    path = D/name
    return np.load(path if path.is_file() else D/"raw"/name)


def build_cost(cap,name,layout):
    """Separate construction stages, median nanoseconds. The OS file cache is warm."""
    with read("setup.npz") as z:
        a = z["times"]
        a = a[a["cap"]==cap]
    stages = {"joint":["joint_layout"], "eight":["joint_layout","eight_nodes","eight_pack"],
              "flat8":["joint_layout","eight_nodes","flat_pack"], "shift":["shift_geometry"],
              "lattice":["lattice_first"], "lattice2":["lattice2_first"], "family":["family_first"],
              "stagger":["rivals_layout","stagger_pack"]}
    keys = ["raw_"+name] if layout=="raw" else stages[name]
    if not all(k in a["name"] for k in keys): raise KeyError(name)
    return sum(np.median(a["ns"][a["name"]==k]) for k in keys)


def curve(times, names, sizes, baseline):
    cols = [names.index(baseline+str(n)) for n in sizes]
    return np.maximum.accumulate(times[...,cols],axis=-1)


def invert(ns, t, sizes):
    """Linear interpolation, extending out-of-range ends by proportional throughput."""
    i = np.sum(t < np.asarray(ns)[...,None],-1)
    j = np.clip(i,1,len(sizes)-1)
    hi = np.take_along_axis(t,j[...,None],-1)[...,0]
    lo = np.take_along_axis(t,(j-1)[...,None],-1)[...,0]
    v = sizes[j-1]+(ns-lo)*(sizes[j]-sizes[j-1])/np.maximum(hi-lo,1e-12)
    return np.where(i==0,ns*sizes[0]/t[...,0],np.where(i==len(sizes),ns*sizes[-1]/t[...,-1],v))


class Prices:
    def __init__(self, cap, series="main"):
        self.cap = cap
        with read(f"{series}{cap}.npz") as z:
            self.core = int(z["core"])
            self.sizes,self.names,self.meta = z["sizes"],z["names"].tolist(),z["meta"]
            self.raw,self.control = z["t"],z["anchor"]
            self.load,self.peers = z["load"],z["peers"]
        self.by_model = np.median(self.raw[...,0],axis=1)
        self.times = np.median(self.by_model,axis=0)

    def at(self, name, times=None):
        return (self.times if times is None else times)[...,self.names.index(name)]

    def quote(self, name, arm="fresh", reuse=None, layout="public", times=None):
        a = self.times if times is None else times
        t = self.at(name,a)
        if reuse is not None:
            if reuse<1: raise ValueError("reuse must be positive")
            source = DEFAULTS if layout=="public" else RAW
            extra = self.at(source[name],a)-t if name in source else build_cost(self.cap,name,layout)
            t = t+extra/reuse
        return invert(t,curve(a,self.names,self.sizes,arm),self.sizes)

    def bounds(self, name, arm="fresh", reuse=None, layout="public"):
        vals = self.quote(name,arm,reuse,layout,self.by_model)
        return np.quantile(vals,[.1,.9])


def blocks(q):
    return 16*int(q//16),16*int(np.ceil(q/16))


def bank_envelope(pair):
    best,low,high,both = np.asarray(pair).T
    return (blocks(np.median(best))[1],blocks(low.min())[0],blocks(high.max())[1],
            blocks(np.median(both))[1],blocks(best.max())[1])


def report_one(cap,name,arm,reuse,layout):
    if arm=="strongest":
        if reuse is not None: raise ValueError("strongest is a resident-only challenge")
        pair = []
        for phase in range(2):
            with read(f"strong{phase}_{cap}.npz") as z:
                j = z["names"].tolist().index(name)
                t = np.median(z["t"][j],axis=1)
                med = np.median(t,axis=0)
                rows = z["rows"][j,1:]
                n = rows*med[0]/med[2:4]
                lo,hi = np.quantile((rows*t[:,0,None]/t[:,2:4]).max(1),[.1,.9])
                pair.append((n.max(),lo,hi,n.max()*np.fmin(med[0],med[4])/med[0]))
                floor,grant = blocks(n.max())
                print(f"CPU {int(z['core'])}   plain {n[0]:.1f}   sorted {n[1]:.1f}   floor {floor}   grant {grant}   p10..90 {lo:.1f}..{hi:.1f}")
        grant,lo,hi,both,larger = bank_envelope(pair)
        print(f"Combined grant {grant}   sensitivity {lo}..{hi}   both optimized {both}   larger grant {larger}")
        return
    for phase in ("main","repeat"):
        p = Prices(cap,phase)
        count = float(p.quote(name,arm,reuse,layout))
        flo,cei = blocks(count)
        lo,hi = p.bounds(name,arm,reuse,layout)
        inside = p.sizes[0]<=count<=p.sizes[-1]
        print(f"{phase} CPU {p.core}   matched {count:.1f} rows   floor {flo}   iid grant {cei}"
              f"   model p10..90 {lo:.1f}..{hi:.1f}"+("" if inside else "   extrapolated"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",help="e.g. switch, mass, rivals, stagger, lattice, family, joint, eight, shift")
    parser.add_argument("cap",type=int)
    parser.add_argument("--arm",choices=["fresh","bank","strongest"],default="fresh")
    parser.add_argument("--reuse",type=int,help="models sharing one layout, default resident")
    parser.add_argument("--layout",choices=["public","raw"],default="public")
    ns = parser.parse_args()
    try:
        report_one(ns.cap,ns.method,ns.arm,ns.reuse,ns.layout)
    except (ValueError,KeyError,FileNotFoundError) as err:
        parser.error(f"unavailable price for this method, cap and reuse setting ({err})")
