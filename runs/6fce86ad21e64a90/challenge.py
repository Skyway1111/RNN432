"""Independent suffix, later perturbations and a no-lookahead variance intervention."""
import argparse
import ctypes as ct
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiment import CHUNK, END, FLAGS, HERE, MOVES, PREFIX, STEP, build, digest, stack
from forecast import sides
from pack import load
from report import Bootstrap, line, summary


def pairs(f, g, seed, count):
    risk = np.flatnonzero(f["risk"][:,1] & g)[:count]
    spare = g & (abs(f["S"][:,1])==1) & ~f["risk"][:,1]
    pairs = []
    for i in risk:
        ix = np.flatnonzero(spare & (f["S"][:,1]==f["S"][i,1]))
        m = np.lexsort((seed[ix], abs(f["P"][ix,1]-f["P"][i,1])))[0]
        j = ix[m]
        pairs.append((i, j))
        spare[j] = False
    return np.asarray(pairs)


def kernel():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/"challenge.so"
        subprocess.run(["g++", *FLAGS.split(), HERE/"challenge.cpp", "-o", so], check=True)
        fn = ct.CDLL(str(so)).challenge
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_void_p]+[ct.c_int]*3+[a]*2+[np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),a]
    fn.restype = None
    return fn


def run(inputs, f, ix):
    fn = kernel()
    train = build()[0]
    def trial(i):
        k = f["k"][i,1]
        w = inputs["family"][i,1,0]
        s = np.repeat(w[None], 19, axis=0)
        for j, power in enumerate([-48, -40, -32]):
            s[1+4*j:5+4*j, 0, :2] += MOVES[:, [1-k, k]]*2.**power
        for j in [6+k, 8+k]:
            s[13:15, 0, j] += [STEP, -STEP]
        s[15:] = s[1:5]
        delta = s[1:,0]-w[0]
        d = s[13:15,0,8+k]-s[13:15,0,6+k]-(w[0,8+k]-w[0,6+k])
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(inputs["rng"][i])
        both = s[None].repeat(2,axis=0)
        stats = np.zeros((2,(END-PREFIX)//128,7))
        event = np.full((2,18,6),END+1,np.int32)
        for r, gen in enumerate([rng, np.random.default_rng(int(inputs["seed"][i])+4100000)]):
            for t in range(PREFIX,END,CHUNK):
                data = gen.standard_normal((CHUNK,2,1024))
                fn(train,t,CHUNK,int(k),data,both[r],event[r],stats[r,(t-PREFIX)//128:])
        assert np.isfinite(both).all()
        return dict(final=both[:,:,0],event=event,initial=delta,contrast=d,scalar=stats)

    with ThreadPoolExecutor(2) as pool:
        result = stack(list(pool.map(trial, ix.ravel())))
    return dict(indices=ix, **result)


def report(z, ref):
    ix = z["indices"]
    n = len(ix)
    y = sides(z["final"])
    event = z["event"]
    np.testing.assert_array_equal(z["final"][:,0,0],ref["final"][ix.ravel(),1,0])
    print("\nSupplement D late perturbations. Pairs",n,"nominal ULP-scale 2^-48",STEP)
    print("Same S sign off-band closest P. Median |P difference|",np.median(abs(np.diff(ref["P"][ix,1],axis=1))))
    print("Baseline bitwise unchanged",2*n,"initial max |actual shifts| / ideal by condition p10/50/90")
    for begin, limit, scale in [(0,4,STEP), (4,8,2.**-40), (8,12,2.**-32), (12,14,STEP)]:
        a = abs(z["initial"][:,begin:limit]).max(2)/scale
        print(begin,limit,summary(a.ravel()),"not exactly one", (a!=1.).sum())
    np.testing.assert_array_equal(z["initial"][:,12:14,6:8],z["initial"][:,12:14,8:])
    print("Common readout shifts, initial d changed",np.count_nonzero(z["contrast"]),"/",z["contrast"].size)
    print("Baseline support changed across suffixes, risk and off-band", (y[:,0,0]!=y[:,1,0]).reshape(n,2).sum(0))
    b = Bootstrap(n)
    for stream in range(2):
        print("Suffix",["original", "independent"][stream], "group any W by 14080/end, A, large, sign, Y and first W p10/50/90 (miss=16385)")
        a = z["scalar"][:,stream]
        trace = np.abs(a[...,0]+a[...,3])
        det = a[...,4]
        assert np.all((det>0) & (det<1))
        disc = trace*trace-4*det
        rho = np.where(disc<0,np.sqrt(det),(trace+np.sqrt(np.maximum(disc,0)))/2)
        bad = a[...,5].min(1)
        ends = np.arange(PREFIX+128,END+1,128)
        stable = (a[...,5]>END) & (rho>1)
        first = np.where(stable,ends,END+1).min(1)
        W = event[:,stream,:4,0].min(1)
        reached = W<=14080
        print("Per seed W by 14080, before any unstable factor, expanding stable block before W, both",
              reached.sum(),(reached & (W<bad)).sum(),(reached & (first<W)).sum(),
              (reached & (W<bad) & (first<W)).sum())
        print("Before W, fraction among individual W paths of same start")
        path = event[:,stream,:4,0]
        for tag,mask in [("before any unstable factor",path<bad[:,None]),("after stable expansion",first[:,None]<path)]:
            keep = path<=14080
            line("W path "+tag,b.ratio((mask & keep).reshape(n,-1).sum(1),keep.reshape(n,-1).sum(1)))
        print("Per 128-step block, count stable expanding, all expanding, p10/50/90 and max radius among stable expanding")
        print(stable.sum(),(rho>1).sum(),summary(rho[stable]),rho[stable].max(initial=0))
        results = {}
        for label,j,l in [("-48",0,4),("-40",4,8),("-32",8,12),("common",12,14),("analytic",14,18)]:
            times = event[:,stream,j:l,:4].min(1).reshape(n,2,4)
            flips = (y[:,stream,j+1:l+1]!=y[:,stream,:1]).any(1).reshape(n,2)
            results[label] = (times[:,:,0],flips)
            for m in range(2):
                print(label,["risk","off-band"][m], (times[:,m,0]<=14080).sum(),
                      *(times[:,m]<=END).sum(0), flips[:,m].sum(),summary(times[:,m,0]))
            if label=="-48":
                before = y[:,stream,:1]
                now = y[:,stream,1:5]
                print("Y by +j,-j,+k,-k", (before!=now).sum(0),
                      "opposite perturbations disagree j,k", (now[:,::2]!=now[:,1::2]).sum(0))
            if label=="common":
                same = z["contrast"]==0
                print("common edits with initial d unchanged: # edits, W, Y",same.sum(),
                      ((event[:,stream,j:l,0]<=END)&same).sum(),
                      ((y[:,stream,j+1:l+1]!=y[:,stream,:1]) & same).sum())
        for label, (t,y0) in results.items():
            line(label+" Y risk minus matched",b.mean(y0[:,0].astype(float)-y0[:,1], np.ones(n,bool)))
        for cutoff in [14080, END]:
            wt = (results["-48"][0]<=cutoff).astype(float)-(results["analytic"][0]<=cutoff)
            line(f"{cutoff} W native minus analytic", b.mean(wt.mean(1),np.ones(n,bool)))
    print("Challenge SHA256",digest(*z.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("begin",type=int)
    p.add_argument("stop",type=int)
    args = p.parse_args()
    z = load(args.root)
    f = dict(np.load(args.root/"frozen.npz"))
    g = z["weak"][:,0]!=z["weak"][:,1]
    ix = pairs(f,g,z["seed"],args.stop)[args.begin:]
    result = run(z,f,ix)
    np.savez_compressed(args.output,**result)
    print("Challenge N",len(ix),digest(*result.values()))
