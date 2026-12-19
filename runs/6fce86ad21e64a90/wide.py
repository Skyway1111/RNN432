"""Lift real states to longer precision. New constants, reductions, and transcendental math."""
import argparse
import ctypes as ct
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiment import CHUNK, END, HERE, PREFIX, digest, prefix, row, stack
from experiments.tiny_forecast import score
from az import tiny
from pack import load
from report import summary

R = np.longdouble


def build():
    assert np.finfo(R).nmant+1>53 and R(1)+R(2)**-60 != R(1)
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/"wide.so"
        subprocess.run(["g++","-O3","-march=native","-ffp-contract=off","-fPIC","-shared",HERE/"wide.cpp","-o",so],check=True)
        fn = ct.CDLL(str(so)).wide
    fn.argtypes = [ct.c_int]*3+[np.ctypeslib.ndpointer(t,flags="C_CONTIGUOUS") for t in (np.float64,R,np.int32)]
    fn.restype = None
    return fn


def oracle(state, data):
    """One step for independent axes on one array."""
    x,y = data.astype(R)
    w, m, v = state
    a,r,o = tiny.unpack(w)
    d = o[1]-o[0]
    h = np.maximum(x[:,None]*a,0)
    z = np.maximum(h@r.T+y[:,None]*a,0)
    s = np.where(x>y,-1,1)
    slope = s/(1+np.exp(-s*(z@d)))
    b = slope[:,None]*(z>0)*d
    da = y@b + x@((b@r)*(h>0))
    dr = b.T@h
    do = slope@z
    g = np.r_[da,dr.ravel(),-do,do]/1024
    m1 = R(".9")*m+R(".1")*g
    v1 = R(".999")*v+R(".001")*g*g
    lr = R(".04")/np.sqrt(R(2))*R(".5")*R(".01")**(R(1)/64)
    w1 = (1-lr*R(".001"))*w-lr*m1/(np.sqrt(v1/(1-R(".999")**8193))+R("1e-8"))
    return np.stack([w1,m1,v1])


def trial(fn, p, test=False):
    base = p["family"][1,0]
    k = int(abs(base[0,:2]).argmax())
    j = 1-k
    states = base.astype(R)[None].repeat(6,0)
    delta = np.array([0,2.**-48,-2.**-48,2.**-60,-2.**-60,2.**-48],R)
    states[:,0,j] += delta
    np.testing.assert_array_equal(states[:,0,j]-states[0,0,j],delta)
    assert np.all(states[3:5,0,j].astype(float)==float(states[0,0,j]))
    event = np.full((6,5),END+1,np.int32)
    rng = np.random.default_rng(0)
    rng.bit_generator.state = json.loads(str(p["rng"]))
    for t in range(PREFIX,END,CHUNK):
        x = rng.standard_normal((CHUNK,2,1024))
        if test and t==PREFIX:
            s = states.copy()
            truth = oracle(s[0],x[0])
            fn(t,1,k,x,s,event.copy())
            err = abs(truth-s[0]).max()
            np.testing.assert_allclose(s[0],truth,atol=2e-17,rtol=1e-18)
            print("extended precision first step vs independent NumPy, max absolute",err)
        fn(t,CHUNK,k,x,states,event)
    assert np.isfinite(states).all() and np.all(event[0]==END+1)
    w = states[:,0]
    serial = np.char.encode(np.vectorize(lambda a: np.format_float_scientific(a,unique=True),otypes=[str])(w),"ascii")
    np.testing.assert_array_equal(serial.astype(R),w)
    return dict(event=event,final=serial)


def classify(row):
    exact = [Fraction(*x.as_integer_ratio()) for x in row]
    return score(np.array(exact,dtype=object))[0]


def report(z, extra):
    ids = z["index"]
    w = z["final"].astype(R)
    y = np.apply_along_axis(classify,2,w)
    before = extra["indices"][:len(ids),0]
    np.testing.assert_array_equal(ids,before)
    old = extra["event"][:2*len(ids):2,0,:2,0]
    y64 = np.array([score(x)[0] for x in extra["final"][:2*len(ids):2,0,0]])
    print("\nExtended precision, significand bits",np.finfo(R).nmant+1,"N",len(ids),
          "same anchor unperturbed support differs vs FP64",(y[:,0]!=y64).sum())
    print("Fully represented in extended precision, both ±2^-60 round back to original in FP64 checked.")
    print("Per arm, W by 14080 and end, A, large, sign, W strictly before gate, Y, first W p10/50/90 (miss 16385)")
    for i, name in enumerate(["+48","-48","+60","-60","+48 analytic"],1):
        e = z["event"][:,i]
        print(name,(e[:,0]<=14080).sum(),*(e[:,:4]<=END).sum(0),(e[:,0]<e[:,4]).sum(),
              (y[:,i]!=y[:,0]).sum(),summary(e[:,0]))
    W = z["event"][:,1:,0]
    print("Seeds reaching W for ±2^-48 and ±2^-60, smaller reaches later among those reaching both")
    a, b = W[:,:2].min(1), W[:,2:4].min(1)
    both = (a<=END)&(b<=END)
    print((a<=END).sum(),(b<=END).sum(),(both & (b>a)).sum(),both.sum(), summary((b-a)[both]))
    print("First W time difference ±2^-48 extended vs FP64",summary(a-old.min(1)))
    print("Extended SHA256",digest(*z.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("count",type=int)
    p.add_argument("--pilot",action="store_true")
    args = p.parse_args()
    fn = build()
    if args.pilot:
        data = prefix(943075,tiny.initial(943075))
        result = trial(fn,data,True)
        print("Dev 943075",result["event"],np.apply_along_axis(classify,1,result["final"].astype(R)))
    else:
        z = load(args.source)
        with np.load(args.source/"frozen.npz") as f:
            ix = np.flatnonzero(f["risk"][:,1] & (z["weak"][:,0]!=z["weak"][:,1]))[:args.count]
        with ThreadPoolExecutor(2) as pool:
            result = dict(index=ix,**stack(list(pool.map(lambda i:trial(fn,row(z,i)),ix))))
        np.savez_compressed(args.output,**result)
        print("Extended N",len(ix),digest(*result.values()))
