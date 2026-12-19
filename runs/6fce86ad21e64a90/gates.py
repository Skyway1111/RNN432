"""Exploratory post-score intervention separating initial gain from later gate shocks."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from experiment import CHUNK, END, FLAGS, HERE, PREFIX, build, digest, stack
from forecast import sides
from pack import load
from report import Bootstrap, line, summary


def kernel():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/"gates.so"
        subprocess.run(["g++",*FLAGS.split(),HERE/"gates.cpp","-o",so],check=True)
        lib = ct.CDLL(str(so))
    real = np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    lib.gate_delta.argtypes = [real]*4
    lib.gates.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,real,real,ints,ints,ints]
    lib.gates.restype = None
    return build()[0],lib


def check(lib):
    rng = np.random.default_rng(943075)
    errs = []
    for i in range(8):
        x = rng.standard_normal((2,1024))
        a,w = rng.standard_normal((2,10))
        u,v = torch.from_numpy(x)
        def last(p):
            y = torch.relu(u[:,None]*p[:2])
            return y @ p[2:6].reshape(2,2).T+v[:,None]*p[:2]
        p = torch.tensor(w,requires_grad=True)
        ref = (last(torch.from_numpy(a))>0).double()
        def grad(mask):
            z = last(p)
            h = torch.relu(z)
            if mask:
                h = h.detach()+(z-z.detach())*ref
            loss = torch.nn.functional.cross_entropy(h @ p[6:].reshape(2,2).T,(v<u).long())
            return torch.autograd.grad(loss,p)[0].numpy()
        g = np.zeros(10)
        count = lib.gate_delta(a,w,x,g)
        assert count==torch.any((last(p)>0)!=ref,1).sum().item()
        errs.append(abs(g-(grad(True)-grad(False))).max())
    print("gate-only correction vs explicit VJP", max(errs))
    assert max(errs)<1e-12


def run(root, ref, ix):
    torch.set_num_threads(1)
    train,lib = kernel()
    check(lib)
    z = load(root)
    def one(i):
        rng = np.random.default_rng(0)
        rng.bit_generator.state = json.loads(z["rng"][i])
        f = z["family"][i,1]
        states = np.concatenate([f,np.tile(f[1:],(3,1,1))])
        event = np.full((4,4,6), END+1,np.int32)
        counts = np.zeros((4,4),np.int32)
        native = ref["event"][i,1,0]
        first = np.ascontiguousarray(native[:,4])
        for t in range(PREFIX,END,CHUNK):
            x = rng.standard_normal((CHUNK,2,1024))
            lib.gates(train,t,CHUNK,x,states,first,event,counts)
        assert np.isfinite(states).all()
        np.testing.assert_array_equal(states[:5,0],ref["final"][i,1,:5])
        np.testing.assert_array_equal(event[0,:,:4],native[:,:4])
        start = first < np.minimum(native[:,2],native[:,3])
        assert np.all(event[1:,start,4]==first[start])
        assert np.all(counts[1:,~start]==0)
        assert np.all(event[:,:,0]==native[:,0])
        event[0,:,4] = first
        return dict(event=event,counts=counts,final=states[:,0])
    with ThreadPoolExecutor(2) as pool:
        result = stack(list(pool.map(one,ix)))
    return dict(index=ix,**result)


def report(z):
    e = z["event"]
    t = np.min(e[:,:,:,2:4],axis=-1)
    first = e[:,0,:,4]
    labels = sides(z["final"])
    change = (labels[:,1:]!=labels[:,:1]).reshape(t.shape)
    use = (first<t[:,0]) & (first<=END-128)
    elapsed = t-first[:,None]
    within = elapsed<=128
    b = Bootstrap(len(t))
    print("\nPost hoc gate VJP control, N",len(t),"native outputs bitwise, W unchanged on all edits")
    print("T=.01 input gap or sign discrepancy. First mismatch before T, with 128 updates left:",use.sum())
    print("arm, T by +128 among eligible, lag p10/50/90 (miss=16385), T by end,",
          "Y edits, starts any Y, all Y starts unconditional")
    for i, name in enumerate(["natural","lock","first","opposite"]):
        print(name, (within[:,i]&use).sum(),summary(elapsed[:,i][use]),((t[:,i]<=END)&use).sum(),
              (change[:,i]&use).sum(),(change[:,i]&use).any(1).sum(),change[:,i].any(1).sum())
        if i!=1:
            d = (within[:,i].astype(float)-within[:,1])*use
            line(name+" minus lock fraction T by +128", b.ratio(d.sum(1),use.sum(1)))
    print("Changed samples until T, lock, first, opposite p10/50/90",
          *(summary(z["counts"][:,i][use]) for i in range(1,4)))
    print("Gate intervention SHA256",digest(*z.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("start",type=int)
    p.add_argument("stop",type=int)
    p.add_argument("--archives",type=Path,default=HERE)
    args = p.parse_args()
    ref = dict(np.load(args.archives/"evidence.npz"))
    with np.load(args.archives/"challenge.npz") as a:
        ix = a["indices"][args.start:args.stop,0]
    data = run(args.root,ref,ix)
    np.savez_compressed(args.output,**data)
    print("Gate control CPU pilot/rerun",len(ix),digest(*data.values()))
