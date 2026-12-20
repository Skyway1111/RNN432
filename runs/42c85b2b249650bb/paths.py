"""Virtual and ordinary training with separate random streams."""
import hashlib
import resource
import sys
import time
from pathlib import Path

import numpy as np
from az import learner
from az.native import kernel, INT, F32

ROOT = Path(__file__).resolve().parent
TMP = ROOT/"tmp"
BASE = 5630000
AGES = (1024, 2048, 4096, 8192, 16384, 32768)
FULL = AGES[-1]
DEV = range(500, 524)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def stats():
    return "cpu=%.3f peakKiB=%i" % (time.process_time(), resource.getrusage(0).ru_maxrss)


def weights(ids):
    return np.stack([learner.initial(BASE+int(i))[0] for i in ids])


def variant(state, t, x, mode):
    fn = kernel(ROOT/"variants.cpp", "variant", (F32, INT, INT, INT, F32, INT),
                "-march=native", "-mprefer-vector-width=512", "-fno-math-errno",
                "-fno-strict-aliasing")
    assert x.shape[1]==10 and x.shape[2] in (128, 256, 512)
    assert state.shape==(3,432) and state.flags.writeable
    fn(state, t, len(x), x.shape[-1], x, mode)


def stream(k, ticks=FULL):
    """One balanced 128-grid. Continuous cycles over ordered pairs, independent scrambles."""
    from scipy.special import ndtri
    from scipy.stats import qmc
    n = ticks*128
    m = (n+89)//90
    pairs = np.argwhere(~np.eye(10, dtype=bool))
    offset = BASE+3000+1000*k
    np.random.default_rng(offset+100).shuffle(pairs)
    x = np.empty((m,90,10), np.float32)
    for j, (a,b) in enumerate(pairs):
        raw = qmc.Sobol(12, seed=offset+j).random_base2((m-1).bit_length())[:m]
        h = np.maximum(raw[:,10], 2**-31)**.1
        s = h*np.maximum(raw[:,11], 2**-31)**(1/9)
        u = raw[:,:10]*s[:,None]
        u[:,a], u[:,b] = h, s
        x[:,j] = ndtri(np.maximum(u, 2**-53))
    return x.reshape(-1,10)[:n].reshape(ticks,128,10).transpose(0,2,1).copy()


def grids(ticks=FULL):
    a,b = (stream(k,ticks) for k in (0,1))
    u = np.concatenate((a,b), axis=2)
    c = np.concatenate((u[0::2],u[1::2]), axis=2)
    return dict(A=a, B=b, U=u, C=c)


def virtual(w, grid, correct=False, persist=False):
    """Store weights only. A persistent early control branches at step 1024."""
    state = np.zeros((3,432), np.float32)
    state[0] = w
    stride = 2 if grid.shape[-1] == 512 else 1
    t = 0
    out = []
    for j, end in enumerate(AGES):
        if end > len(grid)*stride:
            break
        x = grid[t//stride:end//stride]
        if stride == 2:
            variant(state, t, x, 2)
        elif correct and j == 0:
            variant(state, t, x, 1)
            if persist:
                other = state.copy()
                keep = [other[0].copy()]
        else:
            learner.advance(state, t, x)
            if persist and j < 3:
                variant(other, t, x, 1)
                keep.append(other[0].copy())
        out.append(state[0].copy())
        t = end
    if persist:
        return np.stack(out), np.stack(keep)
    return np.stack(out)


def ordinary(i, rep, ticks=FULL):
    assert rep in (1,2)
    state = learner.initial(BASE+int(i))
    rng = np.random.default_rng(BASE+rep*1000+int(i))
    out = []
    for start in range(0,ticks,256):
        x = rng.standard_normal((256,10,1024),dtype=np.float32)
        learner.advance(state, start, x)
        if start+len(x) in AGES:
            out.append(state[0].copy())
    return np.stack(out)


def put(name, a):
    assert np.isfinite(a).all()
    np.save(TMP/(name+".npy"),a)
    print(name,a.shape,sha(a),stats())


def load(name):
    return np.load(TMP/(name+".npy"))


def truth(name, ids, rep, ticks=FULL):
    rows = []
    beg = time.process_time()
    for j,i in enumerate(ids):
        rows.append(ordinary(i,rep,ticks))
        if j==0 or (j+1)%8==0:
            print(name,rep,j+1,"per target CPU",(time.process_time()-beg)/(j+1),stats())
    put(name+str(rep),np.stack(rows))


def simulate(name, ids, ticks=FULL):
    w0 = weights(ids)
    put(name+"0",w0)
    beg = time.process_time()
    g = grids(ticks)
    print("grids",ticks,time.process_time()-beg,stats())
    for key, base in (("U","U"),("A","A"),("B","B"),("C","C"),("J","U"),("D","A"),("F","B")):
        beg = time.process_time()
        keep = key in "DF"
        out = []
        for j,w in enumerate(w0):
            out.append(virtual(w,g[base],key!=base,keep))
            if (j+1)%16==0:
                print(name,key,j+1,"per model CPU",(time.process_time()-beg)/(j+1),stats())
        print(key,"simulate CPU",time.process_time()-beg)
        if keep:
            out, extra = zip(*out)
            put(name+key+"p",np.stack(extra))
        put(name+key,np.stack(out))


if __name__ == "__main__":
    name, tag, first, n, end = sys.argv[1:]
    ids = range(int(first),int(first)+int(n))
    if tag == "sim":
        simulate(name,ids,int(end))
    else:
        truth(name,ids,int(tag),int(end))
