"""Same-cost ablations and sensitivity to an independent quadrature design."""
import sys
import time
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from behavior import forward, get, labels, panel
from design import batches, run
from paths import BASE, H, IDX, TMP, ROOT, budget, sha
from weights import load

TAGS = ("sobol","pair-iid","runner","redraw")


def sobol(n, dim, key):
    return qmc.Sobol(dim, seed=key).random_base2((n-1).bit_length())[:n]


def design(tag, n):
    if tag == "sobol":
        return ndtri(sobol(n, 10, BASE+5000).clip(2**-53)).astype("f4")
    runner = tag == "runner"
    rng = np.random.default_rng(BASE+4100)
    pairs = np.transpose(np.where(~np.eye(10,dtype=bool)))
    rng.shuffle(pairs)
    groups = 10 if runner else 90
    m = (n+groups-1)//groups
    x = np.empty((m, groups, 10), dtype="f4")
    row = np.arange(m)
    for k in range(groups):
        if runner:
            u = sobol(m, 13, BASE+5200+k)
            b = k
            a = (u[:,12]*9).astype(int)
            a += a>=b
        else:
            a,b = pairs[k]
            u = (sobol(m,12,BASE+4000+k) if tag=="redraw" else
                 np.random.default_rng(BASE+5100+k).random((m,12)))
        top = u[:,10].clip(2**-31)**.1
        second = top*u[:,11].clip(2**-31)**(1/9)
        v = u[:,:10]*second[:,None]
        v[row,a], v[row,b] = top, second
        x[:,k] = ndtri(v.clip(2**-53))
    return x.reshape(-1,10)[:n]


def check():
    w0 = load("test",0)[0]
    for tag in TAGS:
        x = design(tag,512*256)
        assert np.isfinite(x).all()
        top = x[:90].argsort(1)[:,-2:]
        if tag=="runner":
            assert len(np.unique(top[:10,0]))==10
        elif tag!="sobol":
            assert len(np.unique(top,axis=0))==90
        p = run(w0,batches("U",x,512),"U")
        assert np.isfinite(p).all()
    print("alternative 512-step smoke and conditional label checks pass", budget())


def generate():
    w0 = load("test",0)
    for tag in TAGS:
        t = time.process_time()
        full = tag in ("runner","redraw")
        end = H if full else 4096
        grid = batches("U",design(tag,end*256),end)
        print(tag, "grid CPU",time.process_time()-t, budget())
        t = time.process_time()
        short, late = [], []
        for i, w in enumerate(w0):
            extra = full and i<16
            p = run(w, grid if extra else grid[:8], "U")
            short.append(p[IDX[:3],0])
            if extra:
                late.append(p[-1,0])
        z = np.array(short)
        l = np.array(late)
        assert np.isfinite(z).all() and np.isfinite(l).all()
        np.savez(TMP/f"alt-{tag}.npz", short=z, late=l)
        print(tag, "virtual paths", sha(z),sha(l), "CPU",time.process_time()-t,budget())
        del grid


def score():
    x = panel("eval")
    y = labels(x)
    w0 = load("test",0)
    out = {}
    for tag in (*TAGS,"U","Q"):
        if tag in TAGS:
            data = np.load(TMP/f"alt-{tag}.npz")
            early, late = data["short"], data["late"]
        else:
            z = load("test",tag)
            early, late = z[:, IDX[:3],0], z[:16,-1,0]
        for j in (0,2,5):
            if j==5 and not len(late):
                continue
            w = late if j==5 else early[:,j]
            n = len(w)
            ch = np.stack([forward(f,x).astype("f4").argmax(1) for f in w])
            a = []
            for k in (1,2):
                target = load("test",k)
                m = target[:n,IDX[j],0]
                g = get("test"+str(k),"eval")[:n,j].argmax(-1)
                wrong = g!=y
                same = ch==g
                q = [np.square(w.astype(float)-m).sum(1),same.mean(1),(same&wrong).sum(1)/wrong.sum(1)]
                if j!=5:
                    prev = early[:,j-1] if j else w0
                    actual = target[:n,IDX[j-1],0] if j else w0
                    q.append(.5+.5*np.sign((w-prev)*(m-actual)).mean(1))
                a.append(np.stack(q,-1))
            out[f"{tag}-{j}"] = np.mean(a,0)
    np.savez_compressed(ROOT/"alternatives.npz", **out)
    ref = np.load(ROOT/"metrics.npz")
    for tag in ("U","Q"):
        for j in (0,2):
            np.testing.assert_allclose(out[f"{tag}-{j}"][:,0],ref["sse-"+tag+"r"][:,j,0])
            np.testing.assert_array_equal(out[f"{tag}-{j}"][:,1],ref["same-"+tag][:,j])
    print("Ablation reference matches", budget())


if __name__ == "__main__":
    {"check":check,"generate":generate,"score":score}[sys.argv[1]]()
