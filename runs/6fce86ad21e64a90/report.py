"""Paired statistics. Recomputable directly from evidence.npz with NumPy."""
import argparse
from pathlib import Path

import numpy as np

END = 16384
LAB = "native sync-k sync-j plus minus length mean shift half".split()
LIN = "native mean shift mean-j fixed-den half".split()


def summary(v):
    if not len(v):
        return "-"
    return "/".join(f"{x:.6g}" for x in np.quantile(v, [.1, .5, .9]))


class Bootstrap:
    """Use identical seed multiplicities for all estimands, preserving all edits together."""
    def __init__(self, n, reps=10000):
        rng = np.random.default_rng(997000)
        self.weight = np.empty((reps, n))
        for i in range(0, reps, 100):
            size = len(self.weight[i:i+100])
            ix = rng.integers(n, size=(size, n))+np.arange(size)[:, None]*n
            self.weight[i:i+size] = np.bincount(ix.ravel(), minlength=size*n).reshape(size, n)

    def ratio(self, num, den):
        num, den = np.asarray(num, float), np.asarray(den, float)
        mask = den > 0
        if not mask.any():
            return np.nan, np.full(len(self.weight), np.nan)
        obs = self.weight @ np.column_stack([num, den])
        value = np.divide(obs[:, 0], obs[:, 1], out=np.full(len(obs), np.nan), where=obs[:, 1]>0)
        return num.sum()/den.sum(), value

    def mean(self, a, keep):
        return self.ratio(a*keep, keep)

    def median(self, x, keep):
        rows = np.nonzero(keep)[0]
        arr = x[keep]
        if not len(arr):
            return np.nan, np.full(len(self.weight), np.nan)
        order = arr.argsort()
        a, rows = arr[order], rows[order]
        values = []
        for i in range(0, len(self.weight), 128):
            cs = np.cumsum(self.weight[i:i+128, rows], axis=1)
            m = cs[:, -1:]
            lo = np.argmax(2*cs >= m, axis=1)
            hi = np.argmax(2*cs > m, axis=1)
            values.extend(np.where(m[:, 0]>0, (a[lo]+a[hi])/2., np.nan))
        return np.median(arr), np.array(values)


def line(name, first, second=(0., 0.)):
    estimate = first[0]-second[0]
    sim = first[1]-second[1]
    valid = sim[np.isfinite(sim)]
    if len(valid):
        lo, hi = np.quantile(valid, [.025, .975])
        print(f"{name:46} {estimate: .6f} [{lo: .6f},{hi: .6f}] valid={len(valid)}")
    else:
        print(name, "empty")


def support(labels):
    reference = np.repeat(labels[:, :, 0, None], len(LAB), -1)
    reference[:, :, -1] = labels[:, :, 33]
    y = np.concatenate([labels[:, :, 1:33], labels[:, :, 34:]], -1)
    arm = y.reshape(*reference.shape, 4)
    return reference, arm, (arm != reference[..., None]) & (arm!=-9)


def by_risk(b, z, G, y, w):
    S = abs(z["S"]) == 1
    for i, name in enumerate(["U", "D"]):
        I, R = abs(z["weak"][:, i])==1, abs(z["radial"][:, i])==1
        A, C, P = [z[k][:, i] for k in ("A","C","P")]
        risk, read = z["risk"][:, i], z["read"][:, i]
        s = S[:, i]
        n = int((risk & G).sum())
        def first(v, mask):
            ix = np.flatnonzero(G & mask)
            ans = np.zeros(len(v), bool)
            ans[ix[np.argsort(v[ix], kind="stable")[:n]]] = True
            return ans
        small, high = first(A, s), first(-P, s)
        print("\n", name, "G groups: N, W, Y, Y rate, W rate")
        for tag, keep in [
                ("teacher one", I), ("teacher both", ~I), ("radial one", R), ("radial both", ~R),
                ("S", s), ("not S", ~s), ("S low A", s & (A<=.06)), ("S mid A", risk),
                ("S high A", s & (A>=.55)), ("read band", read), ("lowest A on S", small),
                ("highest P on S", high), ("C>=100", C>=100), ("P>.25", P>.25)]:
            t = keep & G
            print(f"{tag:19}", t.sum(), w[t, i].sum(), y[t, i].sum(),
                  *(f"{v[t,i].mean():.5f}" if t.any() else "-" for v in [y,w]))
        if i==1:
            for lab, group in [("teacher", I), ("radial", R)]:
                line(lab+" one minus both Y", b.mean(y[:,i],G & group), b.mean(y[:,i],G & ~group))
            line("S predicting W precision", b.mean(w[:,i], G & s))
            line("S predicting W sensitivity", b.mean(s, G & w[:,i]))
            hit = b.mean(y[:, i], G & risk)
            line("mid A on S Y", hit)
            line("mid A Y minus teacher-one mean", hit, b.mean(y[:, i], G & I))
            line("mid A Y minus lowest A", hit, b.mean(y[:, i], G & small))
            line("mid A Y minus highest P", hit, b.mean(y[:, i], G & high))
            line("mid A on S Y recall", b.mean(risk, G & y[:,i]))
    print("Descriptive stratification on post-treatment state. No causal mediation claim.")
    print("U,D by S and intermediate A, N / W / Y")
    for label, mix in [("bilateral or tie", ~S), ("S outside band", S & ~z["risk"]), ("S mid A", z["risk"])]:
        cols = G[:, None] & mix
        print(label, cols.sum(0), (w & cols).sum(0), (y & cols).sum(0))
    print("Both U and D S, only D S, only U S, neither. N and W/U,D then Y/U,D")
    for g in [S[:,0] & S[:,1], ~S[:,0] & S[:,1], S[:,0] & ~S[:,1], ~S[:,0] & ~S[:,1]]:
        print((G & g).sum(), w[G & g].sum(0), y[G & g].sum(0))


def chronology(b, z, G, I, raw):
    w, a, large, sign, gate, coord = np.moveaxis(z["event"][:,1,0], -1, 0)
    initial = np.minimum(sign,gate)
    t = np.repeat(z["tangent"][:,1,0,:,0], 2, axis=1)
    print("\nG D individual edit paths. Events W A large sign final-mask, W or A strictly before any mask")
    for tag, keep in [("all", np.broadcast_to(G[:,None],w.shape)), ("W", G[:,None] & (w<=END)),
                      ("Y", G[:,None] & I), ("W without Y", G[:,None] & (w<=END) & ~I)]:
        print(tag, int(keep.sum()), *((keep & (x<=END)).sum() for x in [w,a,large,sign,gate]),
              (keep & (w<initial)).sum(), (keep & (a<initial)).sum())
        print("  timed conditional p10/50/90 W A large sign gate",
              *(summary(x[keep & (x<=END)]) for x in [w,a,large,sign,gate]))
        print("  first W coordinate Wi0 Wi1 R00 R01 R10 R11 O00 O01 O10 O11",
              np.bincount(coord[keep & (w<=END)], minlength=10))
        print("  tangent vs physical W, both reach, only tangent, only real, neither",
              *((keep & (t<=END if q else t>END) & (w<=END if r else w>END)).sum()
                for q,r in [(1,1),(1,0),(0,1),(0,0)]))
    keep = G[:,None] & I
    for name, event in [("W strictly before batch mismatch", w<initial), ("A strictly before batch mismatch", a<initial),
                        ("W already reached on first mismatch state", (w<=END) & (w<=initial)),
                        ("W before first different input sign", w<sign), ("tangent reaches W", t<=END),
                        ("gate before large",gate<large)]:
        line("Y "+name, b.ratio((event & keep).sum(1),keep.sum(1)))
    line("Y tangent W median abs time error", b.median(abs(w-t),keep))
    if keep.any():
        print("Y minimum lead over first mask difference W,A", (initial-w)[keep].min(),(initial-a)[keep].min())
    print("Y count by +0,−0,+1,−1", keep.sum(0), "changed with both signs per coordinate",
          (keep[:, ::2] & keep[:,1::2]).sum(0))
    print("Y support transitions, reference→perturbed",
          np.unique(np.column_stack([np.broadcast_to(raw[:,:,0,None][:,1], I.shape)[keep],
                                     raw[:,1,1:5][keep]]), axis=0, return_counts=True))
    when = w.min(1)
    ok = G & (abs(z["S"][:,1])==1) & (when<=END)
    print("Pre-suffix timing among G D S reaching W", ok.sum())
    for name, estimate in [("P extrapolation",z["when"][:,1]),("constant",np.full(len(G),12711)),
                           ("conditional tangent",t.min(1))]:
        line(name+" median W abs timing error", b.median(abs(when-estimate),ok))
        print("  signed predicted minus observed p10/50/90", summary((estimate-when)[ok]))
    print("Median peak log10 |Δw| over 512-step windows, actual vs tangent on Y-changing paths")
    stats = z["stats"][:,1]
    for j in range(13,stats.shape[1]):
        x = stats[:,j]
        pred = np.repeat(x[:,16:18], 2, axis=1)
        before = keep & (initial > 1536+(j+1)*512)
        if before.any():
            p50 = lambda v: float(np.median(np.log10(np.maximum(v[before],1e-300))))
            print(1536+(j+1)*512, before.sum(), f"{p50(x[:,12:16]):.3f} {p50(pred):.3f}")


def controls(b,z,G,changed):
    selected = z["controlled"]
    for i, name in [(1,"D"), (0,"U")]:
        S = abs(z["S"][:,i])==1
        ev = z["event"][:,i].min(2)
        y = changed[:,i].any(-1)
        f = z["tangent"][:,i].min(2)
        for label, subset in [("G S",G&S), ("G other",G&~S), ("non-G",~G)]:
            g = selected & subset
            print("\n",name,label,"paired real controls N",g.sum())
            print("arm W by 12288 13312 14080 15360 16384 A large sign Y; W times p10/50/90 with misses 16385")
            for j, tag in enumerate(LAB):
                a = ev[g,j]
                print(f"{tag:10}", *((a[:,0]<=t).sum() for t in [12288,13312,14080,15360,END]),
                      *((a[:,r]<=END).sum() for r in range(1,4)), y[g,j].sum(), summary(a[:,0]))
            if i==0 or label!="G S":
                continue
            native, K, J, plus, minus, length, mean, shift, half = (ev[:,:,0]<=END).T.astype(float)
            line("W under sync K", b.mean(K,g))
            for label2, value in [("native",native), ("sync J",J), ("± sham mean",(plus+minus)/2),
                                  ("length",length)]:
                line("W "+label2+" minus sync K",b.mean(value-K,g))
            line("W native minus mean", b.mean(native-mean,g))
            line("W shift minus mean", b.mean(shift-mean,g))
            line("W native minus actual half-rate", b.mean(native-half,g))
            for j in [1,2,5,6,7,8]:
                line("Y native minus "+LAB[j], b.mean(y[:,0].astype(float)-y[:,j], g))
                line("W by 14080 native minus "+LAB[j], b.mean((ev[:,0,0]<=14080).astype(float)-(ev[:,j,0]<=14080),g))
            print("Native W removed vs induced; native Y removed vs induced")
            for j, tag in enumerate(LAB):
                x = ev[g,j,0]<=END
                v = y[g,j]
                ref = native[g]>0
                print(tag,(ref & ~x).sum(),(~ref & x).sum(),(y[g,0] & ~v).sum(),(~y[g,0] & v).sum())
            print("Real edits Y counts by arm, matched trajectories with W then Y, Y without W")
            for j, tag in enumerate(LAB):
                c = changed[g,i,j]
                reached = z["event"][g,i,j,:,0]<=END
                print(tag,c.sum(), (c & reached).sum(), (c & ~reached).sum())
        g = G & S
        print("All",name,"G S tangent W by 12288 13312 14080 15360 16384, A, W-time p10/50/90 N",g.sum())
        for j, tag in enumerate(LIN):
            print(f"{tag:10}", *((f[g,j,0]<=t).sum() for t in [12288,13312,14080,15360,END]),
                  (f[g,j,1]<=END).sum(), summary(f[g,j,0]))
        if i==1:
            for j in [0,2,3,4,5]:
                line("W tangent "+LIN[j]+" minus mean",
                     b.mean((f[:,j,0]<=END).astype(float)-(f[:,1,0]<=END),g))


def curvature(b, z, G, w):
    K = z["stats"][:,:,13:]
    for i,name,group in [(1,"D S",G & (abs(z["S"][:,1])==1)),
                         (1,"D risk",G & z["risk"][:,1]),
                         (1,"D other",G & (abs(z["S"][:,1])!=1)),
                         (0,"U S",G & (abs(z["S"][:,0])==1))]:
        st = K[:,i]
        c = st[...,7]
        variance = np.maximum(0.,st[...,8]-c*c)
        threshold = c*(3.8-c)/19
        ratio = variance/np.where(threshold>0,threshold,np.nan)
        hpred = st[...,0]/(16*np.sqrt(np.pi))
        spred = st[...,10]/(64*np.sqrt(np.pi))
        theory = st[...,9]*st[...,11]/8192
        print("\nScalar response",name,group.sum(),"until t=16384")
        print("window-end; medians for C mean(H) H/predicted raw2/predicted active-near empty fraction-h-near",
              "mean(c) Var(c) ratio P growth growth-smoothed; counts growth>0 W")
        for j in range(st.shape[1]):
            t = 8192+512*(j+1)
            a = st[group,j]
            table = [a[:,0],a[:,1],a[:,1]/hpred[group,j],a[:,3]/spred[group,j],
                     a[:,4],a[:,5],a[:,6]/np.maximum(a[:,1],1e-20),a[:,7],variance[group,j],ratio[group,j],
                     theory[group,j],a[:,18],a[:,19]]
            print(t," ".join(f"{np.nanmedian(x):.5g}" for x in table), (a[:,18]>0).sum(), (w[group,i]<=t).sum())
        if name=="D S":
            print("G D S first crossings, miss=16385, p10/50/90, hit count, median lead among mutual hits")
            ok = w[:,i]<=END
            for key, truth in [("growth>0",st[...,18]>0), ("ratio>1",ratio>1), ("ratio>2",ratio>2),
                               ("P>2",theory>2), ("mean-c>3.8",c>3.8)]:
                t = np.where(truth.any(1),8192+(1+np.argmax(truth,axis=1))*512,END+1)
                hit = group & ok & (t<=END)
                print(key, summary(t[group]), (group & (t<=END)).sum(), hit.sum(), summary((w[:,i]-t)[hit]))
            print("Window mean-c above 3.8 count and max",np.count_nonzero(c[group]>=3.8),np.max(c[group]))
            # 12288..13824 includes the typical onset and is fixed across seeds.
            for j in [0, 8, 9, 10]:
                for value, label in [(st[:,j,18], "growth"), (st[:,j,18]-st[:,j,19], "minus smooth")]:
                    line(str(8192+512*(j+1))+" "+label, b.mean(value, group))


def report(z, reps=10000):
    seed = z["seed"]
    group = z["weak"][:,0]!=z["weak"][:,1]
    b = Bootstrap(len(seed),reps)
    base, _, changed = support(z["labels"])
    w = z["event"][:,:,0,:,0].min(-1)
    Y = changed[:,:,0].any(-1)
    W = w<=END
    print("Independent paired starts",len(seed),"seed range",seed.min(),seed.max())
    print("Pointwise paired 95% percentile bootstrap PCG64 997000",reps,"whole panel; valid excludes empty bootstrap groups.")
    print("Y = changed exact signed strict support. W first any |dw|>1e-9, A first any |da|>1e-9,",
          "large any |da|>.01. Per-seed events over four edits unless noted.")
    for tag, keep in [("G",group),("other",~group)]:
        print("\n",tag,keep.sum(),"natural pairs U,D W",W[keep].sum(0),"Y",Y[keep].sum(0),
              "both W",(W[keep].all(1)).sum(),"both Y",(Y[keep].all(1)).sum())
        print("Unperturbed U,D only0 / both / only1 / all ties",
              *((base[keep,:,0]==v).sum(0) for v in [1,0,-1,2]))
        print("Mean native tie mass, first-index Gaussian accuracy by arm", z["native"][keep,:,0,1:].mean(0))
        a = z["cut"][keep,:,0,:2]
        print("Initial 2^-48 displacement in local spacings p10/50/90", summary((2.**-48/np.spacing(abs(a))).ravel()))
        print("Initial represented shifts / dose p10/50/90", summary(np.r_[((a+2.**-48)-a).ravel(),
              (a-(a-2.**-48)).ravel()]/2.**-48))
        print("Teacher vs warm signed correct U,D", (z["weak"][keep]==base[keep,:,0]).sum(0),
              "U-D support differs", (base[keep,0,0]!=base[keep,1,0]).sum())
        for name, y in [("W",W),("Y",Y)]:
            for i in range(2):
                line(tag+" "+name+" "+"UD"[i],b.mean(y[:,i],keep))
            line(tag+" "+name+" D minus U",b.mean(y[:,1].astype(float)-y[:,0],keep))
        print("Individual arm-edit counts W, A, large, sign, Y")
        print((z["event"][keep,:,0,:,:4]<=END).sum((0,2)),changed[keep,:,0].sum((0,2)))
        for i in range(2):
            d = z["native"][:,i,1:,1:]-z["native"][:,i,:1,1:]
            choose = keep[:,None] & changed[:,i,0]
            print("Y paths |Δtie|, |Δaccuracy| p10/50/90", "UD"[i],summary(abs(d[...,0][choose])),summary(abs(d[...,1][choose])))
    line("D G minus other Y",b.mean(Y[:,1],group),b.mean(Y[:,1],~group))
    print("D G Y seeds",seed[group & Y[:,1]].tolist())
    print("U G Y seeds",seed[group & Y[:,0]].tolist())
    print("Any W before 8192 U,D", (w<=8192).sum(0))
    print("Real half-rate unperturbed supports differ vs native U,D",
          (base[z["controlled"],:,0]!=base[z["controlled"],:,-1]).sum(0))
    by_risk(b,z,group,Y,W)
    chronology(b,z,group,changed[:,1,0],z["labels"])
    controls(b,z,group,changed)
    curvature(b,z,group,w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path",type=Path,nargs="?",default=Path(__file__).with_name("evidence.npz"))
    report(dict(np.load(parser.parse_args().path)))
