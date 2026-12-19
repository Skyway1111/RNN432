"""Held-out interventions. Every reported rate has raw numerator and denominator."""
from pathlib import Path
from time import process_time
import argparse

import numpy as np
from scipy.special import ndtr, ndtri

from features import CYCLE, Frame, raw_step, same_arc, swaps
from phase import (ANGLE, K, WAVE, angle_matrix, delta, forward, idx, length, matched,
                   paired, permute_matrix, polar, run_net, signed, target_shift, unpack)

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
AGES = (1024, 4096, 16384, 65536)


class Tally(dict):
    def add(self, key, num, den):
        if key not in self:
            self[key] = np.zeros(2)
        self[key] += (num, den)

    def rate(self, key, x, mask=None):
        if mask is not None:
            x = x[mask]
        self.add(key, x.sum(), x.size)

    def paired(self, name, c, star, pred, truth, copy, high, low, original):
        diff, move, hit = c != star, c != pred, pred == star
        wrong = star != truth
        match = hit & diff
        n = match.sum()
        self.add(name+"/precision", n, move.sum())
        self.add(name+"/F1", 2*n, diff.sum()+move.sum())
        self.add(name+"/recall", n, diff.sum())
        self.rate(name+"/overall", hit)
        self.rate(name+"/same", hit, ~diff)
        self.rate(name+"/accuracy", pred == truth)
        self.rate(name+"/error", hit, diff & wrong)
        self.rate(name+"/both_wrong", hit, diff & wrong & (c != original))
        self.rate(name+"/novel", hit, diff & wrong & (copy != star))
        self.rate(name+"/H", hit, diff & high)
        self.rate(name+"/L", hit, diff & low)
        self.rate(name+"/suffix", hit, ~(high | low))


class Panel:
    def __init__(self, size, seed, suffix_seed, donor_seed):
        x = np.random.default_rng(seed).normal(size=(size, 10))
        self.x = x
        self.a, self.b = np.argsort(-x[:, :K], axis=1).T[:2]
        self.y = np.argsort(-x, axis=1)[:, 1]
        self.H, self.L = self.a == self.y, self.b == self.y
        i = np.arange(size)
        M, S = ndtr(x[i, self.a]), ndtr(x[i, self.b])
        rng = np.random.default_rng(suffix_seed)
        low = S[:, None] * rng.random((size, 3))
        high = M[:, None] * rng.random((size, 3))
        high[i, rng.integers(3, size=size)] = rng.uniform(M, 1)
        self.high, self.low = ndtri(high), ndtri(low)
        assert ((high > M[:, None]).sum(axis=1) == 1).all() and (low < S[:, None]).all()
        redraw = S[:, None] * np.random.default_rng(donor_seed).random((size, K))
        self.donor = np.where(x[:, :K] < x[i, self.b, None], ndtri(redraw), x[:, :K])
        assert np.array_equal(np.sort(self.donor, axis=1)[:, -2:], np.sort(x[:, :K], axis=1)[:, -2:])


class Assay:
    def __init__(self, w, frame, panel, seed):
        self.w, self.g, self.p = w, frame, panel
        self.rng = np.random.default_rng(seed)
        self.t = Tally()
        x = panel.x
        self.h = forward(w, x[:, :K])
        self.q = frame.read(self.h)
        logits = forward(w, x[:, K:], self.h) @ w[2].T
        self.c = idx(logits)
        T = self.t
        T.rate("native/tie", (logits == logits.max(1, keepdims=True)).sum(1) > 1)
        T.rate("native/accuracy", self.c == panel.y)
        T.rate("native/H", self.c == panel.y, panel.H)
        T.rate("native/L", self.c == panel.y, panel.L)
        T.rate("native/old", self.c<K)
        T.rate("native/old_error", self.c != panel.y, self.c<K)
        T.add("native/peak", frame.power.max()/frame.power.sum(), 1)
        T.add("native/rawAngle", np.degrees(np.angle(frame.raw[0][0])) if frame.raw else 0, 1)
        T.add("native/nopair", int(not frame.raw), 1)
        T.add("native/condition", frame.cond, 1)
        T.add("native/roleCondition", frame.condV, 1)
        self.entropy("native", logits)

    def entropy(self, name, z):
        logit = z-z.max(1, keepdims=True)
        e = np.exp(logit)
        total = e.sum(1)
        self.t.rate(name+"/nats", np.log(total) - (e*logit).sum(1)/total)
        prob = np.bincount(idx(z), minlength=10)/len(z)
        self.t.add(name+"/choiceEntropy", -np.dot(prob, np.log(prob.clip(min=1e-100))), 1)

    def act(self, dx, cut=K, q=None, suffix=None, clip=False, log=None):
        q = self.q if q is None else q
        suffix = self.p.x[:, cut:] if suffix is None else suffix
        h = self.g.write(q+dx)
        if log:
            self.t.rate(log+"/negative", (h < -1e-10).any(axis=1))
            self.t.rate(log+"/fractionNegative", h < -1e-10)
            self.t.rate(log+"/dose2", (dx*dx).sum(1))
            self.t.rate(log+"/radius2", (q*q).sum(1))
        if clip:
            np.maximum(h, 0, out=h)
        z = forward(self.w, suffix, h) @ self.w[2].T
        if log:
            self.entropy(log, z)
            self.t.rate(log+"/tie", (z == z.max(1, keepdims=True)).sum(1) > 1)
        return idx(z)

    def waves(self):
        c, y, q, g, T = self.c, self.p.y, self.q, self.g, self.t
        old = c < K
        wrong = old & (c != y)
        for k in WAVE:
            mat = angle_matrix((k == WAVE)*np.pi/2)
            plus, minus, s, t = paired(q, g.U, mat, self.rng)
            turns = {"input": (plus, minus), "sham": (s, t), "clipped": (plus, minus)}
            for name, U in (("head", g.head), ("readback", g.readback), ("gaussian", g.gaussian),
                            ("half", g.half), ("max", g.V[:, :6]), ("second", g.V[:, 6:])):
                turns[name] = (delta(q,U,mat), delta(q,U,mat.T))
            for name, moves in turns.items():
                main = name == "input"
                pp, mm = [self.act(d, clip=name=="clipped", log="quarter" if main else None) for d in moves]
                J = signed(c, pp, mm)
                for l in WAVE if main else [k]:
                    T.rate(f"J/{name}/{k}{l}", J[:,l-1], old)
                T.rate(f"J/{name}/wrong", J[:,k-1], wrong)
                if main:
                    for d, pred in zip((1,-1), (pp,mm)):
                        T.rate("quarter/change", pred!=c)
                        T.rate("quarter/accuracy", pred==y)
                        T.rate("quarter/fix", pred==y, c!=y)
                        T.rate("quarter/break", pred!=y, c==y)
                        T.rate("quarter/suffix", pred>=K, old)
                        target = np.sin((y-c)*ANGLE[k-1]) * d
                        T.rate("quarter/favoredFix", pred==y, wrong & (y<K) & (target>0))
                        T.rate("quarter/opposedFix", pred==y, wrong & (y<K) & (target<0))
                        hist = np.bincount((d*(pred-c))[old & (pred<K)]%K, minlength=K)
                        for r, count in enumerate(hist):
                            T.add(f"spacing/{k}/{r}", count, old.sum())

    def remap(self):
        p, q, g, T, c = self.p, self.q, self.g, self.t, self.c
        mat = angle_matrix(ANGLE)
        Q = np.kron(np.eye(2), mat)
        one = paired(q, g.U, mat, self.rng)
        two = paired(q, g.V, Q, self.rng)
        for di,d in enumerate((1,-1)):
            dest = np.r_[target_shift(d),np.arange(K,10)]
            star = run_net(self.w, p.x[:, np.argsort(dest)])
            y, copy = dest[p.y], dest[c]
            diff = c!=star
            T.rate("shift/change", diff)
            T.rate("shift/wrong", star!=y, diff)
            T.rate("shift/novel", (star!=y)&(star!=copy), diff)
            T.rate("shift/twoWrong", (star!=y)&(c!=y), diff)
            M = mat if d>0 else mat.T
            R = Q if d>0 else Q.T
            xdx = one[di]
            turns = {"input":xdx, "sham":one[di+2], "opposite":one[1-di],
                     "rank":two[di], "rankSham":two[di+2], "rankOpposite":two[1-di],
                     "A":delta(q,g.V[:,:6],M), "B":delta(q,g.V[:,6:],M),
                     "quadratic":delta(q,g.two_moments,R)}
            for name,U in (("head",g.head),("readback",g.readback),("gaussian",g.gaussian),("half",g.half)):
                turns[name]=delta(q,U,M)
            for k in WAVE:
                plane = delta(q, g.U, angle_matrix((k==WAVE)*d*ANGLE))
                turns[f"single{k}"] = plane
                turns[f"long{k}"] = matched(plane, xdx)
                small = np.minimum(1,length(plane)/length(xdx).clip(min=1e-15))
                turns[f"short{k}"] = small*xdx
            if g.raw:
                raw = raw_step(self.h,g,d,g.raw[0])
                ev, v, _ = g.raw[0]
                uv = polar(g.white @ np.stack([v.real,v.imag],1))
                b = d*np.angle(ev)
                orth = delta(q,uv,np.array([[np.cos(b),-np.sin(b)],[np.sin(b),np.cos(b)]]))
                turns.update(raw=raw, rawPolar=orth, rawDose=matched(raw,xdx))
            else:
                turns.update({k:np.zeros_like(xdx) for k in ["raw","rawPolar","rawDose"]})
            modes=[self.act(raw_step(self.h,g,d,mode)) for mode in g.raw]
            T.add("shift/oraclePair", max([((z==star)&diff).sum() for z in modes], default=0), diff.sum())
            simple = {"copy":copy, "truth":y, "unchanged":c,
                      "clip":self.act(xdx,clip=True), "rankClip":self.act(two[di],clip=True)}
            for name, dx in turns.items():
                pred = self.act(dx, log=f"shift/{name}" if name in ("input","rank","raw") else None)
                simple[name] = pred
            for name,pred in simple.items():
                T.paired("map/"+name,c,star,pred,y,copy,p.H,p.L,p.y)
            for name in ["input","rank","copy"]:
                pred = simple[name]
                for area, mask in (("wrap",(c<K)&(abs(copy-c)>1)),("inside", (c<K)&(abs(copy-c)==1))):
                    T.rate(f"map/{name}/{area}",pred==star,diff & mask)

    def split(self):
        p, q, g, T = self.p, self.q, self.g, self.t
        mat = angle_matrix(ANGLE)
        split = np.zeros((12,12))
        split[:6,:6],split[6:,6:] = mat,mat.T
        shift = np.kron(np.eye(2),mat)
        dx = paired(q,g.V,split,self.rng)
        cH, cL = (self.act(0,suffix=r) for r in (p.high,p.low))
        base = (cH==p.a)&(cL==p.b)
        T.rate("split/native",base)
        for i,d in enumerate((1,-1)):
            a,b = (p.a+d)%K,(p.b-d)%K
            ok = a!=b
            M = mat if d>0 else mat.T
            m = shift if d>0 else shift.T
            turns={"roles":dx[i],"reverse":dx[1-i],"sham":dx[i+2],
                   "bothA":delta(q,g.V,m),"bothB":delta(q,g.V,m.T),
                   "Aonly":matched(delta(q,g.V[:,:6],M),dx[i]),
                   "Bonly":matched(delta(q,g.V[:,6:],M.T),dx[i]),
                   "moment":delta(q,g.two_moments,split if d>0 else split.T),
                   "clipped":dx[i],"none":np.zeros_like(q)}
            T.rate("split/collision",~ok)
            for name,dq in turns.items():
                H,L = (self.act(dq,suffix=r,clip=name=="clipped") for r in (p.high,p.low))
                both = (H==a)&(L==b)
                key="split/"+name
                T.rate(key+"/H",H==a)
                T.rate(key+"/L",L==b)
                T.rate(key+"/all",both)
                T.rate(key+"/distinct",both,ok)
                T.rate(key+"/collide",both,~ok)
                T.rate(key+"/correct",both,ok&base)
                T.rate(key+"/twoChanges",both,ok&(cH!=a)&(cL!=b))

    def lag(self):
        p, g, T, c = self.p,self.g,self.t,self.c
        for cut in [K,8,9,10]:
            q = g.read(forward(self.w, p.x[:,:cut]))
            off = cut-K
            for k, perm in enumerate((CYCLE, np.argsort(CYCLE))):
                M = permute_matrix(perm)
                absolute = np.r_[perm,np.arange(K,10)]
                lag = np.r_[np.arange(off),perm+off,np.arange(cut,10)]
                clag = run_net(self.w,p.x[:,np.argsort(lag)])
                cabs = run_net(self.w,p.x[:,np.argsort(absolute)])
                diff = clag!=cabs
                err = clag!=lag[p.y]
                T.rate(f"lag/{cut}/diff",diff)
                if cut>K:
                    assert np.all(lag[off:K]!=absolute[off:K])
                guesses={"rank":self.act(delta(q,g.V,np.kron(np.eye(2),M)),cut,q),
                         "input":self.act(delta(q,g.U,M),cut,q),
                         "copyLag":lag[c],"copyAbs":absolute[c],"none":c}
                for name,pred in guesses.items():
                    key=f"lag/{cut}/{name}"
                    T.rate(key+"/recall",pred==clag,clag!=c)
                    T.rate(key+"/exact",pred==clag)
                    if cut>K:
                        shared=(c>=off)&(c<K)
                        T.rate(key+"/lag",pred==clag,diff)
                        T.rate(key+"/abs",pred==cabs,diff)
                        T.rate(key+"/lagErr",pred==clag,diff&err)
                        T.rate(key+"/absErr",pred==cabs,diff&err)
                        T.rate(key+"/lagCopy",pred==lag[c],shared)
                        T.rate(key+"/absCopy",pred==absolute[c],shared)
                if cut==K:
                    for size in (2,3):
                        d = size if k==0 else -size
                        dest = np.r_[target_shift(d),np.arange(K,10)]
                        truth=run_net(self.w,p.x[:,np.argsort(dest)])
                        pred=self.act(delta(q,g.V,np.kron(np.eye(2),angle_matrix(d*ANGLE))))
                        T.rate(f"lag/shift{size}", pred==truth, truth!=c)

    def donor(self):
        p, q, g, T, c = self.p, self.q, self.g, self.t, self.c
        h = forward(self.w,p.donor)
        z = g.read(h)
        star = idx(forward(self.w,p.x[:,K:],h) @ self.w[2].T)
        phase,amp,proj,rev = swaps(q,z,g.V)
        haar = swaps(q,z,g.haar)[0]
        full = z-q
        cap = np.minimum(1, length(phase)/length(full).clip(min=1e-15))
        turns={"phase":phase,"amp":amp,"project":proj,"reverse":rev,
               "rest":full-proj,"fullDose":matched(full,phase),"shorter":cap*full,
               "haar":haar,"haarDose":same_arc(q,g.V,haar,phase),"clip":phase,
               "Aonly":swaps(q,z,g.V[:,:6])[0],"Bonly":swaps(q,z,g.V[:,6:])[0],
               "first":swaps(q,z,g.U)[0]}
        diff = c!=star
        T.rate("donor/change",diff)
        T.rate("donor/wrong",star!=p.y,diff)
        T.rate("donor/overstep",length(phase)>length(full))
        for name,dx in turns.items():
            pred = self.act(dx,clip=name=="clip",log="donor/phase" if name=="phase" else None)
            T.paired("give/"+name,c,star,pred,p.y,c,p.H,p.L,p.y)
            T.add("give/"+name+"/dose2", (dx*dx).sum(),(full*full).sum())

    def run(self):
        self.waves()
        self.remap()
        self.split()
        self.lag()
        self.donor()
        return self.t


def archive(i, step):
    root = ROOT.parents[1] / "data"
    file, prefix = ("checkpoints", f"s{i}.{1024*step}") if step else ("models", "example")
    with np.load(root / (file + ".npz")) as z:
        return tuple(z[f"{prefix}.{s}"] for s in ("Wi", "Wh", "Wo"))


def collect(w, b, panels, i, dev):
    frame = Frame(w,b,1879400+i if dev else 1873000+i)
    rows = []
    for j, p in enumerate(panels):
        seed = (1879500 if dev else 1874000)+2*i+j
        data = Assay(w,frame,p,seed).run()
        rows.append(list(data.values()))
    counts = np.array(rows)
    assert np.isfinite(counts).all()
    return np.array(list(data)), counts


def acquire(begin, end, dev=False, size=8192):
    CACHE.mkdir(exist_ok=True)
    b = np.random.default_rng(1879200 if dev else 1871000).normal(size=(32768,10))
    seeds = (1879210,1879220,1879230) if dev else (1870000,1872100,1872120)
    panels = [Panel(size, *(s+j for s in seeds)) for j in range(2)]
    if not dev:
        weights = np.load(ROOT/"ordinary.npz")
    for i in range(begin,end):
        start = process_time()
        if dev:
            steps = AGES+(2**20,)
            models = [archive(i, step) for step in steps]
        else:
            models = [unpack(row.astype(float)) for row in weights[str(1860000+i)]]
            steps = AGES[:len(models)]
        values=[]
        for w in models:
            keys, counts = collect(w,b,panels,i,dev)
            values.append(counts)
        name = ("dev" if dev else "fresh")+str(i)
        np.savez_compressed(CACHE/(name+".npz"),steps=steps,keys=keys,counts=values)
        print("collected", name, len(models), "cpu",round(process_time()-start,3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("begin",type=int)
    parser.add_argument("end",type=int)
    parser.add_argument("--dev",action="store_true")
    parser.add_argument("--size",type=int,default=8192)
    args=parser.parse_args()
    acquire(args.begin,args.end,args.dev,args.size)
