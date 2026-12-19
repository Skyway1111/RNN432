"""Independent panel generator, stock Torch recounts and exact proper-prefix witnesses."""
from fractions import Fraction
from itertools import combinations, permutations
from functools import lru_cache
import numpy as np
from scipy.stats import truncnorm
import torch

from az.field import unpack
from az.model import W
from az.zoo import initialize
from learn import FIRST, LENGTHS, WIDTHS, TIMES, arms, key, stock
from measure import COLS, MAIN, ROWS, logits, panel


def independent(n, base, size):
    rng = np.random.Generator(np.random.PCG64(base+n))
    x = rng.standard_normal((size,n))
    order = np.argsort(x, axis=1)
    rows = np.arange(size)
    views = {"base": x}
    for k in range(3, n+1):
        u = rng.uniform(size=(size,k-2))
        idx = np.argsort(x[:,:k],axis=1)
        v = x[rows,idx[:,-2]]
        y = x.copy()
        y[rows[:,None], idx[:,:-2]] = truncnorm.ppf(u,-np.inf,v[:,None])
        views[f"D{k}"] = y
        if k == 3 and n == 4:
            for s, label in [(1,"lo3"),(-1,"hi3")]:
                prefix = np.argsort(s*x[:,:3],axis=1)
                i = prefix[:,0]
                m = s*x[rows,i]
                second = s*x[rows,prefix[:,1]]
                suffix = s*x[:,3]
                a = np.where(suffix<m,suffix,-np.inf)
                b = np.where(suffix<m,second,np.minimum(suffix,second))
                y = x.copy()
                y[rows,i] = s*truncnorm.ppf(u[:,0],a,b)
                views[label] = y
    low, high = x.copy(), x.copy()
    low[rows[:,None],order[:,:-2]] = np.sort(views[f"D{n}"][rows[:,None],order[:,:-2]],1)
    cap = x[rows,order[:,1]]
    high[rows[:,None],order[:,2:]] = np.sort(truncnorm.ppf(1-u,cap[:,None],np.inf),1)
    views.update(lo=low,hi=high)
    return order[:,-2], views


@torch.no_grad()
def recount(weights, d, n, views):
    net = initialize(0,(d,n)).double()
    torch.nn.utils.vector_to_parameters(torch.tensor(weights, dtype=torch.float64), net.parameters())
    out = {}
    for label,x in views.items():
        _, h = net[0](torch.from_numpy(x[:,:,None]))
        out[label] = net[1](h.squeeze(0)).argmax(dim=1).numpy()
    return out


def compare_panels(base, count):
    diffs = []
    for n in LENGTHS:
        y, views = independent(n,base,count)
        x,_,edits = panel(n,base,count)
        assert np.array_equal(x.argsort(1)[:,-2],y)
        for name,(_,q) in edits.items():
            diffs.append(abs(views[name]-q).max())
            np.testing.assert_allclose(views[name],q,rtol=1e-10,atol=2e-12)
    print("Independent truncnorm draws agreement, max abs",max(diffs))


def verify_panel(directory):
    rng = np.random.default_rng(952151)
    worst = 0
    cases = 0
    same = 0
    with np.load(directory/"states.npz") as states, np.load(directory/f"metrics{MAIN}.npz") as tab:
        for n in LENGTHS:
            target, views = independent(n,MAIN,ROWS)
            for d in WIDTHS:
                perm = rng.permutation(d)
                g = (2.**(np.arange(d)%5-2))[:, None]*np.eye(d)[perm]
                inv = np.linalg.inv(g)
                for a in arms(n):
                    name = key(d,n,a)
                    for t in ([2048,4096] if a=="N" else [4096] if a=="L" else [2048]):
                        scores = tab[f"{name}_{t}"]
                        for i,v in enumerate(states[name][:,TIMES.index(t)]):
                            variants = {k:q for k,q in views.items() if k=="base" or
                                        np.isfinite(scores[i,COLS.index(k)])}
                            c = recount(v,d,n,variants)
                            base = c.pop("base")
                            obs = {s: (base!=y).mean() for s,y in c.items()}
                            change = base!=c[f"D{max(3,n-1)}"]
                            obs.update(acc=(base==target).mean(),wrong=(change & (base!=target)).mean())
                            for label, value in obs.items():
                                assert value==scores[i,COLS.index(label)], (name,t,i,label,value)
                            cases += len(obs)
                            if i == 0:
                                w = unpack(v.astype(float),d,n)
                                transformed = W(g@w.Wi,g@w.Wh@inv,w.Wo@inv)
                                for q in variants.values():
                                    z,zg = logits(w,q),logits(transformed,q)
                                    worst = max(worst,abs(z-zg).max())
                                    same += (z.argmax(1)!=zg.argmax(1)).sum()
    assert same == 0
    print("Independent CPU nn.RNN float64 counts exact",cases,
          "gauges seed 952151 first start max abs logit",worst,"changed",same,flush=True)


def integer_logits(v, d, x):
    """All weights share denominator q. Hidden denominators are q**t."""
    f = [float(a).as_integer_ratio() for a in v]
    q = max(b for a,b in f)
    wi,r,o = unpack(np.array([a*(q//b) for a,b in f],dtype=object), d, len(x))
    h = np.zeros(d, dtype=object)
    gates = []
    for i,a in enumerate(x):
        p = r@h + wi*int(a)*q**i
        gates.extend(np.sign(p))
        h = np.maximum(p,0)
    return o@h, tuple(gates), q**(len(x)+1)


@lru_cache
def candidates(bound):
    """Four slots, changing only the minimum of the first three by one."""
    rows = []
    for five in combinations(range(-bound,bound+1),5):
        if max(abs(five[0]), abs(five[-1]))!=bound:
            continue
        for start in (0,1):
            if five[start+1]-five[start]!=1:
                continue
            rest = five[:start]+five[start+2:]
            for a,b,c in permutations(rest):
                if start==1 and c!=five[0]:
                    continue
                for i in range(3):
                    x=[a,b,c]
                    x.insert(i,five[start])
                    y=x.copy()
                    y[i]+=1
                    if x[0] and y[0]:
                        rows.append((x,y))
    return np.array(rows, dtype=float)


def witness(v, d, bound):
    points = candidates(bound)
    x = points.reshape(-1,4)
    w = unpack(v.astype(float), d, 4)
    h = np.zeros((len(x),d))
    valid = np.ones(len(points),bool)
    for t in x.T:
        z = h@w.Wh.T + t[:,None]*w.Wi
        valid &= (z[::2]*z[1::2]>0).all(1)
        h = np.maximum(z,0)
    c = (h@w.Wo.T).argmax(1)
    for i in np.flatnonzero(valid & (c[::2]!=c[1::2])):
        x,y = points[i].astype(int)
        a,ga,q = integer_logits(v,d,x)
        b,gb,_ = integer_logits(v,d,y)
        p,r = a.argmax(),b.argmax()
        if p==r or 0 in ga or ga!=gb or (a==a[p]).sum()!=1 or (b==b[r]).sum()!=1:
            continue
        l,h = a[p]-a[r],b[r]-b[p]
        mid = h*a + l*b
        if mid.max()!=mid[p] or (mid==mid[p]).sum()!=2 or mid[p]!=mid[r]:
            continue
        assert np.array_equal(x.argsort(),y.argsort())
        assert np.flatnonzero(x!=y).tolist()==[x[:3].argmin()]
        return (x.tolist(),y.tolist(),int(x.argsort()[-2]),int(p),int(r),
                str(Fraction(l,q)),str(Fraction(-h,q)),str(Fraction(l,l+h)))


def witnesses(directory):
    with np.load(directory/"states.npz") as states:
        for d in WIDTHS:
            values = states[key(d,4,"N")][:,TIMES.index(4096)]
            found = []
            for i,v in enumerate(values):
                for b in range(2,7):
                    result = witness(v,d,b)
                    if result:
                        found.append((b,FIRST+i,result))
                        break
            print(f"Exploratory d{d} n4 N t4096, exact k3 same strict route, adjacent integer, "
                  f"bound 2..6 successes",len(found),"/",len(values), "by first bound",
                  np.bincount([b for b,_,_ in found],minlength=7)[2:])
            if found:
                print("First by bound, seed. x, x', target, choices, exact choice margin x, x', crossing",min(found))


def audit(directory):
    compare_panels(MAIN,ROWS)
    verify_panel(directory)
    witnesses(directory)
    with np.load(directory/"states.npz") as states:
        for n in LENGTHS:
            for d in WIDTHS:
                for a in arms(n):
                    t = 8192 if a=="N" else 4096
                    again = stock(FIRST,d,n,a,t)
                    np.testing.assert_array_equal(again,states[key(d,n,a)][0,-1])
                print("Replay independent stock LambdaLR",FIRST, d,n,arms(n),"endpoints bitwise exact",flush=True)
