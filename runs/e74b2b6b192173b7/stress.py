"""Wider development-only check for cap censoring and hardware count transfer."""
from cases import *
from audit import params,pin,make_bank,sampled,write_raw
from price import Prices,blocks
from supplement import fast_grid
import sys


def run(quick=False):
    params()
    core,_ = pin()
    g = rng(5419780)
    s = rng(5419781+int(quick)).bit_generator.random_raw(32)
    base = panel.terminals()
    eps = g.normal(size=base.shape)
    w = np.stack([base+.002*eps,base+.004*eps],1).reshape(-1,432)
    if quick: w = w[:6]
    print("IDs 2160000..",2160000+len(w)//2-1,"paired noise",digest(w))
    for cap in ([2160000,115200000] if quick else JOINT+[900000,115200000]):
        p = Prices(cap)
        if cap in JOINT:
            n = cap//2160000
            x,idx,q = ci.histories(n,"joint",rng(5412030,n))
            j = Job("joint",9,x,len(x),cap,idx,paid=24000+720*len(x))
            fast = fast_grid(x,idx,q,cap)
        else:
            k = LADDER.index(cap)
            x = rivals.geometry(k)
            j = Job("rivals",7,x,len(x),cap)
        na = blocks(p.quote(j.name))[1]
        fresh = sampled(None,na,"fresh")
        counts = np.empty((len(w),8))
        for i in g.permutation(len(w)):
            v = w[i]
            if g.random()<.5:
                t = j.run(v,s)
                r = fresh.run(v,s)
            else:
                r = fresh.run(v,s)
                t = j.run(v,s)
            done = int(t[5])
            if cap in JOINT:
                z = replace(j,mode=10).run(v,s)
                full = replace(j,mode=10,cap=2000000000).run(v,s)
                b = fast.run(v,s)
                assert done==z[5] and full[5]==len(x) and z[4]<=cap
                cost,dense,fullcost,fulldense = z[4],z[6]+j.paid,full[4],full[6]+j.paid
                other = b[5]
            else:
                full = replace(j,cap=2000000000).run(v,s)
                assert full[5]==len(x) and t[4]<=cap
                cost,fullcost = t[4],full[4]
                dense,fulldense,other = -1,-1,-1
            counts[i] = [done,cost,dense,fullcost,fulldense,other,t[0],r[0]]
        print(cap,"stops",int(np.sum(counts[:,0]<len(x))),"min",counts[:,0].min()/len(x),
              "active/dense full max",counts[:,3:5].max(0)/cap,
              "reprice p10/50/90",np.quantile(na*counts[:,6]/counts[:,7],[.1,.5,.9]),flush=True)
        if not quick:
            write_raw(D/f"stress{cap}.npz",counts=counts,rows=na,core=core,planned=len(x))


if __name__=="__main__":
    from dataclasses import replace
    run("--quick" in sys.argv)
