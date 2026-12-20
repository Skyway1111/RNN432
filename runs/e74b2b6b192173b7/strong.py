"""Exploratory paired audit after discovering the ordered bank."""
import time
import sys
from cases import *
from price import Prices,blocks,read
from audit import pin,params,make_bank,write_raw,sampled,options
from sorted_bank import arrange,packed
from supplement import compact,mixed_nodes,fast_grid


def price_run(phase,quick=False):
    prior = -1
    if phase:
        with read("strong0_900000.npz") as z: prior=int(z["core"])
    core,_ = pin(prior)
    params()
    g = rng(5419710 if quick else 5419711+phase)
    s = g.bit_generator.random_raw(32)
    ws = models()
    with read("sorted0.npz") as z:
        ns,picks = z["sizes"],z["pick"]*4
    def tile(n):
        return int(picks[np.argmin(np.abs(np.log(ns/n)))])
    caps = [900000,2160000] if quick else g.permutation(LADDER+JOINT)
    for cap in caps:
        cap = int(cap)
        p = Prices(cap)
        pool = {j.name:j for j in cases(cap)}
        names = (["rivals","stagger","lattice","lattice2"]+(["switch","family"] if cap in LADDER[:4] else [])
                 if cap in LADDER else ["joint","eight","shift","mixed","joint32"])
        if cap in JOINT:
            n = cap//2160000
            x,idx,q = ci.histories(n,"joint",rng(5412000,0,n))
            mixed,short = mixed_nodes(*eight_nodes(x,idx,q,rng(5412000,1,n)),idx)
            pool["joint32"] = fast_grid(x,idx,q,cap)
            pool["mixed"] = mixed
        stats = []
        for name in names:
            job = pool[name]
            lat = job.mode==0
            if lat: job.tile = options(job.n)[0][1]
            if phase:
                with read(f"strong0_{cap}.npz") as z:
                    i = z["names"].tolist().index(name)
                    clock = np.median(np.median(z["t"][i],axis=1),axis=0)
                    est = clock[0]*z["rows"][i]/clock[1:4]
            else:
                base = {"mixed":"eight","joint32":"joint"}.get(name,name)
                weight = .21 if name=="joint32" else (.76 if cap==2160000 and name=="mixed" else 1.)
                f0 = p.quote(base)*weight
                b0 = p.quote(base,"bank")*weight
                est = [f0,b0,b0*(1.1 if b0>=1024 else 1.02)]
            nf,nb,no = map(lambda u:blocks(u)[1],est)
            bank = make_bank(nb,ws[0],s)
            other = make_bank(no,ws[0],s)
            start = time.perf_counter_ns()
            bank_s = arrange(other)
            sort_ns = time.perf_counter_ns()-start
            fresh = sampled(None,nf,"fresh")
            direct = sampled(bank,nb,"bank")
            tile_b = tile(no)
            tasks = [lambda w: job.run(w,s)[0] if name!="mixed" else compact(job,short,w,s)[0],
                     lambda w: fresh.run(w,s)[0],lambda w:direct.run(w,s)[0],
                     lambda w:packed(w,bank_s,tile_b)[0]]
            lat_ns = 0
            if lat:
                start = time.perf_counter_ns()
                order = arrange(job.x)
                lat_ns = time.perf_counter_ns()-start
                tile_l = tile(job.n)
                tasks.append(lambda w:packed(w,order,tile_l)[0])
            for f in tasks: f(ws[0])
            t = np.full((len(ws),1 if quick else 5-phase*2,5),np.nan)
            for r in range(t.shape[1]):
                for i in g.permutation(len(ws)):
                    for j in g.permutation(len(tasks)):
                        t[i,r,j]=tasks[j](ws[i])
            med = np.median(np.median(t,axis=1),axis=0)
            rows = np.array([nf,nb,no])
            print(phase,cap,name,"target/fresh/bank/ordered/lattice us",(med/1000).round(2),
                  "match",np.round(med[0]*rows/med[1:4]),flush=True)
            stats.append((t,rows,tile_b,sort_ns,lat_ns))
        t,rows,tile_b,sort_ns,lat_ns = zip(*stats)
        if not quick:
            write_raw(D/f"strong{phase}_{cap}.npz",t=t,rows=rows,tile=tile_b,sort=sort_ns,latsort=lat_ns,names=names,core=core)


if __name__=="__main__":
    price_run(int("--repeat" in sys.argv),"--quick" in sys.argv)
