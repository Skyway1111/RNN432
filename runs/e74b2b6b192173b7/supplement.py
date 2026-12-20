"""Timing challenges on fixed development weights. No saved responses are used."""
import time
import sys
from dataclasses import replace

from cases import *
import audit
from price import Prices, blocks

sys.path.insert(0,str(TMP))
import center

narrow = ct.CDLL(str(TMP/"narrow.so")).compact
narrow.argtypes = P,P,P,I,P
narrow.restype = ct.c_long


def mixed_nodes(v,l,m,idx):
    """Sort by arrival. All lanes replay from the first fork in their block."""
    order = np.argsort(idx[:,2],kind="stable")
    rows = np.c_[v,l,m].reshape(len(idx),8,12)[order]
    k = idx[order,2]
    split = len(k)==240
    fee = 2048*(1+split)+720*len(k)
    def pack(a,stop,width):
        nonlocal fee
        grids = []
        for b in range(a,stop,width):
            p = int(k[b])
            h = rows[b:b+width]
            assert np.all(h[:,:,:p]==h[:,0:1,:p])
            grids.append(np.r_[p,8,h[:,0,:p].T.ravel(),h[:,:,p:].transpose(1,2,0).ravel()])
            fee += width*(304+288*(p-2)+8*(240+288*(9-p)))
        return np.concatenate(grids).astype("f")
    short = pack(0,16,8) if split else None
    body = pack(16 if split else 0,len(k),16)
    return Job("mixed",6,body,len(k)//16-int(split),paid=fee,valid=len(v)),short


def compact(job,short,w,state):
    if short is None:
        z = job.run(w,state)
        return z[0], z[3]
    out = ct.c_double()
    ns = narrow(w.ctypes.data,short.ctypes.data,job.x.ctypes.data,job.n,ct.byref(out))
    return ns,out.value


def fast_grid(x,idx,q,cap):
    g = np.empty((len(x),21),"f")
    g[:,:10],g[:,10:13],g[:,13] = x,idx,ci.H
    g[:,14] = 1/(ci.TOP-ndtr(x[np.arange(len(x)),idx[:,2]]))
    g[:,15:18],g[:,18:21] = 1.,q
    return Job("joint32",7,g,len(g),cap)


def eight_pack(u):
    parts = []
    off = 0
    while off<len(u):
        p,b = map(int,u[off:off+2])
        end = off+2+8*(p+b*(12-p))
        pre = u[off+2:off+2+8*p].reshape(p,8)
        nodes = u[off+2+8*p:end].reshape(b,12-p,8)
        parts.extend(np.concatenate((pre,z)).T for z in nodes)
        off = end
    return np.concatenate(parts)


def same_nodes(short,large,v,l,m):
    a,n,_ = flat(large.x)
    parts = [a[:,:n].T]
    if short is not None: parts.append(eight_pack(short))
    raw = np.concatenate(parts)
    ref = np.c_[v,l,m].astype("f")
    def ordered(z):
        return np.sort(np.ascontiguousarray(z).view("V48").ravel())
    np.testing.assert_array_equal(ordered(raw),ordered(ref))


def supplemental_jobs(cap,state):
    ws = models()
    jobs = {j.name:j for j in cases(cap)}
    methods = {}
    stats = []
    if cap in JOINT:
        n = cap//2160000
        x,idx,q = ci.histories(n,"joint",rng(5412000,0,n))
        v,l,m = eight_nodes(x,idx,q,rng(5412000,1,n))
        wide,short = mixed_nodes(v,l,m,idx)
        assert wide.paid<=cap
        same_nodes(short,wide,v,l,m)
        f = fast_grid(x,idx,q,cap)
        full = replace(f,cap=2000000000)
        detail = replace(jobs["joint"],mode=10)
        methods["mixed"] = lambda w: compact(wide,short,w,state)[0]
        methods["joint32"] = lambda w: f.run(w,state)[0]
        methods["joint32full"] = lambda w: full.run(w,state)[0]
        methods["joint64full"] = lambda w: replace(detail,mode=9,cap=2000000000).run(w,state)[0]
        for w in ws:
            c = compact(wide,short,w,state)[1]
            j = detail.run(w,state)
            r = f.run(w,state)
            a = full.run(w,state)
            e = jobs["eight"].run(w,state)
            flat8 = jobs["flat8"].run(w,state)
            out = refine.sweep(field.unpack(w,16,10),x,idx,ci.H)
            done = int(j[5])
            prefix = replace(f,n=done,cap=2000000000).run(w,state)
            assert prefix[5]==done and a[5]==len(x)
            assert j[4]==detail.paid+out[:done,3].sum()
            assert abs(j[3]-out[:done,:3].sum()/done)<2e-12
            assert abs(c-e[3])<.002
            stats.append([wide.paid,j[4],j[5],j[6]+detail.paid,r[4],r[5],a[4],
                          abs(c-e[3]),abs(e[3]-flat8[3]),abs(j[3]-prefix[3]),
                          detail.paid+out[:,3].sum(),detail.paid+out[:,4].sum()])
        print("detail",cap,"mixed fee",wide.paid,"max |mixed-eight| |eight-flat| |joint64-32 same lines|",
              np.max(np.asarray(stats)[:,7:10],axis=0))
        keep = ["joint","eight","flat8","shift"]
    else:
        keep = ["rivals","generated","stagger","lattice","lattice2"]
        if cap in LADDER[:4]:
            keep.extend(["switch","rawswitch","mass","family"])
            jobs["rawswitch"] = audit.extra(jobs["switch"],cap)
            t,b = center.layout(cap//900000)
            def live(w,name):
                out = np.empty(10)
                ns = center.engine(name)(w.ctypes.data,1,t.ctypes.data,len(t),cap,b.ctypes.data,out.ctypes.data,None)
                return ns,out
            for name in ("release","hinges"):
                methods[name] = lambda w,name=name: live(w,name)[0]
            for w in ws:
                y = live(w,"release")[1]
                h = live(w,"hinges")[1]
                assert y[1]<=cap and y[2]>0
                np.testing.assert_allclose(y[:3],h[:3],atol=1e-12,rtol=0)
                stats.append([y[1],y[2],y[7]])
        for name in ("lattice","lattice2","family"):
            j = jobs[name]
            j.tile = audit.options(j.n)[0][1]
    for name in keep:
        j = jobs[name]
        if j.mode==2: j.tile = audit.options(j.n)[3][1]
        methods[name] = lambda w,j=j: j.run(w,state)[0]
    return methods,stats,keep


def probe(quick=False):
    audit.params()
    core,_ = audit.pin()
    g = rng(5419001 if quick else 5419002)
    state = g.bit_generator.random_raw(32)
    ws = models()[::3]
    for cap in ([900000,2160000] if quick else g.permutation(LADDER+JOINT)):
        cap = int(cap)
        methods,stats,keep = supplemental_jobs(cap,state)
        p = Prices(cap)
        # Use actual measured baseline blocks nearest the interpolated price. No adaptive retries.
        checks = []
        banks = {}
        for name in keep:
            for arm in ("fresh","bank"):
                n = blocks(p.quote(name,arm))[1]
                if arm=="bank" and n not in banks: banks[n] = audit.make_bank(n,ws[0],state)
                j = audit.sampled(banks.get(n),n,arm)
                methods[name+"_"+arm] = lambda w,j=j:j.run(w,state)[0]
                checks.append([name,arm,str(n)])
        names = list(methods)
        t = np.empty((len(ws),1 if quick else 5,len(names)))
        for f in methods.values(): f(ws[0])
        for b in range(t.shape[1]):
            for i in g.permutation(len(ws)):
                for j in g.permutation(len(names)):
                    t[i,b,j] = methods[names[j]](ws[i])
        print("probe",cap,"native us",dict(zip(names,np.round(np.median(t,(0,1))/1e3,2).tolist())),
              "cpu",round(time.process_time(),1),flush=True)
        if not quick:
            audit.write_raw(D/f"probe{cap}.npz",t=t,stats=stats,names=names,cap=cap,core=core,checks=checks)


if __name__=="__main__":
    probe("--quick" in sys.argv)
