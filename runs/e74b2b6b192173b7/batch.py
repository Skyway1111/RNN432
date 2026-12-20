"""End-to-end grid reuse with distinct W and fresh or shared iid panels."""
from cases import *
from audit import pin,params,make_bank,round_up,sampled,write_raw
from supplement import mixed_nodes
import time
import sys

replay = ct.CDLL(str(TMP/"batch.so")).replay
replay.argtypes = lib.measure.argtypes
replay.restype = None


def batch(j,w,s):
    z = np.empty(3)
    replay(j.mode,j.tile,w.ctypes.data, None if j.x is None else j.x.ctypes.data,
           None if j.idx is None else j.idx.ctypes.data,j.n,j.cap,s.ctypes.data,j.seed,len(w),z.ctypes.data)
    return z


def trial(quick=False):
    core,_ = pin()
    params()
    gen = rng(5419661 if quick else 5419660)
    s = gen.bit_generator.random_raw(32)
    base = models()[::3]
    w = np.ascontiguousarray(np.tile(base,(16,1))+gen.normal(size=(192,432))*np.repeat([.002,.004],96)[:,None])
    assert np.unique(w,axis=0).shape==(192,432)
    print("192 independent perturbations",digest(w))
    for cap in ([900000,2160000] if quick else [900000,7200000,115200000,2160000,34560000]):
        n = round_up(cap/2880)
        def bank():
            return sampled(make_bank(n,w[0],s),n,"bank")
        def fresh():
            return current["fresh"]
        makers = {"bank":bank,"fresh":fresh}
        if cap in LADDER:
            k = LADDER.index(cap)
            def build_sweep():
                rivals.geometry.cache_clear()
                a = rivals.geometry(k)
                return Job("rivals",7,a,len(a),cap)
            def build_switch():
                strata.layout.cache_clear()
                a,m,_ = strata.layout(cap,"switch")
                return Job("switch",6,a,m)
            def lattice_bank():
                lattice.latin_inputs.cache_clear()
                lattice.inputs.cache_clear()
                a,m,_ = regular(cap,2488)
                return sampled(a,a.shape[1],"bank")
            makers.update(rivals=build_sweep,lattice=lattice_bank)
            if k<4: makers["switch"]=build_switch
        else:
            scale = cap//2160000
            def histories():
                return ci.histories(scale,"joint",rng(5412000,0,scale))
            def make_eight():
                x,i,q = histories()
                z,b,_,_ = share(*eight_nodes(x,i,q,rng(5412000,1,scale)),i)
                return Job("eight",6,z,b)
            def make_shift():
                a = padded(*shifted(scale,rng(5412000,2,scale)))
                return sampled(a,a.shape[1],"bank")
            def make_joint():
                x,i,q = histories()
                return Job("joint",9,x,len(x),cap,i)
            makers.update(joint=make_joint,eight=make_eight,shift=make_shift)
        current = {name:fn() for name,fn in makers.items() if name!="fresh"}
        current["fresh"] = sampled(None,n,"fresh")
        for name,j in current.items():
            cp = s.copy()
            z = batch(j,w[:3],cp)
            check = sum(j.run(v,s)[3] for v in w[:3])
            assert z[2]==check and np.array_equal(cp,s)
        labels = list(makers)
        amounts = [1,8] if quick else [1,8,64,192]
        clocks = np.empty((len(amounts),2 if quick else 5,len(labels),2,4))
        for t,count in enumerate(amounts):
            for r in range(clocks.shape[1]):
                v = w[gen.permutation(192)[:count]]
                for u in gen.permutation(len(labels)*2):
                    i,cold = divmod(u,2)
                    name = labels[i]
                    start = time.perf_counter_ns()
                    j = makers[name]() if cold else current[name]
                    t1 = time.perf_counter_ns()
                    z = batch(j,v,s)
                    t2 = time.perf_counter_ns()
                    clocks[t,r,i,cold] = [t1-start,t2-start,z[0],z[1]]
            print("batch",cap,count,"resident and first us/model",
                  dict(zip(labels,(np.median(clocks[t,:,:,:,1],axis=0)/count/1e3).round(2).tolist())),flush=True)
        if not quick:
            write_raw(D/f"batch{cap}.npz",times=clocks,methods=labels,amounts=amounts,cap=cap,core=core,n=n)


if __name__=="__main__":
    trial("--quick" in sys.argv)
