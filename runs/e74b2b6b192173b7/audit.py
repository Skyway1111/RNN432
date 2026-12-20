"""One-shot audit. Native clocks are nanoseconds, input counts are rows."""
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import replace

from cases import *


def power():
    z = []
    for s in Path("/proc/stat").read_text().splitlines():
        if s.startswith("cpu") and s[3].isdigit():
            x = np.array(s.split()[1:9],float)
            z.append([x.sum(),x[3]+x[4]])
    return np.array(z)


def pin(avoid=-1):
    before = power()
    time.sleep(.4)
    ticks = power()-before
    busy = 1-ticks[:,1]/np.maximum(1,ticks[:,0])
    affinity = sorted(os.sched_getaffinity(0))
    siblings = [list(map(int,Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
                         .read_text().strip().split(","))) for i in range(len(busy))]
    choices = [i for i in affinity if avoid not in siblings[i]]
    core = min(choices,key=lambda i: busy[i]+.9*busy[siblings[i]].sum())
    os.sched_setaffinity(0,{core})
    print("pin",core,siblings[core],"busy",busy.round(2).tolist(),"load",os.getloadavg())
    return core,siblings[core]


def environment():
    print(platform.uname())
    for s in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines():
        if s.startswith(("model name","cpu MHz","microcode","cpu family","flags")):
            print(s)
    print("GCC",subprocess.check_output(["g++","--version"],text=True).splitlines()[0])
    print("science",sys.version,sys.executable,"numpy",np.__version__,"torch",model.th.__version__)
    print({k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","CUDA_VISIBLE_DEVICES")})
    print("inputs",NAMES,"perturb [clean,.002,.004]",digest(models()))
    for name in ["race.cpp","run.sh","cases.py","audit.py",".cache/direct.h",".cache/stagger.cc",".cache/points.py",
                 "../../data/strata.npz","../../data/models.npz","../../data/terminals.npz"]:
        print(name,hashlib.sha256((D/name).read_bytes()).hexdigest())


def infer(w,a):
    f = w.astype("f")
    n = a.shape[1]
    z = np.zeros((4,n),"f")
    lib.decisions(f.ctypes.data,a.ctypes.data,n,z.ctypes.data)
    return z


def exact(w,a):
    x = a[:10].T.astype(float)
    i,r,o = field.unpack(w,16,10)
    h = np.zeros((len(x),16))
    for v in x.T:
        h = np.maximum(h@r.T+v[:,None]*i,0)
    return (h@o.T).argmax(1)


def unpack_stagger(job):
    off = 0
    parts = []
    for p,m,n in job.idx:
        for _ in range(n):
            g = job.x[off:off+16*(16+3*m)].reshape(-1,16).T
            off += 16*(16+3*m)
            for j in range(3*m):
                a = np.c_[g[:,:10],g[:,10+j//m],g[:,13+j//m]]
                a[:,p] = g[:,16+j]
                parts.append(a[a[:,11]>0])
    assert off==job.x.size
    v = np.concatenate(parts)
    return padded(v[:,:10],v[:,10],v[:,11])


def check():
    environment()
    pin()
    g = rng(5410001)
    n = 1<<20
    u = (g.integers(1<<23,size=(2,n)).astype("f")+.5)*2.**-23
    u[0,:2] = [2.**-24,1-2.**-24]
    z = np.empty_like(u)
    assert u.dtype==np.float32
    lib.check_pair(u.ctypes.data,z.ctypes.data,n)
    r = np.sqrt(-2*np.log(u[0].astype(float)))
    phi = u[1].astype(float)*(2*np.pi)
    err = np.abs(z-r*np.stack([np.cos(phi),np.sin(phi)]))
    print("Box-Muller vs float64 max, rms, means, variance",err.max(),np.sqrt(np.mean(err**2)),z.mean(1),z.var(1))
    assert err.max()<2e-6
    ws = models()
    state = g.bit_generator.random_raw(32)
    count = total = bad = ranks = 0
    for n in [16,256,512,1024,8192]:
        for mode in [3,4]:
            a = np.empty((11,n),"f")
            start = state.copy()
            Job("build",mode,a,n).run(ws[0],state)
            t = np.argsort(-a[:10],kind="stable",axis=0)[1]
            np.testing.assert_array_equal(t,a[10])
            ranks += n
            for w in [ws[j] for j in [0,4,8,11,14,17,24,25,26,35]]:
                out = infer(w,a)
                np.testing.assert_array_equal(t,out[3])
                np.testing.assert_array_equal(out[0],out[1])
                np.testing.assert_array_equal(out[0],out[2])
                bad += np.count_nonzero(out[0]!=exact(w,a))
                total += n
                same = (out[0]==t).sum()
                for tile in [4,8,16]:
                    assert Job("bank",0,a,n,tile=tile).run(w,state)[3]==same
                    if n<=512:
                        cp = start.copy()
                        assert Job("fresh",5 if mode==3 else 1,None,n,tile=tile).run(w,cp)[3]==same
                        np.testing.assert_array_equal(state,cp)
                    count += 1
    print("self agreement",count,"ranks",ranks,"FP32 vs FP64 argmax drift",bad,total)
    assert bad/total<.001
    ties = np.zeros((11,16),"f")
    ties[0,1] = ties[1,1] = ties[9,1] = 1
    np.testing.assert_array_equal(infer(np.zeros(432),ties),np.vstack((np.zeros((3,16)),np.ones(16))))
    print("first-index ties checked")
    w = ws[24]
    maxdiff = {}
    def check_value(name,y,ref,tolerance=0):
        e = abs(float(y)-float(ref))
        maxdiff[name] = max(maxdiff.get(name,0),e)
        assert e<=tolerance, (name,e)
    for cap in LADDER+JOINT:
        jobs = {j.name:j for j in cases(cap)}
        if cap in LADDER:
            j = jobs["rivals"]
            ref,work = rivals.estimate(w,cap)
            for f in ["rivals","generated"]:
                z = jobs[f].run(w,state)
                check_value(f,z[3],ref,1e-12)
                assert work==z[4]
            cp = np.zeros_like(j.x)
            replace(j,mode=13,x=cp).run(w,state)
            np.testing.assert_array_equal(cp,j.x)
            for name in ["switch","mass","uniform"]:
                if name in jobs:
                    f = jobs[name]
                    ref,cost = strata.estimate(w,cap,rule=name)
                    check_value(name,f.run(w,state)[3],ref)
                    assert cost==f.paid
            f = jobs["stagger"]
            a = unpack_stagger(f)
            chk = Job("expanded",2,a,a.shape[1]).run(w,state)
            check_value("stagger-vs-flat",f.run(w,state)[3],chk[3],.001)
            if "switch" in jobs:
                check_value("switch-vs-flat",jobs["switch"].run(w,state)[3],jobs["unshared"].run(w,state)[3],.001)
        else:
            j = jobs["joint"]
            n = cap//2160000
            x,idx,q = ci.histories(n,"joint",rng(5412000,0,n))
            out = refine.sweep(field.unpack(w,16,10),x,idx,ci.H,cap-j.paid)
            used = np.count_nonzero(out[:,3])
            z = replace(j,mode=10).run(w,state)
            assert z[4]==j.paid+out[:,3].sum() and z[5]==used
            check_value("joint",z[3],out[:used,:3].sum()/used,1e-12)
            y = ci.eight(w[None],x,idx,q,rng(5412000,1,n)).mean()
            for name in ["eight","flat8"]:
                f = jobs[name]
                check_value(name+"-vs-published64",f.run(w,state)[3],y,.001)
            f = jobs["shift"]
            ref = ci.shift(w[None],n,rng(5412000,2,n))[0]
            check_value("shift-vs-published64",f.run(w,state)[3]/f.valid,ref,.001)
        for f in jobs.values():
            if f.mode in (0,2):
                t = np.argsort(-f.x[:10,:f.valid],kind="stable",axis=0)[1]
                mismatches = (t!=f.x[10,:f.valid]).sum()
                if mismatches: print("FP32 cast rank drift",cap,f.name,mismatches,f.valid)
            print("schema",cap,f.name,f.valid,f.paid,f.padded,
                  digest(f.x) if f.x is not None else "regenerate",f.x.nbytes if f.x is not None else 0)
    print("maximum scalar differences",maxdiff)
    print("PASS equivalence")
    

def calibrate():
    core,_ = pin()
    g = rng(5410010)
    state = g.bit_generator.random_raw(32)
    configurations = [(m,k) for m in (0,1,5,2) for k in (4,8,16)]
    sizes = 128 << np.arange(15)
    samples = np.empty((len(sizes),15,len(configurations),3))
    picks = {}
    print("modes 0 bank, 1 archive libmvec, 5 reduced Box-Muller, 2 weighted",configurations)
    for i,n in enumerate(sizes):
        a = np.empty((12,n),"f")
        w = g.normal(size=432)*.2
        Job("build",3,a,n).run(w,state)
        a[11]=1/n
        jobs = [Job("test",m,a,n,tile=k) for m,k in configurations]
        reps = max(1,4096//n)
        for j in jobs: j.run(w,state)
        for r in range(samples.shape[1]):
            w = g.normal(size=432)*.2
            for c in g.permutation(len(jobs)):
                samples[i,r,c] = jobs[c].run(w,state,reps)[:3]
        med = np.median(samples[i,:,:,0],0)/n
        best = [int(np.argmin(med[a:b])+a) for a,b in [(0,3),(3,9),(3,6),(9,12)]]
        picks[int(n)] = [configurations[j] for j in best]
        print("tune",n,med.round(3),picks[int(n)],"legacy/new",round(med[best[2]]/med[best[1]],3))
    np.savez_compressed(D/"calibration.npz",sizes=sizes,configs=configurations,t=samples,core=core)
    (D/"picks.json").write_text(json.dumps(picks,indent=1)+"\n")


def options(n):
    return choices[min(choices,key=lambda k: abs(np.log(n/k)))]


def params():
    global choices
    choices = {int(k):v for k,v in json.loads((D/"picks.json").read_text()).items()}


def make_bank(n,w,state):
    a = np.empty((11,n),"f")
    Job("build",3,a,n).run(w,state)
    return a


def sampled(bank,n,arm):
    pos = ["bank","fresh","legacy"].index(arm)
    m,k = options(n)[pos]
    return Job(arm+str(n),m,bank if pos==0 else None,n,tile=k)


def write_raw(path,**kw):
    with open(path.with_suffix(".tmp"),"wb") as f:
        np.savez_compressed(f,**kw)
    path.with_suffix(".tmp").replace(path)


def round_up(x):
    return int(16*np.ceil(x/16))


def grid_sizes(cap):
    factors = ([.5,.75,1,1.25,1.75,2.4,3.25,4.5,6.5] if cap in LADDER
               else [.5,1,1.5,2.75,5,8,12,18,26])
    sizes = {round_up(cap/2880*f) for f in factors}
    if cap in LADDER[:4]:
        sizes.update([4096,8192,16384,32768,65536])
    return sorted(sizes)


def extra(j,cap):
    target = TMP / f"{j.name}{cap}.bin"
    j.x.tofile(target)
    path = str(target).encode()
    return Job("raw"+j.name,11 if j.mode==6 else 14,path,j.n,j.x.size if j.mode==6 else cap)


def record(cap,wset,g,state,core,peers,blocks,seed,file):
    pool = cases(cap,seed)
    jobs = []
    by_name = {j.name:j for j in pool}
    for j in pool:
        if j.mode in (0,2):
            j.tile = options(j.n)[0 if j.mode==0 else 3][1]
        jobs.append(j)
        if j.name in ("switch","rivals"):
            jobs.append(extra(j,cap))
        if j.name=="switch": jobs.append(Job("npz",-1,None,0))
    sizes = grid_sizes(cap)
    for n in sizes:
        a = make_bank(n,wset[0],state)
        jobs += [sampled(a,n,arm) for arm in ("fresh","bank")]
    nominal = round_up(cap/2880)
    jobs.append(sampled(None,nominal,"legacy"))
    bank = make_bank(nominal,wset[0],state)
    jobs.append(Job("prelabel",3,bank,nominal))
    # A fixed-size throughput control at both ends of every randomized block.
    anchor = sampled(make_bank(4096,wset[0],state),4096,"bank")
    timing = np.empty((len(wset),blocks,len(jobs),6))
    order = np.empty((len(wset),blocks,len(jobs)),np.int16)
    control = np.empty((len(wset),blocks,2,3))
    durations = []
    def invoke(j,w):
        if j.mode==-1:
            strata.layout.cache_clear()
            before = time.thread_time_ns()
            start = time.perf_counter_ns()
            grid,n,_ = strata.layout(cap,"switch")
            z = Job("switch",6,grid,n).run(w,state)
            z[0] = time.perf_counter_ns()-start
            z[1] = 0
            z[2] = time.thread_time_ns()-before
            return z
        return j.run(w,state)
    for j in jobs:
        z = invoke(j,wset[0])
        if j.name.startswith("raw") or j.name=="npz":
            ref = "switch" if j.name=="npz" else j.name[3:]
            assert z[3]==by_name[ref].run(wset[0],state)[3]
    sequence = []
    for b in range(blocks):
        begin = power()
        start = time.perf_counter()
        sequence.append(g.permutation(len(wset)))
        for m in sequence[-1]:
            w = wset[m]
            order[m,b] = g.permutation(len(jobs))
            control[m,b,0] = anchor.run(w,state)[:3]
            for k in order[m,b]:
                z = invoke(jobs[k],w)
                assert np.isfinite(z).all() and z[0]>0 and int(z[10])%4096==core
                timing[m,b,k] = z[[0,1,2,4,5,10]]
            control[m,b,1] = anchor.run(w,state)[:3]
        ticks = power()-begin
        occupancy = 1-ticks[:,1]/np.maximum(1,ticks[:,0])
        durations.append([time.perf_counter()-start,*occupancy[peers]])
    names = [j.name for j in jobs]
    details = np.array([[j.mode,j.tile,j.n,j.valid,j.paid,j.padded] for j in jobs])
    assert len(set(names))==len(names)
    write_raw(file,t=timing,names=names,meta=details,sizes=sizes,anchor=control,order=order,
              seq=sequence,core=core,peers=peers,load=durations,seed=seed,cap=cap)
    med = np.median(timing[...,0],(0,1))/1000
    print(cap,"us",dict(zip(names[:len(jobs)-len(sizes)*2-2],med[:len(jobs)-len(sizes)*2-2].round(2).tolist())),
          "nominal bank/fresh/legacy",*[round(float(med[names.index(a+str(nominal))]),3) for a in ("bank","fresh","legacy")],
          "seconds",round(float(np.sum(durations,axis=0)[0]),2),"cpu",round(time.process_time(),1),flush=True)


def series(which,blocks):
    params()
    old = -1
    if which=="repeat":
        with np.load(D/"main900000.npz") as z: old=int(z["core"])
    core,peers = pin(old)
    repeat = int(which=="repeat")
    g = rng(5413000+2000*repeat)
    s = g.bit_generator.random_raw(32)
    ws = models()
    if which=="pilot":
        g = rng(5410011)
        s = g.bit_generator.random_raw(32)
        ws = g.normal(size=(2,432))*.2
    print("series",which,"models",len(ws),digest(ws),"blocks",blocks)
    order = g.permutation(LADDER+JOINT if which!="pilot" else [900000,230400000,138240000])
    for cap in order:
        target = (TMP if which=="pilot" else D)/f"{which}{cap}.npz"
        record(int(cap),ws,g,s,core,peers,blocks,5412000+10*repeat,target)
    print("done",which,os.getloadavg())


def pilot():
    series("pilot",1)


def main():
    series("main",7)


def repeat():
    series("repeat",5)


if __name__=="__main__":
    start = time.process_time()
    globals()[sys.argv[1]]()
    print("cpu",time.process_time()-start,"peak KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
