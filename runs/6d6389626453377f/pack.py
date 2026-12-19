"""Archive the original endpoint weights, selected trajectory snapshots and independent counts."""
import argparse
import time
from check import quality
from collect import *
from route import ROUTES


def load(root,kind):
    data=[]
    for i,f in enumerate(sorted(root.glob(kind+"-*.npz"))):
        assert f.name==f"{kind}-{16*i:04}.npz"
        data.append(dict(np.load(f)))
    return {k:np.concatenate([b[k] for b in data]) for k in data[0]}


def exact(w):
    flat=w.reshape(-1,10)
    out=np.array([quality(x) for x in flat]).reshape(w.shape[:-1]+(3,))
    y=out[...,0].astype(np.int8)
    np.testing.assert_array_equal(y,sides(w))
    return dict(y=y,tie=out[...,1],acc=out[...,2])


def verify_prefix(z):
    assert len(np.unique(z["seed"]))==len(z["seed"]) and (np.diff(z["seed"])>0).all()
    assert np.all((z["weak"][:,0]==0)!=(z["weak"][:,1]==0))
    for key,value in forecasts(z).items():
        np.testing.assert_array_equal(z[key],value)
    i=np.arange(len(z["seed"]))
    cut=z["duo"][i,z["arm"],0]
    np.testing.assert_array_equal(exact(cut)["y"],z["side"])
    return digest(*z.values())


def save(root,kind,out):
    file=root/(kind+".npz")
    np.savez_compressed(file,**out)
    print(kind,len(out["seed"]),"archive digest",digest(*out.values()),"bytes",file.stat().st_size,flush=True)


def pack(root,dest,mode):
    tic=time.process_time()
    p=dict(np.load(root/"panel.npz"))
    raw=load(root,mode)
    n=len(raw["seed"])
    idx=np.flatnonzero(p["T"])[:n] if mode=="route" else np.arange(n)
    np.testing.assert_array_equal(raw["seed"],p["seed"][idx])
    names=dict(main=ARMS,alt=ALT,route=ROUTES,follow=CORE)[mode]
    w=raw["final"] if mode=="route" else raw["final"][:,:,0]
    assert np.isfinite(w).all() and np.isfinite(raw["probes"]).all()
    data=dict(seed=raw["seed"],names=np.array(names),w=w,**exact(w))
    if mode=="main":
        assert n==len(p["seed"])
        print("prefix agreement",verify_prefix(p),flush=True)
        save(dest,"prefix",p)
        for col in "jk":
            for h in (64,512):
                a,b=names.index("T"+col),names.index(col+str(h))
                at=PROBES[:-1]<=CUT+h
                np.testing.assert_array_equal(raw["probes"][:,at,a],raw["probes"][:,at,b])
        print("all pulses exact through restoration at sampled steps",flush=True)
        core=[names.index(m) for m in CORE]
        data.update(mom=raw["final"][:,core,1:],last=raw["last"])
    if mode=="route":
        data.update(shadow=raw["shadow"])
    if mode=="alt":
        data.update(scale=raw["scale"],random=raw["random"],events=raw["events"],
                    at_event=raw["at_event"])
        for k,value in exact(raw["random"]).items():
            data["random_"+k]=value
    if mode in ("main","alt"):
        labels=sides(raw["probes"])
        trace=[k for k in TRACE if k in names]
        data.update(grid=labels,trace=np.array(trace),
                    probes=raw["probes"][:,:,[names.index(k) for k in trace]])
        stats=raw["stats"]
        assert np.isfinite(stats).all() and stats[:,:,4].max()<1e-10
    else:
        data["probes"]=raw["probes"]
        data["grid"]=sides(raw["probes"])
    if mode=="follow":
        np.testing.assert_array_equal(data["w"],data["probes"][:,-1])
    else:
        data.update(stats=raw["stats"])
    if mode=="route":
        other=np.load(dest/"main.npz")
        ref=other["w"][idx][:,[ARMS.index(v) for v in ("N","Tj")]]
        np.testing.assert_array_equal(w[:,[0,len(names)//2]],ref)
        assert data["stats"][:,:,3].max()<1.e-10
    save(dest,mode,data)
    print("exact endpoints",data["y"].size,"cpu",time.process_time()-tic,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",nargs="+",choices=("main","alt","route","follow"))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--dest",type=Path,default=HERE)
    arg=parser.parse_args()
    for m in arg.mode:
        pack(arg.root,arg.dest,m)
