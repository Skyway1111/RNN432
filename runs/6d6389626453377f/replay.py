"""Recount archived endpoints or independently regenerate registered blocks."""
import argparse
import tempfile
import time

from collect import *
from route import collect_route,compile_route,route
from pack import pack
from independent import repeat,collect_alternate,scale


def local_checks(z,data):
    n=len(data["seed"])
    i=np.arange(n)
    a=z["arm"][:n]
    k=z["k"][:n]
    start=z["duo"][i,a,0]
    trace=data["trace"].tolist()
    first=lambda key:data["probes"][:,0,trace.index(key)]
    native=first("N")
    for key,u in (("j",1-k),("k",k)):
        updated=first("T"+key)
        relevant=np.zeros_like(native,dtype=bool)
        relevant[i,6+u]=relevant[i,8+u]=True
        np.testing.assert_array_equal(native[~relevant],updated[~relevant])
        full=np.linalg.norm(native-start,axis=1)
        edited=np.linalg.norm(updated-start,axis=1)
        assert np.max(abs(np.linalg.norm(first("D"+key)-start,axis=1)-full))<1e-11
        if "L"+key in trace:
            assert np.max(abs(np.linalg.norm(first("L"+key)-start,axis=1)-edited))<1e-11
        if "Q"+key in trace and "X"+key in trace:
            err=abs((first("Q"+key)-native)+(first("X"+key)-updated)).max()
            print("full first-step off-column exact, split sum discrepancy",key,err)
            assert err<1e-11


def count(root=HERE):
    z=dict(np.load(root/"prefix.npz"))
    for k,value in forecasts(z).items():
        np.testing.assert_array_equal(z[k],value)
    print("prefix",len(z["seed"]),"T",z["T"].sum(),"predictions",digest(z["prior"]))
    for mode in ("main","alt","route","follow"):
        path=root/(mode+".npz")
        if not path.exists():
            continue
        data=dict(np.load(path))
        n=len(data["seed"])
        indices=np.flatnonzero(z["T"])[:n] if mode=="route" else np.arange(n)
        y=sides(data["w"])
        p=z["p"][indices]
        np.testing.assert_array_equal(data["seed"],z["seed"][indices])
        np.testing.assert_array_equal(y,data["y"])
        print(mode,"independent integer count",y.size,digest(*data.values()))
        print("arm, forecast sole winner, bilateral")
        print(" ".join(f"{name} {(col==p).sum()}/{(col==0).sum()}" for name,col in zip(data["names"],y.T)))
        if mode=="alt":
            np.testing.assert_array_equal(data["random_y"],sides(data["random"]))
            np.testing.assert_array_equal(data["scale"],np.array([scale(seed) for seed in data["seed"]]))
            print("two randomized-scale counts",(data["random_y"]==p[:,None]).sum(0))
        if mode in ("main","alt"):
            local_checks(z,data)
            a,b=[data["names"].tolist().index(t) for t in ("Tj","Tk")]
            positive=(y[:,a]==p)&(y[:,b]==0)
            print("ordered switch total/on T/remainder",positive.sum(),positive[z["T"][indices]].sum(),
                  positive[~z["T"][indices]].sum())
            print("matched movement maximum absolute error",data["stats"][:,:,4].max())


def stock_only(row):
    """Tj and Tk via plain az.tiny. No calling study.fork, route or study.run."""
    k,a=int(row["k"]),int(row["arm"])
    state=np.tile(row["duo"][a],(3,1,1))
    for mode,i in enumerate((1-k,k),1):
        state[mode,2,6+i::2]=row["tail"][a,6+i::2]
    rng=suffix_rng(row)
    out=np.empty((CHUNK,3,10))
    release=np.zeros((3,2),np.int32)
    for t in range(CUT,END,CHUNK):
        tiny._kernel()(t,CHUNK,3,rng.standard_normal((CHUNK,2,BATCH)),state,out,release)
    return state


def quick(root=ROOT,n=4):
    """Fresh from seed. The --raw option works without the saved compressed archives."""
    meta=dict(np.load(root/"panel.npz"))
    eligible=np.flatnonzero(meta["T"])[:n]
    seeds=meta["seed"][:n]
    todo=np.union1d(np.arange(n),eligible)
    starts=np.stack([tiny.initial(int(s)) for s in meta["seed"][todo]])
    weak,_=design(starts)
    build()
    compile_route()
    def task(u):
        i=todo[u]
        row=prefix(meta["seed"][i],starts[u],weak[u])
        for field in row:
            np.testing.assert_array_equal(row[field],meta[field][i])
        block=load_block(root,"main",i//16*16)
        main=parts(block,i%16)
        expected=main["final"][[ARMS.index(k) for k in CORE]]
        np.testing.assert_array_equal(stock_only(row),expected)
        if i<n:
            fresh=run(row)
            for key,value in fresh.items():
                np.testing.assert_array_equal(value,main[key])
            for mode,fn in (("alt",lambda:repeat(row,check=i==0)),("follow",lambda:extend(fresh,CORE,1))):
                if (root/f"{mode}-0000.npz").exists():
                    ref=load_block(root,mode,0)
                    for key,value in fn().items():
                        np.testing.assert_array_equal(value,ref[key][i])
        if i in eligible and (root/"route-0000.npz").exists():
            ref=load_block(root,"route",0)
            pos=np.flatnonzero(eligible==i)[0]
            for key,value in route(row).items():
                np.testing.assert_array_equal(value,ref[key][pos])
        return i
    tic=time.process_time()
    ids=list(paired(task,range(len(todo))))
    print("bitwise independent prefix, plain stock-only N Tj Tk",meta["seed"][ids])
    print("all selected blocks exact",seeds,"first T",meta["seed"][eligible],"CPU",time.process_time()-tic)


def reproduce(root):
    counts={name:len(np.load(HERE/(name+".npz"))["seed"]) for name in ("main","alt","route","follow")
            if (HERE/(name+".npz")).exists()}
    screen(root,counts["main"])
    for name,n in counts.items():
        if name=="route":
            collect_route(root,0,n)
        elif name=="alt":
            collect_alternate(root,0,n)
        else:
            collect(root,name,0,n)
        pack(root,root,name)
        fresh=np.load(root/(name+".npz"))
        previous=np.load(HERE/(name+".npz"))
        for key in fresh:
            np.testing.assert_array_equal(fresh[key],previous[key])
        print(name,"reproduced",n)
    for key,value in np.load(root/"prefix.npz").items():
        np.testing.assert_array_equal(value,np.load(HERE/"prefix.npz")[key])
    count(root)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--raw",action="store_true")
    parser.add_argument("--rows",type=int,default=4)
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.all:
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            reproduce(Path(folder))
    elif args.raw:
        quick(n=args.rows)
    else:
        count()
