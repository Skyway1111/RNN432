"""Prefix/suffix acquisition. Files and hashes are per stage, keyed on absolute seed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time
import numpy as np

from trial import ROOT,TMP,TAPS,AGE,DIAG,prefix,acquire,order,eligible,geom,compile_trial,read_state,specs


def digest(paths):
    h=hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode()+b"\0"+path.read_bytes())
    return h.hexdigest()


def seal(folder,pattern):
    files=sorted(folder.glob(pattern))
    print(len(files),pattern,digest(files),flush=True)


def generate(folder,seeds,workers):
    import torch
    torch.set_num_threads(1)
    from az import tiny
    tiny._kernel()
    ws=[tiny.initial(int(s)) for s in seeds]
    with ThreadPoolExecutor(workers) as pool:
        raw=np.stack(list(pool.map(prefix,ws,list(seeds))))
    for j,age in enumerate(AGE):
        states=order(raw[:,j])
        ok=eligible(states)
        print("age",age,"eligible",ok.sum(),"/",len(ok),"opposite",(states[:,0,0]*states[:,0,1]<0).sum(),flush=True)
        np.savez(folder/f"pre{age}.npz",seeds=seeds,eligible=ok,raw=raw[:,j])
        if len(seeds)<40:
            print("development",age,"mean widths",geom(states[ok,0])[6].mean(0))
    seal(folder,"pre*.npz")


def sample(folder,age):
    with np.load(folder/f"pre{age}.npz") as data:
        ok=data["eligible"]
        return data["seeds"][ok],order(data["raw"][ok])


def observe(folder,workers,lo=0,hi=10000,taps=TAPS):
    compile_trial()
    for age in AGE:
        seeds,states=sample(folder,age)
        def trial(pair):
            seed,state=pair
            return acquire(state,seed,age,taps,check=True)
        start=time.process_time()
        for start_i in range(lo,min(hi,len(seeds)),16):
            end_i=min(start_i+16,hi,len(seeds))
            sl=slice(start_i,end_i)
            with ThreadPoolExecutor(workers) as pool:
                raw,meta,track=map(np.array,zip(*pool.map(trial,zip(seeds[sl],states[sl]))))
            np.savez(folder/f"post{age}_{start_i:04}.npz",seeds=seeds[sl],raw=raw,meta=meta,track=track)
            print("post",age,start_i,end_i,"CPU",round(time.process_time()-start,2),flush=True)
            if folder.name=="dev":
                print("development mean widths")
                print(" ".join(specs(age)))
                print(np.round(geom(read_state(raw)[:,:,:,0])[6].mean((0,-1)),4))
                print("checks",np.max(meta,0),raw[...,30+DIAG.index("invalid")].max())
        seal(folder,f"post{age}_*.npz")


def load_observed(folder,age):
    files=sorted(folder.glob(f"post{age}_*.npz"))
    arrays=[]
    for path in files:
        with np.load(path) as f:
            arrays.append([f[k] for k in ("seeds","raw","meta")])
    seeds,raw,meta=map(np.concatenate,zip(*arrays))
    target,_=sample(folder,age)
    assert np.array_equal(target,seeds)
    return raw,meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pre","post","dev","forecast"])
    p.add_argument("--folder",default="held")
    p.add_argument("--n",type=int,default=384)
    p.add_argument("--lo",type=int,default=0)
    p.add_argument("--hi",type=int,default=10000)
    p.add_argument("--threads",type=int,choices=[1,2],default=2)
    p.add_argument("--base",type=int,default=2301000)
    opt=p.parse_args()
    dev=opt.stage=="dev"
    folder=TMP/("dev" if dev else opt.folder)
    folder.mkdir(parents=True,exist_ok=True)
    start=time.process_time()
    if dev or opt.stage=="pre":
        base=2300000 if dev else opt.base
        generate(folder,np.arange(opt.n)+base,opt.threads)
    if dev or opt.stage=="post":
        observe(folder,opt.threads,opt.lo,opt.hi)
    if opt.stage=="forecast":
        from drift import predict
        for age in AGE:
            seeds,states=sample(folder,age)
            res=predict(states,age)
            np.savez(folder/f"forecast{age}.npz",seeds=seeds,**res)
            print("forecast",age,len(seeds),round(time.process_time()-start,3),flush=True)
        seal(folder,"forecast*.npz")
    print("total CPU",round(time.process_time()-start,3),flush=True)


if __name__=="__main__":
    main()
