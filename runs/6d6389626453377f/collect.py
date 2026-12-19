"""Ordered cohorts and blinded blocks for the preregistered training comparisons."""
import argparse
import time

from study import *

FIRST,LIMIT = 1610000,1642768
PREDICTORS = ["small input","small readout","weak self","gate angle","forgotten v",
              "prior one","both","uniform switch"]


def forecasts(z):
    i=np.arange(len(z["seed"]))
    p,k=z["p"],z["k"]
    j=1-k
    arm=z["arm"]
    w,m,v=z["duo"][i,arm].transpose(1,0,2)
    A=p*w[i,j]
    B=p*w[i,k]
    D=p*(w[i,8+j]-w[i,6+j])
    E=p*(w[i,8+k]-w[i,6+k])
    r=w[i,2+3*j]
    U=w[i,3+j]
    side=sides(w)
    S=(side==p)&(A>0)&(B>0)
    tau=-r-U*B/np.where(A==0,np.nan,A)
    def ratio(h):
        return np.sqrt(z["tail"][i,arm,8+h]/np.maximum(v[i,8+h],1e-300))
    keep=np.where(S,p,0)
    pred=[]
    for flag in (A<.25,abs(D)<1.21,r>2*A+.10,tau>=1,ratio(j)<.025,np.zeros(len(i),bool)):
        pred.append(np.column_stack([keep,np.where(flag,0,keep)]))
    pred.extend([np.zeros_like(pred[0]),np.column_stack([p,0*p])])
    return dict(A=A,B=B,D=D,E=E,r=r,tau=tau,S=S,T=S&(A<.25),side=side,
                ratioj=ratio(j),ratiok=ratio(k),prior=np.stack(pred,axis=1).astype(np.int8))


def screen(root,n):
    tic=time.process_time()
    chosen=[]
    for left in range(FIRST,LIMIT,256):
        seeds=np.arange(left,left+256)
        starts=np.stack([tiny.initial(int(s)) for s in seeds])
        weak,_=design(starts)
        mask=(weak[:,0]==0)!=(weak[:,1]==0)
        chosen.extend(zip(seeds[mask],starts[mask],weak[mask]))
        if len(chosen)>=n:
            break
    assert len(chosen)>=n
    print("scan",FIRST,left+255,"eligible",len(chosen),"take",n,flush=True)
    build()
    z=stack(list(paired(lambda arg:prefix(*arg),chosen[:n])))
    z.update(forecasts(z))
    np.savez(root/"panel.npz",**z)
    print("frozen seeds",z["seed"][[0,-1]],"cpu",time.process_time()-tic,"U/D",np.bincount(z["arm"]),
          "S,T",z["S"].sum(),z["T"].sum(),"predicted signed changes",
          (z["prior"][...,0]!=z["prior"][...,1]).sum(0))
    print("panel",digest(*z.values()),"pred",digest(z["prior"]),flush=True)
    return z


def extend(row,names,num):
    state=row["final"][[ARMS.index(h) for h in names]].copy()
    rng=np.random.default_rng(0)
    rng.bit_generator.state=json.loads(str(row["last"]))
    steps=32768 if num==1 else 65536
    release=np.zeros((len(names),2),np.int32)
    path=np.empty((CHUNK,len(names),10))
    snap=[]
    for t in range(END,steps,CHUNK):
        tiny._kernel()(t,CHUNK,len(names),rng.standard_normal((CHUNK,2,BATCH)),state,path,release)
        if t+CHUNK in (20480,24576,28672,32768,49152,65536):
            snap.append(state[:,0].copy())
    if not np.isfinite(snap).all():
        raise ArithmeticError("nonfinite recovery")
    return dict(seed=row["seed"],probes=np.stack(snap),final=state,
                last=json.dumps(rng.bit_generator.state))


def load_block(root,mode,left):
    return dict(np.load(root/f"{mode}-{left:04}.npz"))


def collect(root,mode,start,stop):
    z=dict(np.load(root/"panel.npz"))
    assert 0<=start<stop<=len(z["seed"]) and start%16==stop%16==0
    build()
    for left in range(start,stop,16):
        path=root/f"{mode}-{left:04}.npz"
        if path.exists():
            raise FileExistsError(path)
        tic=time.process_time()
        if mode=="follow":
            block=load_block(root,"main",left)
            def trial(b):
                return extend(parts(block,b),CORE,1)
        elif mode=="alt":
            from independent import repeat
            def trial(b):
                return repeat(parts(z,left+b))
        else:
            def trial(b):
                return run(parts(z,left+b))
        out=stack(list(paired(trial,range(16))))
        np.testing.assert_array_equal(out["seed"],z["seed"][left:left+16])
        np.savez(path,**out)
        print(path.name,digest(*out.values()),"cpu",round(time.process_time()-tic,3),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("screen","main","alt","follow"))
    cli.add_argument("stop",type=int)
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--root",type=Path,default=ROOT)
    arg=cli.parse_args()
    arg.root.mkdir(parents=True,exist_ok=True)
    if arg.mode=="screen":
        screen(arg.root,arg.stop)
    else:
        collect(arg.root,arg.mode,arg.start,arg.stop)
