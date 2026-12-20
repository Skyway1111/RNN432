"""Post hoc: match the two leading logits' gap and dissect maximum-position errors."""
import sys,time
import numpy as np
from az.panel import choices
from az.learner import advance
from study import HERE,load,cost,rng,digest
from probe import logits,panels,rms,O
from inference import Bands,scores

LABELS=("native8192","native10240","joint10240","refit10240","gap10240","native24576")

def spread(w,x):
    z=logits(w.astype(float),x)
    return rms(np.diff(np.partition(z,-2)[:,-2:],axis=1))

def run(z,i):
    x=panels(i)[0][0]
    u=z["release"][i].copy()
    r=np.array([spread(v,x) for v in u[:,0]])
    factor=r[-1]/r
    u[:,0,O]*=factor[:,None]
    fit=np.array([spread(v,x) for v in u[:,0]])
    assert np.max(abs(fit/r[-1]-1))<1e-5
    x=np.random.default_rng(5658600+i).normal(size=(16384,10))
    hold=np.array([spread(v,x) for v in u[:,0]])
    a,truth=choices(u[:,0],x)
    b,_=choices(z["release"][i,:,0],x)
    changed=np.sum(a!=b,axis=-1)
    g=rng(i,2)
    for t in range(8192,10240,128):
        batch=g.standard_normal((128,10,1024),dtype="f")
        for state in u[:2]:
            advance(state,t,batch)
    u[2,0]=z["native"][i,19,2]
    w=np.stack([z["native"][i,15],z["native"][i,19],z["fork"][i,6],z["fork"][i,7],
                u[:,0],z["native"][i,47]])
    out,_=choices(w,x)
    peak=x.argmax(1)
    group=np.where(peak==9,0,np.where(truth==9,1,2))
    hits=out==truth
    maximum=out==peak
    ranks=np.stack([hits,maximum,~(hits|maximum)],-1).mean(-2)
    contributions=np.stack([(hits*(group==k)).mean(-1) for k in range(3)],-1)
    np.testing.assert_allclose(contributions.sum(-1),ranks[...,0])
    return dict(ranks=ranks,parts=contributions,fit=fit,hold=hold,changed=changed,
                factors=factor,objective=r[-1],final=w[4])

def report(data,z):
    b=Bands(len(data["ranks"]))
    print("Post hoc, native O multiplied to match ordinary RMS gap between top two logits.")
    print("Held 16384 iid PCG64 5658600+i, same ordinary +2048 stream. n",len(data["ranks"]))
    print("Multiplier means",data["factors"].mean(0),"max relative fit discrepancy",
          np.abs(data["fit"]/data["objective"][:,None]-1).max(),"validation means",data["hold"].mean(0),
          "validation choices changed by float rounding",data["changed"].sum())
    for j,name in enumerate(LABELS):
        v=data["ranks"][:,j]
        print(name,"E,H,I means hit, picked largest, picked lower",v.mean(0))
        for k in [1,2]:
            d=v[:,0]-v[:,k]
            q=data["parts"][:,j,0]-data["parts"][:,j,k]
            print(["","E-H","E-I"][k],b.point(d[:,0]),"reduction in max and lower errors",
                  b.point(-d[:,1]),b.point(-d[:,2]),"hit gain from last position max, second, lower",
                  *[b.point(x) for x in q.T])
    v=data["ranks"][:,:,:,0]
    print("Matched minus native E-H gain",b.point((v[:,4,0]-v[:,4,1])-(v[:,1,0]-v[:,1,1])))
    print("Stored gap W",digest(data["final"]))

if __name__=="__main__":
    z=load(HERE/"data.npz")
    path=HERE/"gap.npz"
    if sys.argv[1]=="report":
        report(load(path),z)
    elif sys.argv[1]=="check":
        start=time.process_time()
        a=run(z,0)
        print(a["fit"],a["hold"],"CPU per trio",time.process_time()-start)
        cost()
    else:
        data=[]
        for i in range(int(sys.argv[1])):
            data.append(run(z,i))
            if (i+1)%10==0:
                print(i+1,flush=True)
                cost()
        np.savez(path,**{k:np.array([p[k] for p in data]) for k in data[0]})
        cost()
