"""Post-score checks of invariance, tail influence and exact count denominators."""
import json
import numpy as np
from base import ROOT, read


def cosine(x):
    return x[...,2]/np.sqrt(x[...,0]*x[...,1])


def span(label,x):
    print(label,"mean",x.mean(),"negative",np.sum(x<0),"quantiles",np.quantile(x,[0,.05,.5,.95,1]))


def inspect(a,c):
    n = len(a["Tenergy"])
    for j,label in enumerate(("V","T")):
        key = f"comp/128/{label}/"
        actual = a[key+"actual"]
        raw = a["prior/raw"][:,-1,j,3]
        pred = a["prior/H"][:,-1,j,3]
        gauged = a[key+"gauge"]
        span(label+" initial force",raw)
        span(label+" native",actual[:,3])
        span(label+" gauge removed",cosine(actual[:,:3]-gauged[:,:3]))
        span(label+" logit",a[key+"logits"][:,3])
        print(label,"native positive initial, negative final",np.sum((raw>0)&(actual[:,3]<0)))
        print(label,"largest blind miss",abs(pred-actual[:,3]).argmax(),abs(pred-actual[:,3]).max())
        print(label,"forecast and outcome",json.dumps(np.column_stack([raw,pred,actual[:,3],
            c["guess"][:,:,j,3],c["actual"][:,:,j,3]]).round(7).tolist(),separators=(",",":")))
    pairs = []
    for i in range(n):
        w = read("trial2_",i)["states"][-1,[6,7,19,20],:,0]
        x,y,s,t = w[:,0]-w[:,1]
        pairs.append([u@v/(np.linalg.norm(u)*np.linalg.norm(v)) for u,v in ((x,y),(s,t))])
    for col,label in enumerate(("V","T")):
        span(label+" unscaled weight",np.array(pairs)[:,col])
    for k in ("smooth","jump","prob","H","blind","scalar"):
        path = "128/forecast/"+k
        e = a[path+"/error"]
        shift = np.argsort(e[:,0])[::-1]
        cnt = a[path+"/count"]
        print(k,"pooled logit MSE vs zero",e[:,0].sum()/e[:,1].sum(),"median within-start",
              np.median(e[:,0]/e[:,1]),"worst 3 starts",shift[:3],"share of SSE",
              e[shift[:3],0].sum()/e[:,0].sum())
        print(k,"all / wrong / fix / harm, iid rows",n*16384,"hits, actual, predicted",
              np.rint(cnt[:,[0,3,4]].sum(0)*np.array([8192,16384,16384])[:,None]).astype(int))
    print("min V/Z",np.argsort(a["128/V/D/Z"])[:3],np.sort(a["128/V/D/Z"])[:3])
    for k in ("A","R","O","F","H9","V","I","E","B","Q","C"):
        y = a["128/actual/"+k+"/count"]
        print(k,"actual all/wrong flips",np.rint(y[:,4,:2].sum(0)*16384).astype(int))
    b = a["rare"].sum(0)
    print("panel and tail counts",b[:,[0,4,5,6,7]].astype(int))
    print("tail rate versus full",b[1,4:]/b[1,0]/(b[0,4:]/b[0,0]))


if __name__=="__main__":
    with np.load(ROOT/"evidence.npz") as a,np.load(ROOT/"cross.npz") as c:
        inspect(a,c)
