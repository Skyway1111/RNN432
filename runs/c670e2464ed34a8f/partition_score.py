"""Within-start comparison of projections in score space."""
import argparse
import numpy as np

from competition import AT,D,NAMES,report
from bridge import BRANCH,MODELS
from bridge_run import TMP,gather,seal
from score import Stat,agree


def analyze(folder,boot,save):
    report(folder)
    stat=Stat.__new__(Stat)
    stat.tests=[]
    compact={}
    effects={}
    for n in (3,10):
        pre=np.load(folder/f"splitpre{n}.npz")
        post=np.load(folder/f"splitpost{n}.npz")
        main=gather(folder,"post",D,n)
        base=gather(folder,"pre",D,n)
        seeds=pre["seeds"]
        stat.B=np.random.default_rng(2305001).multinomial(len(seeds),np.full(len(seeds),1/len(seeds)),size=boot)/len(seeds)
        R=slice(D,D*(D+1))
        w=main["obs"][:,1,AT,:,R]
        B=w[:,BRANCH.index("B")]
        actual=w[:,BRANCH.index("A")]-B
        Y=post["obs"][:,:,R]-B[:,None]
        pred=pre["pred"][:,:,R]
        ref=base["pred"][:,1,AT,MODELS.index("full"),R]
        counts=post["counts"]
        print("P9 exact logit-space contrasts, d16 n",n,"age 4096 +64")
        stat.mean("P9 pair energy n"+str(n),pre["norms"][:,0],**({"lo":.70} if n==3 else {"hi":.40}))
        F=2*(stat.B@counts[:,:,2])/(stat.B@(counts[:,:,0]+counts[:,:,1]))
        original=counts.sum(0)
        F=np.vstack([2*original[:,2]/(original[:,0]+original[:,1]),F])
        effects[n]=F
        for j,name in enumerate(NAMES):
            options={"lo":.5} if name=="pair" and n==3 else {"lo":.6} if name=="rest" and n==10 else {}
            stat.show(name+" F1",F[:,j],**options)
            stat.mse(name+" total R MSE",Y[:,j],actual)
            stat.mean(name+" total R sign",agree(Y[:,j],actual))
            if j<4 and not (j==2 and n==3):
                stat.mse(name+" forecast R MSE",pred[:,j],Y[:,j])
                stat.mean(name+" forecast R sign",agree(pred[:,j],Y[:,j]))
        if n==10:
            stat.show("P9 rest minus pair",F[:,3]-F[:,0],lo=.20)
            stat.show("P9 rest minus matched",F[:,3]-F[:,4],lo=.20)
            stat.div("P9 group+lower energy / rest",Y[:,1]**2+Y[:,2]**2,Y[:,3]**2,lo=1.5)
            stat.mean("P9 group dot lower",(Y[:,1]*Y[:,2]).sum(1),hi=0)
            stat.mse("P9 forecast group, lower",pred[:,1:3],Y[:,1:3],hi=.40)
            stat.mse("combined vs actual rest",Y[:,1]+Y[:,2],Y[:,3])
            stat.mean("group versus lower opposition",Y[:,1]*Y[:,2]<0.)
            norm=lambda h:np.linalg.norm(h,axis=1)
            cos=lambda u,v:(u*v).sum(1)/(norm(u)*norm(v)+1e-80)
            stat.mean("group versus lower cosine",cos(Y[:,1],Y[:,2]))
            stat.mean("forecast group vs lower cosine",cos(pred[:,1],pred[:,2]))
            stat.mean("forecast dot product sign",agree((Y[:,1]*Y[:,2]).sum(1),(pred[:,1]*pred[:,2]).sum(1)))
        else:
            stat.show("P9 pair minus rest",F[:,0]-F[:,3],lo=0)
            print("n3 analytic zero, actual max lower R movement",abs(Y[:,2]).max())
        stat.mse("sum 3 contributions vs full",Y[:,:3].sum(1),actual)
        stat.mse("sum forecasts vs full forecast",pred[:,:3].sum(1),ref)
        compact.update({f"{k}_{n}":v for k,v in dict(seeds=seeds,counts=counts,share=pre["norms"],
                        f=pred,y=Y,effect=actual).items()})
    stat.show("rest-pair interaction n10−n3",effects[10][:,3]-effects[10][:,0]-effects[3][:,3]+effects[3][:,0])
    print("P9 count",len(stat.tests),"passed",sum(v for k,v in stat.tests),
          "missed",[k for k,v in stat.tests if not v])
    if save:
        np.savez_compressed(folder/"partition.npz",**compact)
        seal(folder,"partition.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="transfer")
    p.add_argument("--boot",type=int,default=20000)
    p.add_argument("--save",action="store_true")
    opt=p.parse_args()
    analyze(TMP/opt.folder,opt.boot,opt.save)
