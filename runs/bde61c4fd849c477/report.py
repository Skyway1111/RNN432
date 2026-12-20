"""Deterministic report using saved paired observations."""
import sys
from pathlib import Path
import numpy as np
from experiments.lessons.measure import hit
from inference import Bands,first,scores
from probe import E,H,I,NAMES,QUART,SCORES
from study import HERE,load

def count(x):
    return "/".join(str(v) for v in [(x>0).sum(),(x==0).sum(),(x<0).sum()])

def times(z,b):
    p,t,c=scores(z)
    print("\nCrossings and censoring. Order E H I throughout. +/=/− gives sign counts.")
    for label,data in zip(["pooled","panel1","panel2"],[p,*np.moveaxis(z["checks"]/16384,-1,0)]):
        h=hit(data.swapaxes(1,2))
        print(label,"means",h.mean(0),"medians",np.median(h,0),"censored",(h==24064).sum(0))
        for u,v in [(H,E),(I,E),(H,I)]:
            d=h[:,u]-h[:,v]
            print("EHI"[u]+"-"+"EHI"[v],b.point(d),count(d))
    for threshold in [.60,.80]:
        ht=hit(p.swapaxes(1,2),threshold)
        print(threshold,ht.mean(0),"censored",(ht==24064).sum(0),"H-E",b.point(ht[:,H]-ht[:,E]))
    print("age  mean A(E,H,I)  E-H interval and signs  E-I interval and signs")
    for j,row in enumerate(p.transpose(1,0,2)):
        dh=row[:,E]-row[:,H]
        di=row[:,E]-row[:,I]
        print((j+1)*512,row.mean(0),b.point(dh),count(dh),b.point(di),count(di))
    print("Per-start IDs, restricted T(E,H,I), A release, +2048, end, refit forecast and refit +2048.")
    for j,i in enumerate(z["start"]):
        print(i,t[j],p[j,15],p[j,19],p[j,-1],z["sc"][j,4,:,0],c[j,-1,7])

def counterfactuals(z,b):
    _,_,c=scores(z)
    print("\nCounterfactual trajectories. Means paired by start. Pointwise intervals unless stated.")
    for k,s in enumerate([32,512,1024,1536,2048]):
        a=c[:,k]
        print("return +",s,"mean A(E,H,I), E-H and signs, E-I, change in E-H vs native")
        gap=a[:,:,E]-a[:,:,H]
        for j,name in enumerate(NAMES):
            q=gap[:,j]
            print(f"{name:9s}",a[:,j].mean(0),b.point(q),count(q),
                  b.point(a[:,j,E]-a[:,j,I]),b.point(q-gap[:,0]))
    a=c[:,-1]
    print("Same learner, change in +2048 A against native. Columns E,H,I")
    for j,name in enumerate(NAMES[1:],1):
        print(f"{name:9s}",*[b.point(u) for u in (a[:,j]-a[:,0]).T])
    for j in (1,2,3,4,5,6,7,8):
        v=c[:,-1,j,E]-c[:,-1,j,H]
        d=(c[:,-1,0,E]-c[:,-1,0,H])
        rat=b.mean(v)/b.mean(d)
        print("ratio vs native",NAMES[j],rat[0],np.quantile(rat[1:],[.025,.975]))
    print("Native and refit yokes: mean donor and unconstrained step sizes, max realized relative error")
    for j in range(2):
        print("case",j,"first, first32 and total means",z["match"][:,j,:,:3,0].mean(0))
        print("realized",z["match"][:,j,:,:3,1].mean(0),"max error",z["match"][:,j,:,3,2].max())
    print("Panel repeats at +2048, per-panel mean A(E,H,I) and E-H interval")
    for j,name in enumerate(NAMES):
        for k in (0,1):
            a=z["extra"][:,-1,j,:,k]/16384
            print(name,k,a.mean(0),b.point(a[:,E]-a[:,H]))

def prerelease(z,b):
    print("\nIndependent iid release scores. Columns E,H,I. TCE only optimized for native, top1error = choice of maximum.")
    sc=z["sc"]
    for j,ix in enumerate([0,1,2,6,7]):
        print(NAMES[ix])
        for k,name in enumerate(SCORES):
            v=sc[:,j,:,k]
            print(name,v.mean(0),"E-H",b.point(v[:,E]-v[:,H]),"E-I",b.point(v[:,E]-v[:,I]))
    print("After 512 ordinary, unscaled",SCORES,z["after"].mean(0))
    print("Fitted scaling by treatment. Mean and full range over starts, E H I")
    for k,name in enumerate(["inverse temp","CE multiplier","hRMS","zRMS","input gauge","ridge multiplier","CE target"]):
        v=z["factors"][:,:,k]
        print(name,v.mean(0),v.min(0),v.max(0))
    v=z["check"]
    print("Max between-arm spread on fit panel. CE, S response, joint/refit H and response",
          np.ptp(v[:,2,:,2],1).max(),np.ptp(v[:,1,:,1],1).max(),
          np.ptp(v[:,3:,:,:2],2).max(axis=(0,1)))
    for j in (0,1):
        print("Quartets",["native","refit"][j])
        for k,name in enumerate(QUART):
            q=z["quart"][:,j,:,k]
            print(name,q.mean(0),"E-H",b.point(q[:,E]-q[:,H]),"E-I",b.point(q[:,E]-q[:,I]))
    for k,name in enumerate(["mixed R2","mixed sign"]):
        q=z["mixedfit"][:,:,k]
        print(name,q.mean(0),"E-H",b.point(q[:,E]-q[:,H]),"E-I",b.point(q[:,E]-q[:,I]))

def prediction(z,b):
    p,t,c=scores(z)
    sc=z["sc"]
    factors=z["factors"]
    print("\nIndividual +2048 gap forecasts from release data. Positive predicts advantage.")
    items={"native A":sc[:,0,:,0],"native -CE":-sc[:,0,:,2],"native -TCE":-sc[:,0,:,3],
           "refit A":sc[:,4,:,0],"native interaction":z["quart"][:,0,:,0],
           "refit interaction":z["quart"][:,1,:,0],"refit quartet four":z["quart"][:,1,:,2],
           "latent mixed R2":z["mixedfit"][:,:,0],"hidden RMS":factors[:,:,2],
           "z RMS":factors[:,:,3],"gap RMS":sc[:,0,:,7],
           "vR RMS":np.sqrt(z["release"][:,:,2,16:272].mean(-1))}
    for u,v in [(E,H),(E,I),(I,H)]:
        y=p[:,19,u]-p[:,19,v]
        print("EHI"[u]+"-"+"EHI"[v],"target signs",count(y),"SD",y.std(ddof=1))
        print("name, Pearson [95%], same direction, ties, gain over always positive")
        for name,x in items.items():
            g=x[:,u]-x[:,v]
            q=b.corr(g,y)
            correct=(g*y>0)
            ties=(g*y==0).sum()
            print(f"{name:22s}",round(q[0],5),np.quantile(q[1:],[.025,.975]),
                  correct.sum(),ties,b.point(correct.astype(float)-(y>0)))
        g=sc[:,4,u,0]-sc[:,4,v,0]
        print("failed direction IDs",z["start"][g*y<=0])

def cost(z,b):
    p,t,_=scores(z)
    prefix=z["meter"][:,:,:,0]
    tail=z["tailtime"][:,:,:,0]
    clock=np.concatenate([prefix[:,:,1:],tail[:,:,0,:]],1)
    samples=len(t)
    print("\nCosts, measured thread CPU seconds. Prefix and continuation generation charged separately.")
    print("totals candidate draw, E,H,I updates incl scoring",prefix.sum((0,1)))
    print("totals suffix draw",z["draw"][:,:,0].sum(),"through fork by arm (duplicates cost zero)")
    for k,name in enumerate(NAMES):
        print(name,tail[:,:4,k].sum((0,1)))
    print("post-fork native continuation",tail[:,4:,0].sum((0,1)))
    print("pre-measure time",z["pretime"][:,0].sum(),"scheduled tests and shock",z["evaltime"][:,:,0].sum())
    draw=np.concatenate([prefix[:,:,0],z["draw"][:,:,0]],1)
    # Last check required to establish a crossing, else end.
    need=np.minimum(t+1024,24576)
    for label,count_steps in [("restricted crossing",t),("observed stop incl confirmation",need)]:
        used=np.arange(512,24577,512)[None,:,None]<=count_steps[:,None,:]
        cpu=(clock*used).sum(1)
        charged=((clock+draw[:,:,None])*used).sum(1)
        print(label,"mean steps",count_steps.mean(0),"mean update CPU",cpu.mean(0),
              "plus candidate and tail generation",charged.mean(0))
        print("E-I update CPU",b.point(cpu[:,E]-cpu[:,I]),"E-H",b.point(cpu[:,E]-cpu[:,H]))
        # A standalone iid learner needs just one member of each Gaussian pair.
        one=charged[:,I]-.5*(draw[:,:16]*used[:,:16,I]).sum(-1)
        print("Estimated ordinary standalone CPU at half pair draw cost",one.mean(),
              "E-I charged",b.point(charged[:,E]-one),"H-I charged",b.point(charged[:,H]-one),
              "E-I signs",count(charged[:,E]-one))
    print("per complete trajectory rows updated",24576*1024,"extra candidate rows scored E,H each",2*8192*1024)
    print("test inputs per native trajectory",48*32768,"excluding calibration and forks. independent starts",samples)

def report(z):
    np.set_printoptions(precision=6,suppress=True,linewidth=150)
    b=Bands(len(z["start"]))
    print("gate-curriculum #2738 on paired M16 n10 B1024 FP32 native AdamW.")
    print("T is restricted at 24064 for misses, grid=512, threshold=.75 x3, pooled two x 16384.")
    print("Fractions unless specified. Intervals paired over starts, max standardized per P family.")
    print("n",len(z["start"]),"start keys",z["start"],"PCG64 +1000 pairs +2000 iid tail +3000/4000 test +5000 calibration +6000 quartet. Bootstrap PCG64 5657000.")
    first(z,b)
    prerelease(z,b)
    prediction(z,b)
    counterfactuals(z,b)
    times(z,b)
    cost(z,b)

if __name__=="__main__":
    report(load(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"data.npz"))
