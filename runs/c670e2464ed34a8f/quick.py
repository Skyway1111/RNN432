"""NumPy-only recomputation of the decisive contrasts from per-start records."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def load(folder,name,generated):
    path=(ROOT/"_private"/folder if generated else ROOT)/f"{name}.npz"
    seal=sha256(path.name.encode()+b"\0"+path.read_bytes()).hexdigest()
    print(path.name,seal)
    if not generated: assert seal in (ROOT/"result.txt").read_text()
    return np.load(path)


def lock():
    lines=[]
    for fname in ("trial.cpp","trial.py","drift.py","law.cpp","law.py","study.py"):
        content=(ROOT/fname).read_text()
        content=content.replace(" if track else np.empty((n,0,2))","")
        content=content.replace("states[:,0,0]*states[:,0,1]<0","states[:,0,1]<0")
        lines.append(sha256(content.encode()).hexdigest()+"  runs/"+ROOT.name+"/"+fname+"\n")
    code=sha256("".join(lines).encode()).hexdigest()
    print("acquisition and forecast at registration",code)
    assert code=="d9985f8b3a25ffb6d3ebace02343e1066ffd2ba96915687b3e078284f7119e1a"


def metrics(pred,y):
    return np.square(y-pred).sum()/np.square(y).sum(),.5+.5*np.sign(y*pred).mean()


def f1(c):
    return 2*c[2]/(c[0]+c[1])


def main(generated):
    lock()
    a=load("held","paired",generated)
    b=load("transfer","transfer",generated)
    c=load("transfer","partition",generated)
    t=load("temperature","temperature",generated)
    r=load("temperature","assignment",generated)
    o=load("transfer","dose_counts",generated)
    q=load("transfer","steering",generated)
    m=load("transfer","anchors",generated)
    for age in ("2048","8192"):
        w=a["width"+age]
        p=a["fore"+age]
        print("age",age,"eligible",len(w),"mean L N H S +1024",w[:,4,[6,5,7,8]].mean((0,2)))
        contrast=lambda v:v[:,6:10]-v[:,5:6]
        print("width MSE/zero, signs",metrics(contrast(p[:,-1]),contrast(w[:,-1])))
        print("R MSE/zero, signs",metrics(contrast(a["forecastR"+age][:,-1]),contrast(a["actualR"+age][:,-1])))
        print("timing MAE",abs(np.diff(a["cross"+age],axis=0)).mean())
        if age=="8192":
            def get(name): return w[:,4,list(a["keys"+age]).index(name)]
            for op in ("m","v","same","step","alt"):
                print(op,"transfer",((get(op+"S")-get("ZS"))+(get("ZL")-get(op+"L"))).sum()/
                      (2*(get("ZL")-get("ZS")).sum()))
        D=t["w"+age][:,:,0,-1]-t["w"+age][:,:,1,-1]
        print("temperature κ=1,K3,20,48",D.mean((0,2)),"K3→K48 reversal",
              ((D[:,1].mean(1)<0)&(D[:,3].mean(1)>0)).sum(),"/",len(D))
        obs=r["actual"+age]
        pred=r["forecast"+age]
        d=lambda a:a[:,0,-1,2:6]-a[:,1,-1,2:6]
        print("reassignment R MSE/zero, signs",metrics(d(pred),d(obs)))
    for n in (3,10):
        key="_16_"+str(n)+"_4096"
        print("d16 n",n,"R MSE/zero, signs",metrics(b["pred"+key],b["response"+key]))
        counts=c["counts_"+str(n)].sum(0)
        print("pair rest matched F1",*[f1(counts[i]) for i in (0,3,4)])
    print("steering, method target mean, positives, MSE/zero, sign")
    for name,y,f in zip(q["names"],q["actual"].T,q["forecast"].T):
        print(name,y.mean(),(y>0).sum(),metrics(f,y))
    up,down=m["observed"][:,0].T
    assert np.allclose(q["actual"][:,0],up-down,atol=0,rtol=0)
    for ref in ("initial","gaussian","mid"):
        print("bracket",ref,((up>m[ref])&(down<m[ref])).sum())
    print("replicate norm / direction and replacements")
    for name in ("norm","direction","forecast","hybrid","fast","slow","evenFast","evenSlow"):
        j=list(o["names"]).index(name)
        print(name,"F1",f1(o["counts"][:,j].sum(0)),"R MSE/zero",o["scores"][:,j,1].sum()/o["scores"][:,0,0].sum())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--generated",action="store_true")
    main(p.parse_args().generated)
