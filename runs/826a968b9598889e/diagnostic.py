"""Exploratory signs, chronology and cancellation within the held sample."""
import numpy as np

from archive import load
from base import ROOT
from report import Report,direct,loss,mean,sign


def main(d):
    r=Report(len(d["index"]),2031000)
    print("\nEXPLORATORY SIGN AND ERROR CHECKS")
    z=d["score_L"]
    first=direct(z)[:,:,1]
    predicted=direct(d["pred_first"])
    always=sign(-np.ones_like(first),first)
    r.line("always negative first-step sign",always)
    r.line("finite first sign minus always negative",sign(predicted,first)-always)
    r.line("actual first signs differ between drifts",np.sign(first[:,0])!=np.sign(first[:,1]))
    r.line("first step finite signed MSE / zero",mean((first-predicted)**2),mean(first**2))
    r.line("first step drift C",z[:,1,:,1]-z[:,0,:,1])
    v=d["account_parts"]
    print("mean terms each t. Closure is observed minus H")
    print("U t actual H sample drift finite smooth gate Adam readout")
    for u,name in enumerate("ZN"):
        x=v[:,u,u]
        y=z[:,u,u]
        h=d["pred_L"][:,0]
        for j in range(1,17):
            print(name,j,*np.round(np.r_[y[:,j].mean(),h[:,j].mean(),x[:,:,j].mean(0)],6))
        for lo,hi in ((1,5),(5,9),(9,17),(1,17)):
            tag=name+f" {lo}..{hi-1} "
            a=x[:,2,lo:hi]
            b=x[:,4,lo:hi]
            r.line(tag+"probability/gate cosine",np.stack([mean(a*b),mean(a*a),mean(b*b)],1),
                   fun=lambda m:m[...,0]/np.sqrt(m[...,1]*m[...,2]))
            r.line(tag+"probability + gate power / total error",
                   mean((a+b)**2),mean((y[:,lo:hi]-h[:,lo:hi])**2))
        r.line(name+" H anchored / free squared error",loss(d["anchor_anchor"][:,0,u],h),loss(y,h))
        r.line(name+" changes due to translation at +4",(z[:,1,u,4]-z[:,0,u,4]))
    print("selection at 9,10 versus alternatives")
    chosen=d["sites_j"].astype(int)
    for key,noun,loc in (("blind","unsigned",5),("count","frequency",4)):
        other=d["sites_"+key].argmax(1)
        subset=other!=chosen
        print(noun,"selection differs",int(subset.sum()),"of",len(chosen))
        pairs=d["sparse_sitePairs"]
        r.compare("F1 gain when different "+noun,
                  pairs[...,2,:]*subset[:,None,None,None],pairs[...,loc,:]*subset[:,None,None,None])
    eig=d["tangent_eig"]
    print("indefinite projected systems out of 128, by projected method and teacher",np.sum(eig.min(-1)<0,axis=0))


def dose_controls():
    print("\nEXPLORATORY SIZE CONTROLS FOR RANDOM LABEL ASSIGNMENTS")
    def data(stage):
        with np.load(ROOT/(stage+".npz")) as a:
            target = a["first"][:,0,0]-a["first"][:,1,0]
            plus,minus = np.sqrt(a["dose"]).transpose(1,0,2)
            features = 2*(plus-minus)/(plus+minus)
            return np.column_stack((features,a["forecast"])),target
    x,y = data("randomized")
    u,v = data("balanced")
    r = Report(len(x),2031000)
    names = ("A gradient","B gradient","B-A gradient","A step","B step","unit","absolute","full","early")
    for f,z,name in ((x,y,"randomized LOO"),(u,v,"oriented LOO")):
        # One fitted slope per feature. Exclude the evaluated start under either design.
        xy = f*z[:,None]
        gain = (xy.sum(0)-xy)/((f*f).sum(0)-f*f)
        for k,label in enumerate(names):
            pred = x[:,k]*gain[:,k]
            r.line(name+" "+label+" MSE / zero",(pred-y)**2,y**2)
            r.line(name+" "+label+" sign",sign(y,pred))
    for n in (5,6):
        pred = x[:,:n] @ np.linalg.lstsq(x[:,:n],y,rcond=None)[0]
        print("optimistic same-data least squares",names[:n],"MSE / zero",np.sum((pred-y)**2)/np.sum(y**2))


if __name__=="__main__":
    main(load())
    dose_controls()
