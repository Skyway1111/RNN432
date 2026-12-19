"""Onset estimates interpolate the per-prefix signed gain. Edges have fixed censor values."""
import numpy as np

from scores import Boot, fmt, corr
from timing import ARM,T,H,contrast
from records import load


def crossing(values):
    m=values>=0.
    i=m.argmax(-1)
    def at(j):
        return np.take_along_axis(values,j[...,None],-1)[...,0]
    a,b=at(i-1),at(i)
    u=T[i-1]-(T[i]-T[i-1])*a/np.where(b==a,1,b-a)
    return np.where(m.any(-1),np.where(i==0,1792.,u),9216.)


def report():
    d=load("timingp")
    y=load("timing")
    np.testing.assert_array_equal(d["seed"],y["seed"])
    print("P7 symmetric versions along real trajectories. Eligible by cut",d["valid"].sum(0),
          "of",len(d["valid"]),"common pre-intervention",len(d["seed"]))
    print("frozen prediction failures",np.sum(~d["ok"]),"disables, total match error, total arm steps, orientation losses",
          fmt(y["info"].sum((0,1))))
    n=len(y["seed"])
    bt=Boot(n,2395030)
    g=contrast(y["z"])
    p=contrast(d["z"])
    print("cuts",fmt(T),"horizons",fmt(H))
    print("mean S",fmt(d["S"].mean(0)))
    print("mean λ",fmt(d["lam"].mean(0)))
    cold=crossing(d["lam"]-d["crit"])
    print("mean critical λ and predicted raw crossing",fmt(d["crit"].mean(0)),fmt(cold.mean()))
    cross=crossing(g.transpose(0,2,3,1)-1.)
    forecast=crossing(p.transpose(0,2,3,1)-1.)
    for j,k in enumerate(ARM):
        print(k,"mean age to first gain >1 by horizon incl censor",fmt(cross[:,j].mean(0)),
              "forecast",fmt(forecast[:,j].mean(0)))
        for h in [1,3]:
            print(k,H[h],"mean gains",fmt(g[:,:,j,h].mean(0)))
    print("time MAE and r with controls. Censor before 2048 to 1792, after 8192 to 9216.")
    for label,h in [("balanced",3),("both",1),("double",1),("input_output",1),("sham",1)]:
        j=ARM.index(label)
        a=cross[:,j,h]
        b=forecast[:,j,h]
        control=np.empty(n)
        for parity in [0,1]:
            mask=d["seed"]%2==parity
            control[mask]=np.median(a[~mask])
        print(label,H[h],"censored before and after",sum(a==1792),sum(a==9216),
              "mean observed and predicted, r, MAE age median, initial λ, half-window λ",
              fmt([a.mean(),b.mean(),corr(a,b),abs(a-control).mean(),abs(a-cold).mean(),abs(a-cold+H[h]/2).mean()]))
        bt.report("P7 "+label+" age MAE",abs(a-b),lt=180 if label in ["both","balanced","double"] else None)
    def time(k,h=1):
        return cross[:,ARM.index(k),h]
    bt.report("P7 both onset +512",time("both"),gt=2180,lt=2850)
    bt.report("P7 both vs cold midpoint onset error",abs(time("both")-cold+256),lt=350)
    bt.report("P7 double−both onset +512",time("double")-time("both"),gt=850)
    bt.report("P7 balanced−both onset +2048",time("balanced",3)-time("both",3),gt=1650)
    t=list(T).index(3072)
    def diff(a,b):
        return g[:,t,ARM.index(a),1]-g[:,t,ARM.index(b),1]
    bt.report("P7 aligned v minus reflected v at 3072 +512",diff("both","reverse"),gt=.15)
    bt.report("P7 U only minus R only at 3072 +512",diff("input_output","recurrent"),gt=.07)
    bt.report("P7 drop−sham at 3072 +512",diff("drop","sham"),gt=.04)
    bt.report("P7 gain MSE / no effect",np.square(g-p),np.square(g-1),lt=.03)
    # A generous control with a separate mean effect for every age/arm/horizon.
    mean=(g.sum(0)-g)/(n-1)
    bt.report("gain MSE / leave-one-out mean",np.square(g-p),np.square(g-mean))


if __name__=="__main__":
    report()
