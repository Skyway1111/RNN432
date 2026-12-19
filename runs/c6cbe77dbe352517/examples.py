"""Illustrative first matches on held panel 0, never used for numerical inference."""
from pathlib import Path
import sys

import numpy as np

from assay import Assay, Panel, archive
from features import CYCLE, Frame, swaps
from phase import ANGLE, K, angle_matrix, delta, forward, permute_matrix, run_net, target_shift, unpack


def example(dev):
    root=Path(__file__).resolve().parent
    w=archive(0,16384) if dev else unpack(np.load(root/"ordinary.npz")["1860000"][2].astype(float))
    cal=np.random.default_rng(1879200 if dev else 1871000).normal(size=(32768,10))
    g=Frame(w,cal,1879400 if dev else 1873000)
    p=Panel(8192,*((1879210,1879220,1879230) if dev else (1870000,1872100,1872120)))
    test=Assay(w,g,p,1879500 if dev else 1874000)
    c,q,act=test.c,test.q,test.act
    def show(kind,mask,**arrays):
        print(kind,"eligible",int(mask.sum()))
        if mask.any():
            i=np.flatnonzero(mask)[0]
            print("row",i)
            for name,arr in arrays.items():
                v=arr[i]
                print(name,v.tolist())
    M=angle_matrix(ANGLE)
    A=delta(q,g.V[:,:6],M)
    B=delta(q,g.V[:,6:],M)
    split=A+delta(q,g.V[:,6:],M.T)
    base=np.stack([act(0,suffix=z) for z in [p.high,p.low]],1)
    desired=np.column_stack([(p.a+1)%K,(p.b-1)%K])
    prediction=np.stack([act(split,suffix=z) for z in [p.high,p.low]],1)
    clipped=np.stack([act(split,suffix=z,clip=True) for z in [p.high,p.low]],1)
    mask=(base==np.column_stack([p.a,p.b])).all(1)&(prediction==desired).all(1)
    show("One edit before two suffixes",mask&(clipped==prediction).all(1)&(desired[:,0]!=desired[:,1]),
         prefix=p.x[:,:K],high=p.high,low=p.low,native=base,predicted=desired,observed=prediction,clipped=clipped)
    dest=np.r_[target_shift(1),7,8,9]
    xp=p.x[:,dest.argsort()]
    star=run_net(w,xp)
    pred=act(A+B)
    clipped=act(A+B,clip=True)
    show("Shifted error missed by literal permutation",(star!=dest[p.y])&(star!=c)&(star!=dest[c])&(star==pred)&(clipped==pred),
         x=p.x,oldLabel=p.y,oldChoice=c,shiftedLabel=dest[p.y],shiftedChoice=star,copy=dest[c],roleTurn=pred,clipped=clipped)
    donor=g.read(forward(w,p.donor))
    phase,amp,_,reverse=swaps(q,donor,g.V)
    target=run_net(w,np.column_stack([p.donor,p.x[:,7:]]))
    move,rev,mag,clip=act(phase),act(reverse),act(amp),act(phase,clip=True)
    for title,ok in [("Transmitted a mistake",(target!=c)&(target==move)&(rev!=target)&(mag!=target)),
                     ("Introduced an absent mistake",(target==c)&(move!=c))]:
        show(title,ok&(c==p.y)&(clip==move),x=p.x, donorPrefix=p.donor,label=p.y,recipient=c,donor=target,
             phase=move,clipped=clip,reverse=rev,magnitude=mag,recipientCode=q@g.V,donorCode=donor@g.V)
    z=g.read(forward(w,p.x[:,:9]))
    transform=delta(z,g.V,np.kron(np.eye(2),permute_matrix(CYCLE)))
    pred=act(transform,9,z)
    ab=np.r_[CYCLE,7,8,9]
    lag=np.r_[0,1,CYCLE+2,9]
    ca,cl=[run_net(w,p.x[:,v.argsort()]) for v in (ab,lag)]
    show("Lag transfer on a mistake",(cl!=c)&(cl!=ca)&(cl==pred)&(cl!=lag[p.y])&(cl==act(transform,9,z,clip=True)),
         x=p.x,old=c,lagLabel=lag[p.y],absolute=ca,lag=cl,observed=pred)


if __name__=="__main__":
    print("Zero-based slots,", "archive s0" if "--dev" in sys.argv else "ordinary 1860000",
          "at 16384, first eligible row. Selected examples only.")
    example("--dev" in sys.argv)
