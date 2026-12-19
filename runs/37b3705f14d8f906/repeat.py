"""Reproducibility under independent suffixes and survival after release."""
import sys
import numpy as np
import torch

from base import END, answer, dot, normal, read, seed, write
from flow import Point, inputs, step
from lesson import triple
from predict import STOPS
from score import COUNT, Target, comparison, forward, pair, plusminus
from trial import ARMS, RELEASE, REP

LATE = (384,640)


def continue_native(i,trial):
    states = np.concatenate((trial["native"][-1:],trial["release"][-1].reshape(4,3,-1)))
    gen = torch.Generator().manual_seed(seed(i,2))
    for _ in range(256):
        torch.randn((1024,10),generator=gen)
    for t in range(256,LATE[-1]):
        x = torch.randn((1024,10),generator=gen).double().numpy()
        y = np.eye(10)[answer(x)]
        for j,s in enumerate(states):
            p = Point(s[0],x)
            states[j] = step(s,p.ce(y),t)
        if t+1 in LATE:
            yield t+1,states[:,0].copy()


def repeated(i,late):
    t1,t2 = [read(f"trial{stream}_",i) for stream in (2,3)]
    m = read("matched2_",i)
    x = normal(seed(i,10),COUNT)
    y,T = answer(x),triple(x)
    out = {}
    for k,t in enumerate(STOPS):
        zN = forward(m["w"][k,0],x)
        keep = {}
        for a in REP:
            tag = str(t)+"/"+a
            first = t1["states"][k,ARMS.index(a),:,0]
            second = t2["states"][k,REP.index(a),:,0]
            r = Target(pair(first,x,T,y,out,tag+"/A"),y)
            z = pair(second,x,T,y,out,tag+"/B")
            q = Target(z,y)
            combined = .5*(r.power+q.power)
            out[tag+"/repower"] = np.array([np.sum(r.d*q.d),combined])/len(x)
            comparison(out,tag+"/replay",r,z)
            comparison(out,tag+"/otherAtN",r,plusminus(zN,q.d))
            comparison(out,tag+"/otherAtMid",r,plusminus(r.z,q.d))
            keep[a] = r
    if late:
        stream = [(256,t1["release"][-1,:,:,0])]
        for t,w in continue_native(i,t1):
            stream.append((t,w[1:].reshape(2,2,-1)))
            out[str(t)+"/native"] = np.mean(forward(w[0],x).argmax(1)==y)
            out[str(t)+"/w"] = w
        for t,w in stream:
            for j,a in enumerate(RELEASE):
                tag = str(t)+"/"+a
                z = pair(w[j],x,T,y,out,tag+"/A")
                comparison(out,tag+"/retain",keep[a],z)
    write("repeat",i,**out)
    if i<0:
        e = out["128/V/repower"]
        print("V",i,"overlap",e[0]/e[1],"Z",out["128/V/A/D/Z"],out["128/V/B/D/Z"],
              "late",out.get("640/V/A/D/Z"))


if __name__=="__main__":
    torch.set_num_threads(1)
    for i in map(int,sys.argv[2:]):
        repeated(i,sys.argv[1]=="late")
