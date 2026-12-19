"""Test response signs under crossed credit and feedback interventions."""
import sys

import numpy as np

from base import D, R, END, answer, center, normal, read, seed, write
from flow import Point, inputs, inv, step
from lesson import triple
from predict import STOPS
from routes import EARLY, KINDS, gauge, gram, offset
from score import SHORT, Target, comparison, plusminus, scores, split
from trial import ARMS

FEEDBACK = ("zero","H","diag","sign")


def controls(i,pred):
    """Only feedback varies. All arms get the same true gradient and force at N."""
    state = read("start",i)["state"]
    H = read("prior",i)["H"]
    signs = offset(i)
    k = len(FEEDBACK)
    v = np.broadcast_to(state[:,None,None,None],(3,k,2,2,D)).copy()
    out = []
    for t in range(END):
        g = pred["g"][t]
        f = np.zeros((2,D))
        f[0,R] = pred["last"][t]
        f[1,R] = pred["f"][t,R]-f[0,R]
        d = v[0]-state[0]
        h = np.zeros_like(d)
        h[1] = d[1]@H
        h[2] = d[2]*np.diag(H)
        h[3] = (d[3]*signs)@H*signs
        gradient = g+h-f[:,None,:]*np.array([1.,-1.])[:,None]
        v = step(v,gradient,t)
        state = step(state,g,t)
        if t+1 in STOPS:
            np.testing.assert_array_equal(state,pred["w"][len(out)])
            out.append(v[0].copy())
    return np.stack(out)


def early_states(i):
    """Repeat the two R cuts before competence, with a fresh matched stream."""
    base = read("start",i)["early"]
    branches = np.tile(base,(2,2,1,1))
    history = []
    for t,(x,y) in enumerate(inputs(i,12,END)):
        T = triple(x)
        for r in range(2):
            for j,sign in enumerate((1,-1)):
                s = branches[r,j]
                a = Point(s[0],x)
                g = a.ce(y)
                f,last = a.force(T,split=True)
                g[R] -= sign*(f[R]-last if r else last)
                branches[r,j] = step(s,g,t,age=EARLY)
        if t+1 in STOPS:
            history.append(branches[:,:,0].copy())
    return np.stack(history)


def contrasts(u,root):
    return .5*(u[...,0,:]-u[...,1,:])/root


def powers(stats,name,z):
    a,b = z
    stats[name] = gram(a,b)
    stats[name+"/diff"] = np.array([np.sum((a+b)**2),np.sum((a-b)**2)])


def evaluate(i,early):
    state = read("start",i)
    root = np.sqrt(inv(state["state"][2],0))
    prior = read("routes",i)
    pred = read("matched2_",i)
    arms = read("trial2_",i)["states"][:,:,:,0]
    controls_w = controls(i,pred)
    controls_d = contrasts(controls_w,root)
    q = gauge(state["state"][0],root**2)
    stats = {}
    if early:
        root0 = np.sqrt(inv(state["early"][2],0,EARLY))
        early_d = contrasts(early_states(i),root0)
    x = normal(seed(i,13),SHORT)
    y = answer(x)
    for j,t in enumerate(STOPS):
        name = str(t)+"/"
        if early:
            powers(stats,name+"early",early_d[j])
        for m,ctrl in zip(FEEDBACK,controls_d[j]):
            powers(stats,name+"feedback/"+m,ctrl)
        for h,(kind,labels) in enumerate(zip(KINDS,(("F","H9"),("TF","TH")))):
            scope = name+kind+"/"
            u = arms[j,[ARMS.index(k) for k in labels]]
            d = contrasts(u,root)
            powers(stats,scope+"actual",d)
            powers(stats,scope+"gauge",d@q)
            powers(stats,scope+"blind",prior["w"][j,h]/root)
            zz = np.array([center(split(scores(w,x))[1]) for w in u])
            powers(stats,scope+"logits",zz)
            if h==0:
                powers(stats,scope+"matched",pred["d"][j,-2:]/root)
                stats[scope+"feedbackErr"] = np.sum((controls_d[j]-d)**2,axis=(1,2))
                stats[scope+"norm"] = np.sum(d*d)
        if t!=END:
            continue
        # Forecast both configurations with the same two displacement vectors.
        w = pred["w"][j,0]
        targets = {k:Target(scores(arms[j,ARMS.index(k)],x),y) for k in ("R","J","Jn")}
        for k,target in targets.items():
            stats[k+"/changes"] = target.mass
        for label,(a,b) in (("matched",pred["d"][j,-2:]),("prior",prior["w"][j,0])):
            for k,sign in (("R",1),("J",-1)):
                model = scores(plusminus(w,a+sign*b),x)
                comparison(stats,label+"/"+k,targets[k],model)
                comparison(stats,label+"/swap"+k,targets[k],scores(plusminus(w,a-sign*b),x))
                if k=="J":
                    comparison(stats,label+"/Jn",targets["Jn"],model)
        for k in ("J","Jn","R"):
            contrast = contrasts(arms[j,ARMS.index(k)],root)
            stats[k+"/length"] = contrast@contrast
        stats["controls"] = controls_w[-1]
    write("compete",i,**stats)
    if i<0:
        for k in ("V","T"):
            print(i,k,"actual and forecasts at 128",stats["128/"+k+"/actual"][3],
                  *(round(prior[a][-1,KINDS.index(k),3],4) for a in ("raw","H","uniform","diag","sign","ridge")))
        print("feedback",i,*(round(stats["128/feedback/"+a][3],4) for a in FEEDBACK))
        print("gauge",stats["128/V/gauge"][:2]/stats["128/V/actual"][:2])
        if early:
            print("early",stats["128/early"][3],prior["early_H"][-1,0,3])
        for k in ("R","J","Jn"):
            count = stats["matched/"+k+"/count"]
            print(k,"length, change, F1",stats[k+"/length"],stats[k+"/changes"][0],count[0,:2]/count[1,:2])


if __name__=="__main__":
    for i in map(int,sys.argv[2:]):
        evaluate(i,sys.argv[1]=="early")
