"""Signed effects, ordered changes and their conditional rivals."""
import sys

import numpy as np

from base import A, R, O, DEN, END, answer, center, dot, normal, read, seed, write
from flow import matrices,inv
from lesson import triple
from predict import STOPS, NAMES, GROUPS
from trial import ARMS, REP, RELEASE, LATE

COUNT = 16384
SHORT = 4096


def forward(w,x,anchor=False):
    a,r,o = matrices(w)
    h = np.zeros((len(x),16))
    for v in x[:,:8].T:
        h = np.maximum(h@r.T+v[:,None]*a,0.)
    b = h@r.T
    def last(h9):
        return np.maximum(h9@r.T+x[:,9:]*a,0.)@o.T
    z = last(np.maximum(b+x[:,8:9]*a,0.))
    if not anchor:
        return z
    return z,last(np.maximum(b,0.))


def scores(w,x):
    return np.stack([forward(v,x) for v in w])


def split(z):
    return .5*(z[0]+z[1]),.5*(z[0]-z[1])


def plusminus(m,d):
    return np.stack((m+d,m-d))


def measures(w,x,T,y):
    z,ctrl = forward(w,x,True)
    a = z.argmax(1)
    proj = center(z)
    den = np.sqrt(dot(proj,proj).mean())
    val = dot(z-ctrl,T).mean()/DEN
    return z,np.array([val/den,val,dot(T,z).mean()/DEN/den,np.mean(a==y),
                       T[np.arange(len(x)),a].mean()/DEN,den])


def record(d,name,x):
    for key,f in zip(("Z","I","raw","acc","choice","rms"),x,strict=True):
        d[f"{name}/{key}"] = f


def pair(w,x,T,y,stats,tag):
    (zp,p),(zm,m) = [measures(v,x,T,y) for v in w]
    record(stats,tag+"/plus",p)
    record(stats,tag+"/minus",m)
    record(stats,tag+"/D",.5*(p-m))
    return np.stack([zp,zm])


def types(c,y):
    p,m = c
    change = p!=m
    return np.stack((change,change&(p!=y)&(m!=y),change&(p==y),change&(m==y)))


class Target:
    """Each method returns counts, normalized inside a start before pooling."""
    def __init__(self,z,y):
        self.y = y
        self.c = z.argmax(-1)
        self.z,self.d = split(z)
        self.d = center(self.d)
        self.power = np.sum(self.d*self.d)
        self.event = types(self.c,y)
        self.mass = self.event.mean(1)

    def compare(self,z):
        c = z.argmax(-1)
        m = types(c,self.y)
        hit = ((self.c==c).all(0)&self.event).mean(1)
        sd = center((z[0]-z[1])*.5)
        p,n = self.c
        j = np.arange(len(p))
        assign = .5+.5*np.sign(sd[j,p]-sd[j,n])
        # F1 numerator, denominator, orientation hits, actual, forecast.
        count = np.array([2*hit,self.mass+m.mean(1),(assign*self.event).mean(1),self.mass,m.mean(1)])
        error = np.array([np.sum((sd-self.d)**2),self.power,np.sum(sd*sd),np.sum(sd*self.d)])/len(p)
        return count,error


def comparison(stats,key,target,z):
    stats[key+"/count"],stats[key+"/error"] = target.compare(z)


def evaluate(i,stream=2):
    stats = {}
    snap,_,v0 = read("start",i)["state"]
    raw = inv(v0,0)*read("prior",i)["mean"][2]
    raw *= .001/np.linalg.norm(raw)
    pred = read(f"matched{stream}_",i)
    obs = read(f"trial{stream}_",i)
    n = COUNT if stream==2 else SHORT
    x = normal(seed(i,5 if stream==2 else 9),n)
    y,T = answer(x),triple(x)
    stats["Tenergy"] = dot(T,T).mean()
    _,info = measures(snap,x,T,y)
    record(stats,"start",info)
    arms = ARMS if stream==2 else REP
    for k,t in enumerate(STOPS):
        name = str(t)+"/"
        N = pred["w"][k,0]
        states = dict(zip(arms,obs["states"][k,:,:,0],strict=True))
        delta = dict(zip(NAMES+GROUPS,pred["d"][k],strict=True))
        size = n if t in (16,END) else SHORT
        X,Y,U = x[:size],y[:size],T[:size]
        zN,info = measures(N,X,U,Y)
        record(stats,name+"N",info)
        take = arms if t==END else [a for a in ("V","C","M","M9","M10") if a in arms]
        z = {a:pair(states[a],X,U,Y,stats,name+a) for a in take}
        v = Target(z["V"],Y)
        m = Target(z["M"],Y)
        stats[name+"changes"] = v.mass
        stats[name+"native-to-V"] = np.mean(zN.argmax(1)!=v.c,axis=1)
        for a,arr in z.items():
            comparison(stats,name+"actual/"+a,v,arr)
        rel = {}
        methods = NAMES if t in (16,END) else ("smooth","scalar","prob","H","jump")
        for a in methods:
            rel[a] = arr = scores(plusminus(N,delta[a]),X)
            comparison(stats,name+"forecast/"+a,v,arr)
            if a in ("smooth","prob"):
                comparison(stats,name+"clamped/"+a,m,arr)
        if t in (16,END):
            for a in ("smooth","blind","first","jump","H"):
                dz = split(rel[a])[1]
                comparison(stats,name+"midpoint/"+a,v,plusminus(v.z,dz))
            for a in ("blind","first"):
                comparison(stats,name+"unseen/"+a,v,scores(plusminus(snap,delta[a]),X))
            comparison(stats,name+"forecast/label",v,plusminus(zN,U))
            comparison(stats,name+"oracle/N",v,plusminus(zN,v.d))
            comparison(stats,name+"oracle/sign",v,rel["smooth"][::-1])
            for a in ("M9","M10"):
                if a in z:
                    comparison(stats,name+"clamp"+a+"/smooth",Target(z[a],Y),rel["smooth"])
        if stream!=2 or t!=END:
            continue
        comparison(stats,name+"unseen/rawFirst",v,scores(plusminus(snap,raw),X))
        for a in ("blind","first","smooth","scalar","project","H"):
            vhat = center(split(rel[a])[1])
            energy = np.sum(vhat*vhat)
            gain = np.sum(vhat*v.d)/energy if energy else 0.
            scale = np.sqrt(v.power/energy) if energy else 0.
            comparison(stats,name+"norm/"+a,v,plusminus(zN,vhat*scale))
            comparison(stats,name+"ols/"+a,v,plusminus(zN,vhat*gain))
        for a in GROUPS:
            arr = scores(plusminus(N,delta[a]),X)
            comparison(stats,name+"routeH/"+a,v,arr)
            comparison(stats,name+"route/"+a,Target(z[a],Y),arr)
        for a,slot in (("A",A),("R",R),("O",O),("AR",slice(272))):
            crossed = np.stack([N,N])
            crossed[:,slot] = states["V"][:,slot]
            comparison(stats,name+"swap/"+a,v,scores(crossed,X))
        stats["weights/D"] = split(states["V"])[1]
        stats["weights/delta"] = pred["d"][k]
        # Highest 1% by target energy, selected before using the changed answers.
        power = dot(U,U)
        top = np.argpartition(power,-(n//100))[-(n//100):]
        stats["rare"] = np.stack([np.r_[len(index),power[index].sum(),dot(v.d[index],v.d[index]).sum(),
                                           dot(v.d[index],U[index]).sum(),v.event[:,index].sum(1)]
                                  for index in (np.arange(n),top)])
        keep = {"V":v,"C":Target(z["C"],Y)}
        for j,age in enumerate(LATE):
            base = str(age)+"/"
            zN,info = measures(obs["native"][j,0],X,U,Y)
            record(stats,base+"N",info)
            for h,a in enumerate(RELEASE):
                later = pair(obs["release"][j,h,:,0],X,U,Y,stats,base+a)
                comparison(stats,base+"keep/"+a,keep[a],later)
                stats[base+a+"/changed"] = types(later.argmax(-1),Y).mean(1)
                stats[base+a+"/ordinary"] = np.mean(later.argmax(-1)!=zN.argmax(1),axis=1)
    write(f"score{stream}_",i,**stats)
    return stats


def preview(z):
    for k,v in z.items():
        if k.endswith("/D/Z") and k.startswith("128/"):
            print("Z",k,f"{v:.7f}")
        if k.endswith("/count") and k.startswith(("16/forecast","128/","16/clamped","256/keep")):
            print(k,"all,wrong F1 assign actual pred",np.round(np.r_[v[0,:2]/v[1,:2],v[2,:2]/v[3,:2],v[3,0],v[4,0]],4))


if __name__=="__main__":
    for i in map(int,sys.argv[2:]):
        z = evaluate(i,int(sys.argv[1]))
        if i<0:
            preview(z)
