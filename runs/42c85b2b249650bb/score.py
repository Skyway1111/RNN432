"""Paired comparisons. Each output row is one initialization or its jackknife pseudovalue."""
from collections import defaultdict
import sys

import numpy as np

from fit import METHODS, paths
from panels import EYE, forward, observe
from paths import AGES, ROOT, TMP, load, put, stats

RAW = dict(METHODS,P=("Dp","Fp"),H=("HA","HB"),L=("LA","LB"),V=("VA","VB"))


def dot(x,y):
    return np.einsum("ij,ij->i",x.reshape(len(x),-1),y.reshape(len(y),-1))


def square(x):
    return dot(x,x)


def cov(x,y):
    """Mean is sum of unbiased componentwise sample covariances."""
    n = len(x)
    z = dot(x-x.mean(0),y-y.mean(0))
    return (n*z-z.sum()/(n-1))/(n-2)


def group(x,codes):
    # Orthonormal coordinates of projection onto functions constant within each group.
    order = np.argsort(codes)
    _, starts, counts = np.unique(codes[order],return_index=True,return_counts=True)
    return np.add.reduceat(x[:,order],starts,axis=1)/np.sqrt(counts)[None,:,None]


def split(x,y,partitions):
    # Additive components: output frequency, label, ordered leading pair, within pair.
    mass = x.shape[1]
    v = [cov(x.mean(1),y.mean(1))]
    for codes in partitions:
        v.append(cov(group(x,codes),group(y,codes))/mass)
    v.append(cov(x,y)/mass)
    return np.diff(np.stack(v,-1),axis=-1,prepend=0.)


def rate(choice,actual,label):
    hit = choice==actual
    wrong = actual!=label
    return np.stack([hit.mean(-1),(hit&wrong).sum(-1)/wrong.sum(-1),(choice==label).mean(-1)],-1)


def risk(p,a,b):
    return .5*(square(p-a)+square(p-b))


def clip(w):
    w = w.copy()
    w[...,16:272] = w[...,16:272].clip(-3)
    return w


def read(key):
    return np.load(TMP/(key+".npy"),mmap_mode="r")


def prepare():
    x = load("query")
    for key in "12":
        z,d = observe(load("test"+key),x)
        put("choice"+key,z.argmax(-1).astype(np.int8))
        put("role"+key,d)
        del z
    print("ordinary target decisions",stats())


def behavior(m):
    x = load("query")
    size = len(x)
    order = x.argsort(1)
    label,pair = order[:,-2],10*order[:,-1]+order[:,-2]
    parts = [label,pair]
    c1,c2 = load("choice1"),load("choice2")
    n = len(c1)
    for key,keys in RAW.items():
        rows = []
        for k in keys:
            ch = load("choice"+k)
            for truth in (c1,c2):
                rows.append(rate(ch,truth[:,:ch.shape[1]],label))
        m["raw"+key] = np.mean(rows,axis=0)
    m["sibling"] = .5*(rate(c1,c2,label)+rate(c2,c1,label))
    m["role1"],m["role2"] = load("role1"),load("role2")
    for k in "ABUCDJF":
        m["role"+k] = load("role"+k)
    m["role0"] = load("test0")[:,:16].argmax(-1)
    m["gap"] = np.diff(np.sort(load("test0")[:,:16])[:,-2:],axis=1).ravel()
    for key in ("U","A","C","E","J","K"):
        m["rec"+key] = np.mean([m["role"+k]==m["role"+t] for k in METHODS[key] for t in "12"],0)
    seq = defaultdict(list)
    f1,f2 = load("choiceA"),load("choiceB")
    for j,t in enumerate(AGES):
        a,b = EYE[c1[:,j]],EYE[c2[:,j]]
        joint = a+b
        err1,err2 = (v[:,j]!=label for v in (c1,c2))
        seq["S"].append(cov(a,b)/size)
        seq["H"].append(.5*square(a-b)/size)
        seq["errorS"].append(cov(err1,err2)/size)
        if t in (4096,32768):
            m["splitS"+str(t)] = split(a,b,parts)
        for name in (*METHODS,"base"):
            if name=="base":
                p = np.broadcast_to(read("base")[j],a.shape)
            else:
                p = read("law"+name)[:,j].astype(float)
            mode = p.argmax(-1)
            seq["mode"+name].append(.5*(rate(mode,c1[:,j],label)+rate(mode,c2[:,j],label)))
            seq["risk"+name].append(risk(p,a,b)/size)
            pe = 1-p[:,np.arange(size),label]
            seq["errorBrier"+name].append(risk(pe,err1,err2)/size)
            if name=="base":
                continue
            # Cov(p,A+B-p) = 2 Cov(p,Y) - Var(p), where Y=(A+B)/2.
            seq["I"+name].append(cov(p,joint-p)/size)
            seq["var"+name].append(cov(p,p)/size)
            seq["errorI"+name].append(cov(pe,err1.astype(float)+err2-pe)/size)
            if t in (4096,32768):
                m[f"split{name}{t}"] = split(p,joint-p,parts)
                np.testing.assert_allclose(m[f"split{name}{t}"].sum(-1),seq["I"+name][-1],atol=1.e-10)
                # Rank the highest probability of a particular wrong answer on the task.
                z = p.copy()
                z[:,np.arange(size),label] = -1.
                w = z.argmax(-1)
                sel = np.argsort(-z.max(-1),axis=-1,kind="stable")[:,:41]
                actual = .5*((w==c1[:,j]).astype(float)+(w==c2[:,j]))
                m[f"wrong{name}{t}"] = np.take_along_axis(actual,sel,axis=1).mean(1)
                del z
            del p
        if t in (4096,32768):
            p = read("base")[j].copy()
            p[np.arange(size),label] = -1.
            k = p.argmax(-1)
            sel = np.argsort(-p.max(-1),kind="stable")[:41]
            m[f"wrongbase{t}"] = .5*((k==c1[:,j])[:,sel].mean(1)+(k==c2[:,j])[:,sel].mean(1))
        for name,keys in METHODS.items():
            hard = sum(EYE[read("choice"+k)[:,j]] for k in keys)/len(keys)
            seq["rawExcess"+name].append(.5*cov(hard,joint)/size)
        # Prospective stability on a shared query. The incorrect prediction could be shared too.
        agree = (c1[:,j]==c2[:,j]).astype(float)
        for at in (2,5):
            same = (f1[:,at]==f2[:,at]).astype(float)
            tag = str(AGES[at])
            seq["same"+tag].append(cov(same,agree)/size)
            seq["together"+tag].append(np.stack([same.mean(1),agree.mean(1),(same*agree).mean(1)],-1))
            if j==5:
                m["sameSplit"+tag] = split(same[...,None],agree[...,None],parts)
                m["sameVar"+tag] = cov(same,same)/size
        print("choice",t,stats())
    for k,lst in seq.items():
        m[k] = np.stack(lst,axis=1)
    assert m["S"].shape==(n,len(AGES))


def weights(m):
    w0 = paths("test","0")
    u,v = (paths("test",key) for key in "12")
    def series(key,fn,*arrays):
        m[key] = np.stack([fn(*(x[:,j] for x in arrays)) for j in range(arrays[0].shape[1])],axis=1)
    def levels(key,a,b):
        series(key+"0",lambda s,t: .5*(square(s)+square(t)),a,b)
        series(key+"S",cov,a,b)
        series(key+"H",lambda s,t: .5*square(s-t),a,b)
    def effects(key,p,a,b):
        series(key+"M",risk,p,a,b)
        series(key+"I",cov,p,a+b-p)
    a,b = u-w0[:,None],v-w0[:,None]
    du,dv = [np.diff(z,axis=1,prepend=w0[:,None]) for z in (u,v)]
    levels("W",a,b)
    levels("delta",du,dv)
    for name,keys in RAW.items():
        raw = paths("test",keys)
        series("rawW"+name,risk,raw,u,v)
        if name not in METHODS:
            continue
        pred = load("what"+name)
        p = pred[:,:,0]
        effects("W"+name,p-w0[:,None],a,b)
        effects("delta"+name,pred[:,:,1],du,dv)
        if name in ("E","U","K"):
            for j,sl in enumerate((slice(16),slice(16,272),slice(272,None))):
                if name=="E":
                    levels("block"+str(j),a[:,:,sl],b[:,:,sl])
                effects("block"+str(j)+name,p[:,:,sl]-w0[:,None,sl],a[:,:,sl],b[:,:,sl])
            ac,bc,pc = [clip(z)-w0[:,None] for z in (u,v,p)]
            if name=="E":
                levels("clip",ac,bc)
            effects("clip"+name,pc,ac,bc)
    # Descriptive masks chosen on true outcomes vs. a genuinely forecast-selected column.
    ra,rb = (z[:,-1,16:272] for z in (u,v))
    m["negative"] = .5*sum(np.stack([(r < -3).sum(1),((r*r)*(r < -3)).sum(1),square(r)],1) for r in (ra,rb))
    for name in ("E","U","K"):
        p = load("what"+name)[:,-1,0,16:272]
        raw = paths("test",METHODS[name])[:,-1]
        severe = (ra<-3)|(rb<-3)|(raw[:,16:272]<-3)
        col = (np.arange(256)%16==raw[:,:16].argmax(1)[:,None])
        out = .5*((ra-p)**2+(rb-p)**2)
        m["tail"+name] = np.stack([out.sum(1),(out*severe).sum(1),(out*col).sum(1),
                                     severe.sum(1),.5*((ra.argmin(1)==p.argmin(1)).astype(float)+
                                                       (rb.argmin(1)==p.argmin(1)))],1)
    print("weights",stats())


def coherence(m):
    x = load("query")
    label = x.argsort(1)[:,-2]
    a,b = [load("choice"+k)[:,-1] for k in "12"]
    for key,w in [("rawmean",paths("test","AB")[:,-1]), ("mean",load("whatE")[:,-1,0]),
                  ("clip1",clip(paths("test","1")[:,-1])), ("clip2",clip(paths("test","2")[:,-1]))]:
        c = np.stack([forward(z,x).astype("f4").argmax(-1) for z in w])
        if key.startswith("clip"):
            m[key] = rate(c,a if key=="clip1" else b,label)
        else:
            m[key] = .5*(rate(c,a,label)+rate(c,b,label))
    print("coherence",stats())


def witness():
    data = {"init":load("test0")}
    for k in "ABU":
        data[k] = load("test"+k)
    data["C"] = load("testC")[:,-1]
    for k in "12DF":
        data[k] = load("test"+k)[:,[0,2,-1]] if k in "12" else load("test"+k)[:,[0,2]]
    for k in ("Dp","Fp"):
        data[k] = load("test"+k)[:,2]
    np.savez_compressed(ROOT/"witness.npz",**data)


if __name__=="__main__":
    prepare()
    m = {}
    weights(m)
    behavior(m)
    coherence(m)
    for key,val in m.items():
        assert len(val)==96 and np.isfinite(val).all(),key
    witness()
    np.savez_compressed(ROOT/"metrics.npz",**m)
    print("stored",len(m),"paired arrays",stats())
