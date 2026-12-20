"""Do two predictions pointing to the same specific outcome transfer?"""
import numpy as np
from panels import EYE
from paths import AGES,load,ROOT,stats
from score import cov,dot


def transfer(p,y,mask):
    # Each masked-out row has zero weight. Distinct targets use the same query.
    n,q = y.shape[:2]
    f = p*mask[...,None]
    return np.stack([mask.mean(1),dot(f,y)/q,cov(f,y)/q],-1)


def main():
    m = {}
    label = load("query").argsort(1)[:,-2]
    for t in (2,5):
        a,b = [load("choice"+k)[:,t] for k in "AB"]
        p = EYE[a]
        same = a==b
        c,d = [load("role"+k)[:,t] for k in "AB"]
        keys = np.eye(17)
        for u in sorted({t,5}):
            x,y = [load("choice"+k)[:,u] for k in "12"]
            mean = .5*(EYE[x]+EYE[y])
            tag = f"{AGES[t]}_{AGES[u]}"
            for name,mask in (("agree",same),("wrong",same&(a!=label)),("disagree",~same)):
                m[name+tag] = transfer(p,mean,mask)
            target = .5*sum(keys[load("role"+k)[:,u]] for k in "12")
            for name,mask in (("detect",c==d),("conflict",c!=d)):
                m[name+tag] = transfer(keys[c,None],target[:,None],mask[:,None])
    np.savez_compressed(ROOT/"consensus.npz",**m)
    print("conditional matches, common-query control",stats())


if __name__=="__main__":
    main()
