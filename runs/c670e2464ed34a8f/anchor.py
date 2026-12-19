"""Post hoc. Do the +64 steering endpoints bracket zero movement or just a shared baseline?"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bridge import batch,unit,step,field,forward,adjoints,backward,standard,law_data
from steer import D,N,T,H,TMP,seal,gather,METHODS
from score import Stat


def native(seed,z):
    rng=np.random.default_rng([seed,D,N,T,15])
    states=np.stack([z,z])
    mu=law_data(N)[1]
    for i in range(H):
        x,y=batch(rng,N)
        a,b=states
        step(a,standard(field.unpack(a[0],D,N),x,y),T+i,D)
        ray=unit(x)
        v=field.unpack(b[0],D,N)
        h,logits=forward(v,ray)
        g=sum(adjoints(logits))/2
        g[np.arange(len(y)),y]-=mu
        step(b,backward(v,ray,h,g),T+i,D)
    return states[:,0]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="transfer")
    folder=TMP/p.parse_args().folder
    original=gather(folder,"pre",D,N)
    pre=np.load(folder/"steer_pre.npz")
    post=np.load(folder/"steer_post.npz")
    seeds=original["seeds"]
    assert np.array_equal(seeds,pre["seeds"]) and np.array_equal(seeds,post["seeds"])
    starts=original["z"][:,1]
    with ProcessPoolExecutor(2) as pool:
        anchors=np.stack(list(pool.map(native,seeds,starts)))
    n=len(starts)
    stat=Stat.__new__(Stat)
    stat.tests=[]
    stat.B=np.random.default_rng(2305005).multinomial(n,np.full(n,1/n),size=20000 if n>2 else 200)/n
    row=np.arange(n)
    e=pre["edges"]
    w=post["w"][row,-1,:,:,e]
    at0=starts[row,0,e]
    gaussian,mid=anchors[row,:,e].T
    print("Post hoc P13 target-level control. Per-start bootstrap PCG64 2305005.")
    for name,q in (("Gaussian",gaussian),("midpoint",mid)):
        stat.mean(name+" change",q-at0)
        stat.mean(name+" absolute change",abs(q-at0))
    for j,name in enumerate(METHODS):
        plus,minus=w[:,j].T
        print(name,"mean movement ±",np.mean(plus-at0),np.mean(minus-at0))
        for key,b in (("initial",at0),("Gaussian",gaussian),("midpoint",mid)):
            stat.mean(name+" brackets "+key,(plus>b)&(minus<b))
        stat.div(name+" midpoint nonlinearity",((plus+minus)/2-mid)**2,(plus-minus)**2/4)
    select=w[:,0]
    stat.mean("forecast optimal half over mid",select[:,0]-mid)
    stat.mean("forecast other half over mid",select[:,1]-mid)
    stat.mean("forecast optimal half over N",select[:,0]-gaussian)
    stat.mean("forecast other half over N",select[:,1]-gaussian)
    pred=pre["pred"][row,0,e]
    stat.mse("antisymmetric half forecast MSE",np.stack([pred,-pred],1)/2,select-mid[:,None])
    print("targets with plus > initial > minus",*seeds[(select[:,0]>at0)&(select[:,1]<at0)])
    np.savez_compressed(folder/"anchors.npz",seeds=seeds,edge=e-D,initial=at0,
                        gaussian=gaussian,mid=mid,observed=w)
    seal(folder,"anchors.npz")


if __name__=="__main__":
    main()
