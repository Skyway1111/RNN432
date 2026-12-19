"""Treat direct input strength as a choice of units while exchanging normalized connections."""
import numpy as np
from time import process_time
from cube import (read, readouts, design, choose, field, orientation, basis, factor, out)
from learn import forecast, run
import sys

levels=[1024,4096,8192]
def build(cut,q):
    J=design(q)
    back=J[-1]
    # Ratio of scales after flipping just the two direct inputs.
    ratio=factor(cut[0],q)
    # J for each group gives either native scale or swapped scale. A always determines the target.
    r=np.where(J==np.arange(432),1.,ratio)
    t=np.where(np.arange(32)[:,None]%2,ratio,1.)
    U=t/r
    raw=cut[:,J].transpose(1,0,2)
    moved=raw*np.stack([U,1/U,1/U**2],axis=1)
    np.testing.assert_allclose(moved[::-1],moved[:,:,back],atol=2e-14)
    np.testing.assert_array_equal(moved[[0,-1]],raw[[0,-1]])
    return raw,moved

def verify(ages=levels):
    x=np.random.default_rng(884864).normal(size=(512,10))
    for age in ages:
        c=read(865000,age); q=choose(c,x); j,k=q
        a,b=build(c,q)
        def evaluate(p):
            h,z=field.states(field.unpack(p,16,10),x)
            return (h[1:],z)
        ratio=factor(c[0],q)
        for f,g in zip(b[::2],b[1::2]):
            h,z=evaluate(f[0]);l,y=evaluate(g[0])
            np.testing.assert_allclose(h*ratio[:16],l,atol=1e-11)
            np.testing.assert_allclose(z,y,atol=2e-11)
            np.testing.assert_allclose(readouts(f[0],x)[[0,1,2,3,5,6]],readouts(g[0],x)[[0,1,2,3,5,6]],atol=2e-10)
        print(age,q,c[0,q],np.max(ratio))
        if age==4096:
            F=np.asarray([*a[:2],*b[:2],b[-1],b[-2]])
            pre=forecast(F,age,[8])
            post=run(F,age,884870,[8])
            print('max forecast,train full permutation at 8',abs(pre[0,2]-pre[0,-2,design(q)[-1]]).max(),abs(post[0,2][:,design(q)[-1]]-post[0,-2]).max())
def profiles():
    x=np.random.default_rng(884864).normal(size=(512,10))
    for age in levels:
        states=[read(865000+i,age) for i in range(12)]
        pairs=[choose(c,x) for c in states]
        r=np.array([abs(c[0,q[0]]/c[0,q[1]]) for c,q in zip(states,pairs)])
        print(age, 'ratios (1/2)',r.round(2))
        for name,g in [('raw',0),('gauge',1)]:
            t=process_time()
            rr=[]
            for c,q in zip(states,pairs):
                a=build(c,q)[g]
                p=forecast(a[:16],age,[256,1024],block=4)
                bs=np.concatenate([a[None,:16,0],p],axis=0)
                s=np.stack([np.stack([readouts(w,x) for w in batch]) for batch in bs])
                w=orientation(s,q);w=np.concatenate([w,-w[:,::-1]],1)
                rr.append(w)
            w=np.array(rr)
            for k in [1,0,2]:
                z=w[:,:,:,k]
                c=z@basis()/32
                v=(c*c).mean(0)
                print(age,name,'read',k,'N and mean shifts',np.c_[z[:,:,0].mean(0),c[:,:,[1,2,4,8,16]].mean(0)].round(3))
                print('power',np.c_[v[:,[1,2,4,8,16]],v.sum(1)].round(3),'changes from earliest', np.mean(z[:,1:]!=z[:,:1],axis=(0,2)))
            print('time',process_time()-t,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':verify()
    if sys.argv[1]=='profile':profiles()
