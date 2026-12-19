"""Independent piece-by-piece reconstruction and auxiliary replay of frozen forecasts."""
import sys
from ctypes import c_double,c_long
from functools import cache
from time import process_time

import numpy as np
from scipy.special import ndtr,betaincinv

from az.native import kernel, F64, I32, INT
from az.estimators import rank
import refine
import gap
import parent_audit
from common import CAPS, CACHE, GROUPS, LEVEL, NS, ROOT, STREAM, dev, read, sha, weights
from knot import duplicate


def line(w,x,index,H):
    """Explicit intervals; carry a fresh affine map per piece, never a list of slope jumps."""
    i,j,k=map(int,index)
    U=x[k]
    h=np.maximum(0.,w.Wi*x[0])
    paid=17
    addon=0
    for t in range(1,k):
        h=np.maximum(0.,w.Wh@h+x[t]*w.Wi)
        active=np.count_nonzero(h)
        paid+=32+16*active
        addon+=16*(16-active)-16
    paid+=16
    edges=np.array([U,H])
    left=(w.Wh@h+U*w.Wi)[None]
    velocity=w.Wi[None]
    roots=0
    for t in range(k,10):
        m=w.Wh if t<9 else w.Wo
        d=len(m)
        right=left+np.diff(edges)[:,None]*velocity
        on=int((left[0]>0).sum())
        paid+=16+2*d*on+33*len(left)
        addon+=2*d*(16-on)-16
        # An inherited change need only travel through a unit with nonzero outgoing derivative change.
        diff=np.diff(velocity,axis=0)
        through=(left[1:]>0)&(diff!=0)
        paid+=32*len(diff)+d*through.sum()
        addon+=(16*d-16)*len(diff)-d*through.sum()
        row,col=np.nonzero(left*right<0)
        zeros=edges[row]-left[row,col]/velocity[row,col]
        inversions=0
        if len(zeros)>1:
            inversions=np.triu(zeros[:,None]>zeros[None,:],1).sum()
        paid+=(4+d)*len(zeros)+inversions
        roots+=len(zeros)
        new=np.sort(np.r_[edges,zeros])
        seg=np.searchsorted(edges,new[:-1],side="right")-1
        start=left[seg]+(new[:-1]-edges[seg])[:,None]*velocity[seg]
        mid=start+np.diff(new)[:,None]*velocity[seg]/2
        left=np.maximum(start,0.)@m.T
        velocity=(velocity[seg]*(mid>0))@m.T
        edges=new
        if t<9:
            left+=x[t+1]*w.Wi
            paid+=16

    # Clip each affine piece directly against all nine logit half-spaces.
    answer=[]
    arcs=pieces=0
    paid+=3*10+26+10*(len(edges)-2)
    for q,a,b in [(j,U,x[j]),(k,x[j],x[i]),(i,x[i],H)]:
        mass=0.
        end=None
        for z in range(len(left)):
            l=max(a,edges[z])
            r=min(b,edges[z+1])
            if r<=l:
                continue
            pieces+=1
            paid+=27
            g=left[z]-left[z,q]
            s=velocity[z]-velocity[z,q]
            g0=g+(l-edges[z])*s
            g1=g+(r-edges[z])*s
            bad0=(g0>0)|((g0==0)&(np.arange(10)<q))
            bad1=(g1>0)|((g1==0)&(np.arange(10)<q))
            if np.any(bad0&bad1):
                continue
            paid+=6*(bad0.sum()+bad1.sum())
            u=max(l,edges[z]+np.max(-g[s<0]/s[s<0],initial=-np.inf))
            v=min(r,edges[z]+np.min(-g[s>0]/s[s>0],initial=np.inf))
            if v>u:
                mass+=ndtr(-u)-ndtr(-v)
                if end!=u:
                    arcs+=1
                end=v
        answer.append(mass/(ndtr(-U)-ndtr(-H)))
    paid+=25*arcs
    return np.array([*answer,paid,paid+addon,roots,pieces,arcs])


@cache
def coalesced():
    """Private diagnostic only. Coalesce equal input coordinates before rectifying."""
    cpp=(CACHE/"sweep.cpp").read_text()
    old="Vec delta=ev[l].v;"
    replacement="""Vec delta=ev[l].v;
            while (l+1<ev.size() && ev[l+1].x==hi) {
                charge(16);
                ++l;
                for (int u=0;u<16;++u) delta[u]+=ev[l].v[u];
            }
            Vec combined=delta;"""
    assert cpp.count(old)==1 and cpp.count("s[u]+=ev[l].v[u]")==1
    path=CACHE/"combined.cpp"
    path.write_text(cpp.replace(old,replacement).replace("s[u]+=ev[l].v[u]","s[u]+=combined[u]"))
    return kernel(path,"sweep",(INT,c_double,F64,F64,F64,F64,I32,c_long,F64),
                  "-march=native","-mprefer-vector-width=512","-fno-math-errno")


def compare(w,n):
    x,idx,_,s,f,H=refine.grid(n)
    out=np.zeros((len(x),8))
    mats=[np.ascontiguousarray(v.T) for v in w]
    setup=refine.SETUP+refine.LINE*len(x)
    cap=n*LEVEL
    coalesced()(len(x),H,*mats,x,idx,cap-setup,out)
    num=np.count_nonzero(out[:,3])
    y=float((f*out[:,:3]).sum())
    cost=setup+int(out[:,3].sum())
    if num!=len(x):
        cost=cap
        y=y/(f[:num]*s[:num]).sum() if num else .1
    return y,cost


def check(w,seed,log=False):
    rng=STREAM(seed)
    x,idx,_,_,_,H=refine.grid(8)
    sel=np.array([rng.choice(np.where(idx[:,2]==k)[0]) for k in range(2,10)])
    a=refine.sweep(w,x[sel],idx[sel],H)
    b=np.array([line(w,x[h],idx[h],H) for h in sel])
    dev=abs(a-b)
    if log and dev[:,3:].max()>0:
        print("line work differences",seed,sel,dev[:,3:])
    return np.array([dev[:,:3].max(),np.count_nonzero(dev[:,3:].max(1)),dev[:,3:].max()])


def dual(w,n):
    cap=n*LEVEL
    f,r=gap.geometry(gap.multiplicity(cap))
    _,s,z=gap.predict(gap.pack(w),f,r,cap,gap.PRIMARY,True)
    v,c=parent_audit.replay(w,f,r,cap)
    # Independent of sparse continuation: full dense replay from the first changed input.
    _,_,full=gap.predict(gap.pack(w),f,r,100000000,gap.NO_SPLIT,True)
    _,_,dense=gap.predict(gap.pack(w),f,r,100000000,gap.DENSE,True)
    return np.array([abs(v-z).max(),np.max(abs(s-c)),abs(full-dense).max()])


def review(test):
    w=duplicate()
    assert abs(compare(w,64)[0]-.1)<1e-12
    for n in (1,8,256):
        u=STREAM(2250040+n).random(110*n)
        err=abs(refine.fourth(u)-betaincinv(7,4,u)).max()
        idx,s=refine.coordinates(n,STREAM(refine.LAYOUT))
        x,ids,_,span,f,H=refine.grid(n)
        np.testing.assert_array_equal(idx,ids)
        np.testing.assert_allclose(np.sum(f*span),1.,atol=1e-14)
        col=idx[:,[1,2,0]]
        np.testing.assert_allclose(np.bincount(col.ravel(),weights=(f*span).ravel()),.1)
        print("beta and weights",n,err)
    if test:
        for i in range(6):
            w=dev(i)
            print(i,check(w,[2250041,i],True),dual(w,8))
        return
    stats=[]
    knots=[]
    checks=[]
    gauge=[]
    for g in range(len(GROUPS)):
        record=read(ROOT/f"pred{g:02}.npz")
        for i in range(NS[g]):
            w=weights(g,i)
            assert sha(w.flat())==record["model"][i]
            for b in ([3,8] if g<3 else [3]):
                v,c=compare(w,int(CAPS[b])//LEVEL)
                y,r=record["table"][i,b,0,:2]
                knots.append((g,i,b,abs(v-y),abs(c-r)))
            if i<32:
                stats.append(check(w,[2248001,g,i]))
            if i<4:
                checks.append(dual(w,8))
            if i<8:
                rng=STREAM([2248002,g,i])
                p=rng.permutation(16)
                d=np.exp2(rng.integers(-3,4,16))
                other=type(w)(w.Wi[p]*d,w.Wh[p][:,p]*d[:,None]/d,w.Wo[:,p]/d)
                for method,j in [(refine,0),(rank,1),(gap,2)]:
                    y,c=method.estimate(other,7200000)
                    v,r=record["table"][i,3,j,:2]
                    gauge.append((g,i,j,y-v,c-r))
        print("group",g,"cumulative max line deviation",np.max(stats,0),
              "gap",np.max(checks,0),"knot",np.max(knots,0)[3:],"CPU",round(process_time(),2))
    print("lines",len(stats)*8,"work mismatch count",int(np.sum(stats,0)[1]))
    print("knot audits",len(knots),"different p or work",np.sum(np.any(np.array(knots)[:,3:]!=0,axis=1)))
    print("gauge tests",len(gauge),"max |p| by method",
          np.max(abs(np.array(gauge)[:,-2].reshape(-1,3)),0),"work differences",
          np.count_nonzero(np.array(gauge)[:,-1].reshape(-1,3),axis=0))
    np.savez_compressed(ROOT/"audit.npz",line=stats,knot=knots,gauge=gauge,gap=checks)


if __name__=="__main__":
    review(sys.argv[1]=="dev")
