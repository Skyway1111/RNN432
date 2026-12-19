"""Uncollapsed FP64 network, independent interval algebra and arithmetic replay."""
import sys
import math
import numpy as np
from scipy.special import ndtr, betainc
from scipy.integrate import quad

from common import CAPS, I, P, STREAM, classify, fn, group, scalar, unpack
from controls import affine_nodes
from forecast import anchor, as_physical
import line
import policy


def geometry():
    plain=fn('scalar','construct',[I,I,I,P])
    print('coordinate audits k, SIMD vs scalar, shift params, E(weight), E(sum x), E(sum x²), Latin exceptions')
    for k,m in enumerate(line.MULT):
        g=line.geometry(k)
        check=np.zeros_like(g)
        plain(m,line.SEED,int(k>=4),check.ctypes.data)
        np.testing.assert_allclose(g,check,atol=1e-6,rtol=2e-6)
        alt=as_physical(g[:,:24])
        np.testing.assert_allclose(g[:,24:],alt[:,24:],atol=1e-6,rtol=2e-6)
        a,b,c,s=g[:,10:14].astype(int).T
        n=np.arange(len(g))
        x=g[:,:10].astype(float)
        np.testing.assert_array_equal(x[n,a],x[n,b])
        T=np.where(s,x[n,c],x[n,a])
        M=np.where(s,x[n,a],x[n,c])
        free=np.ones(10,bool)
        mask=np.broadcast_to(free,x.shape).copy()
        mask[n,a]=mask[n,b]=mask[n,c]=False
        low=x[mask].reshape(-1,7)
        assert np.all(M>=T) and np.all(low.max(1)<=T)
        u=np.column_stack([betainc(8,3,ndtr(T)), (ndtr(-M)/ndtr(-T))**(1+s),ndtr(low)/ndtr(T[:,None])])
        tag=1000*s+(100*c+10*np.minimum(a,b)+np.maximum(a,b))*(k>=4)
        errors=0
        for v in np.unique(tag):
            z=u[tag==v]
            ordered=np.sort(z*len(z),axis=0)-np.arange(len(z))[:,None]
            assert ordered.min()>-.002 and ordered.max()<1.002
            errors+=np.count_nonzero((ordered<0)|(ordered>1))
        hh,p,q,t=policy.axes(g)
        for aa,bb in ((p,q),(p,t),(q,t)):
            assert np.all(np.bincount(10*aa+bb,minlength=100).reshape(10,10)[~np.eye(10,dtype=bool)]==m)
        alpha=2*M+x[n,a]
        first=(3/g[:,26].astype(float)-alpha)/5
        second=(1-alpha*first)/5
        weight=g[:,27].astype(float)
        mean=np.average(x.sum(1)+3*first,weights=weight)
        square=np.average((x*x).sum(1)+2*alpha*first+5*second,weights=weight)
        print(k,np.max(abs(check-g)),np.max(abs((g[:,25:]-alt[:,25:])/alt[:,25:])),
              weight.mean(),mean,square,errors)
        if k==8:
            assert abs(weight.mean()-1)<.005 and abs(mean)<.05 and abs(square-10)<.1
            for j in (np.argmin(alpha),len(n)//2,np.argmax(alpha)):
                a0=alpha[j]
                L=quad(lambda t: np.exp(-a0*t-2.5*t*t),0,np.inf,epsabs=1e-13)[0]
                assert abs(L*3-g[j,26])<1e-6
                for d in (.03,.2,.65,1.):
                    t=g[j,26]*d
                    exact=quad(lambda z: np.exp(-a0*z-2.5*z*z),t,np.inf,epsabs=1e-13)[0]/L
                    close=math.erfc(g[j,24]+math.sqrt(2.5)*t)*g[j,25]
                    assert abs(exact-close)<2e-6


def neural(w,x):
    a,r,o=unpack(w)
    h=np.zeros(16)
    z=[]
    for v in x:
        step=r@h+a*v
        z.append(step)
        h=step.clip(min=0)
    return o@h,np.array(z)


def clip(l,h,dl,dh,q,survive):
    # Intersect each inequality independently in the original interval coordinate.
    low,high=dl,dh
    for i,(a,b) in enumerate(zip(l,h)):
        if i==q:
            continue
        if a==b:
            if a>0 or (a==0 and i<q):
                return 0.
        elif b>a:
            high=min(high,dl-a*(dh-dl)/(b-a))
        else:
            low=max(low,dl-a*(dh-dl)/(b-a))
    return survive(low)-survive(high) if low<high else 0.


def exact(w,g,k,cap):
    b=line.schedule(k).astype(float)
    knots=b[:12].reshape(2,6)[:,:int(b[12])]
    counters=np.zeros(12,np.int64)
    counters[0]=2048+len(g)*850
    masses=[]
    positions=policy.axes(g)

    def charge(z,layer):
        counters[10]+=256*(10-layer)-16*np.count_nonzero(z[layer:9]>0)-10*np.count_nonzero(z[9]>0)

    for j,face in enumerate(g.astype(float)):
        a0,a1,solo,up=face[10:14].astype(int)
        starts=[max(1,min(a0,a1 if up else solo)),max(1,min(a1,a0 if up else solo))]
        segments=min(int(abs(b[16])),int(b[12]))
        reserve=2798+320*segments+sum(528+288*(9-i) for i in starts)*(int(b[12])+segments)
        if counters[0]+reserve>cap:
            break
        counters[1]+=1
        counters[0]+=2798
        x=face[:10]
        y,z=neural(w,x)
        charge(z,1)
        def sf(t):
            return math.erfc(face[24]+math.sqrt(2.5)*face[26]*t)*face[25] if t else 1.
        for side,first in enumerate(starts):
            _,p,q,t=(a[2*j+side] for a in positions)
            def at(d):
                xx=x.copy()
                xx[p]+=2*face[26]*d
                xx[q]+=face[26]*d
                value,pre=neural(w,xx)
                return value-value[q],pre
            def update(h,idx):
                counters[0]+=528+288*(9-idx)
                counters[7]+=9-idx
                charge(h,idx)
            rival=np.arange(10)!=q
            dl=0.;l=y-y[q];left=z
            win=l.argmax()==q
            root=0;mass=0.
            if win:
                counters[2]+=1
                test=b[13]*(.5 if not up and p<q else 1.)
                if p!=9 and -l[rival].max()>test*np.ptp(l):
                    masses.append(1.)
                    continue
                root=int(b[17])
                counters[3]+=1
            for m in range(root,len(knots[up])):
                dh=knots[up,m]
                h,right=at(dh)
                update(right,first)
                counters[4]+=1
                old=clip(l,h,dl,dh,q,sf)
                leftloss=(l>0)|((l==0)&(np.arange(10)<q))
                rightloss=(h>0)|((h==0)&(np.arange(10)<q))
                if m<b[16] and not (leftloss&rightloss).any() and (leftloss|rightloss).any():
                    changed=first
                    if not (min(p,q)==0 and x[0]<0 and x[0]+face[26]*dh*(2 if p==0 else 1)>=0):
                        while changed<10:
                            counters[0]+=16
                            counters[9]+=1
                            if np.any((left[changed]>0)!=(right[changed]>0)):
                                break
                            changed+=1
                        counters[8]+=changed-first
                    if changed==10:
                        counters[6]+=1
                    else:
                        dm=(dl+dh)/2
                        v,center=at(dm)
                        update(center,changed)
                        counters[5]+=1
                        fine=clip(l,v,dl,dm,q,sf)+clip(v,h,dm,dh,q,sf)
                        old=fine+b[18]*(fine-old)
                mass+=old
                win=h.argmax()==q
                if win:
                    follow=(-h[rival].max()<=b[14]*np.ptp(h) or
                            np.any(h+b[15]*(h-l)/(dh-dl)>0))
                    if not follow:
                        break
                    if m+1<len(knots[up]):
                        counters[11]+=1
                l,left,dl=h,right,dh
            masses.append(np.clip(mass+(sf(dh) if win else 0),0,1))
    counters[10]=counters[0]-counters[10]
    return np.array(masses),counters


def verify(w,k):
    g=line.geometry(k)
    cap=int(CAPS[k])
    p,c,z=line.solve(w,g,line.schedule(k),cap,rays=True,trace=True,wide=True)
    m,cost=exact(w,g,k,cap)
    np.testing.assert_array_equal(c,cost)
    np.testing.assert_allclose(m,z[:len(m),0],rtol=0,atol=3e-6)
    p0=np.average(m,weights=g[:c[1],27].astype(float).repeat(2))
    assert abs(p-p0)<1e-7
    print('wide margin replay',k,'n',len(m),'max',abs(m-z[:len(m),0]).max(),
          'score error',abs(p-p0),'work',c[0],'sparse',c[10],flush=True)


def audit(dev=False):
    geometry()
    rng=STREAM(2340810 if dev else 2355000)
    w=group(1,dev)
    for i,k in ((0,0),(23,3),(120,8)):
        verify(w[i],k)
    changes=[]
    for j in range(24):
        i=int(rng.integers(192))
        a,r,o=unpack(w[i])
        p=rng.permutation(16)
        s=np.exp(rng.uniform(-1,1,16))
        alt=np.r_[a[p]*s,(r[p][:,p]*s[:,None]/s).ravel(),(o[:,p]/s).ravel()]
        x=rng.standard_normal((10,8192))
        y=classify(w[i],x)
        np.testing.assert_array_equal(y,scalar(w[i],x))
        np.testing.assert_array_equal(y,scalar(alt,x))
        for k in (0,3,8):
            args=line.geometry(k),line.schedule(k),int(CAPS[k])
            v,c,_=line.solve(np.stack([w[i],alt]),*args)
            wide,d,_=line.solve(np.stack([w[i],alt]),*args,wide=True)
            assert abs(wide[0]-wide[1])<1e-9
            assert line.estimate(unpack(w[i]),CAPS[k])==(float(v[0]),int(c[0,0]))
            changes.append([abs(v[0]-v[1]),abs(wide[0]-wide[1]),abs(v[0]-wide[0])])
    print('permutation plus positive scaling, max FP32, FP64, FP32 vs FP64',np.max(changes,axis=0))


if __name__=='__main__':
    audit('dev' in sys.argv)
