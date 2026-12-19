"""Event clocks refer to states. At lag zero an entrance has already occurred."""
from base import *
from theory import DOSE,SQ2,impulses,zero_pressure

H=16384
CLOCK=('route','L','D','sustain','ordinal','nEntry','firstLength','Y','at64Y','both','aD','sD','negativeEnd',
       'LX','Cpositive','everSide','bad','positiveEnd','leak','maxAbsAD','sustExit','DExit')
LAND=('L','D','root','plainL','plainD','first','hold','release')
LANDSIZE=len(LAND)

def support(w):
    a,b,c,k,l,j,d,e=np.moveaxis(w,-1,0)
    v=(l*a+j*b)*b-(c*a+k*b)*a
    return (d*e<0)&((a*b<0)|((a*b>0)&(a*d*v*(d*a+e*b)<0)))

def crossing(a,b,n):
    return 1 if a<b else 2 if b<a else 3 if a<n else 0

def sustained(mask):
    u,v=episodes(mask)
    q=np.flatnonzero(v-u>=64)
    return (int(u[q[0]]),int(v[q[0]]),int(q[0]+1)) if len(q) else (len(mask),len(mask),len(mask))

def clock(path,exact=False,p=1):
    w=path[:,0]
    n=len(w)
    a,b,c,k,l,j,d,e=w.T
    u,v=episodes(a<0)
    lt,dt=first(l>1),first(d>0)
    st,ex,num=sustained(a<0)
    stable,exitd,_=sustained(d>0)
    end=st+63 if st<n else n-1
    y=geometry.support(geometry.regions(w[-1],int(p)))==3 if exact else support(w[-1])
    ys=geometry.support(geometry.regions(w[end],int(p)))==3 if exact else support(w[end])
    if exact:
        assert (y,ys)==(support(w[-1]),support(w[end]))
    at=u[u<=min(st,lt,dt)]
    bad=(b<=0)|(e>=0)|(j>=0)|(-a*c>b)
    return np.array([crossing(lt,dt,n),lt,dt,st,num,len(u),v[0] if len(u) else n,
                     y,ys and st<n,first((l>1)&(d>0)),first((a<0)&(d>0)),stable,
                     a[-1]<0,first((a<0)&(l>1)),first(c>0),first(support(w)),bad[at].sum(),
                     d[-1]>0,(abs(a[at]*d[at])>.10).sum(),abs(a[at]*d[at]).max(initial=0.),ex,exitd])

def stops(path,t):
    """Each rule uses only states already reached, including the current update."""
    w=path[:,0];a,b,c,k,l,j,d,e=w.T
    n=len(a)
    cutoff=min(first(l>1),first(d>0))
    u,v=episodes(a<0)
    sel=np.full(LANDSIZE,n)
    eligible=(b>0)&(j<0)&(e<0)&(l<1-DOSE)&(d<-DOSE*SQ2)
    use=u[(u<cutoff)&eligible[u]]
    if len(use):
        _,z=impulses(path[use],t+use)
        controls=[abs(z[:,L]-1)<DOSE,abs(z[:,D])<DOSE*SQ2,abs(l[use]-STAR)<DOSE,
                  l[use]>.75,d[use]>-.35]
        for i,r in enumerate(controls):
            if r.any():
                sel[i]=use[first(r)]
    sel[5]=0
    onset,_,_=sustained(a<0)
    h=onset+63
    if h+1024<n and first(d>0)>h and l[h]>1 and j[h]<0 and k[h]<0 and b[h]>0 and e[h]<0:
        sel[6]=h
        win=w[h:h+1025]
        valid=(-win[:,A]*win[:,C]/win[:,B]>=.12)&(win[:,A]<0)&(win[:,D]<0)&(win[:,L]>1)&(win[:,J]<0)&(win[:,K]<0)
        if valid.any():
            sel[7]=h+first(valid)
    return sel

def episodes_data(path,t):
    """Entry diagnostics, frozen before the next batch. Include failed and censored entries."""
    w=path[:,0];a,b,c,k,l,j,d,e=w.T
    u,v=episodes(a<0)
    limit=min(first(l>1),first(d>0),sustained(a<0)[0])
    rows=np.zeros((len(u),4+24+8+3))
    rows[:,:4]=np.stack((t+u,v-u,v==len(a),u<=limit),1)
    rows[:,4:28]=path[u].reshape(-1,24)
    r=np.minimum(u+1,len(path)-1)
    rows[:,28:36]=(path[r,1]-.9*path[u,1])/.1
    rows[:,36:]=path[r,0][:,[A,L,D]]
    return rows

def critical(w):
    """At A<0, D<0, E<0; require the orientation used in the limit."""
    a,b,c,k,l,j,d,e=w.T
    active=(a<0)&(b>0)&(d<0)&(e<0)&(j<0)
    cut=(abs(a*d)<=.10)&(-b*e>20)&(abs(a*c/b)<=.05)
    return np.array([active.any(),(active&cut).any(),(active&(abs(l-STAR)<.10)).any(),
                     (active&cut&(abs(l-STAR)<.10)).any(),(active&cut&(l>STAR)&(l<0)).any(),
                     (active&cut&(abs(l-STAR)<.10)).sum(),(active&cut).sum()])

def long_signs(path):
    """Only the 1024-step diagnostic following the first completed persistent negative stretch."""
    w=path[:,0]
    a,b,c,k,l,j,d,e=w.T
    theta=-a*c/b
    g=zero_pressure(w)
    u,v=episodes(d>0)
    t=first(d>0)
    s,_,_=sustained(d>0)
    h=min(t,len(w)-1);z=min(s,len(w)-1)
    bad=(j>=0)|(k>=0)|(e>=0)|(a>=0)|(b<=0)|(theta<0)|(theta>1)|(l<=1)
    return np.array([t,s,first(g<0),first(theta>0),first(theta>1/3),first(theta>-STAR),
                     first(theta>.5),first(theta>1),len(u),v[0]-u[0] if len(u) else len(w),
                     g[h],g[z],theta[h],theta[z],bad[h],bad[z],bad[:min(s+1,len(w))].sum(),
                     int(s<len(w) and (d[s:s+64]>0).all()),l[h],l[z]])

def real_path(s,t,p,seed,stage):
    path=native(s,t,t+H,rng(seed,stage),True)
    q=clock(path,True,p)
    v=stops(path,t)
    st=int(q[3])
    order=episodes_data(path,t)
    cut=path[v.clip(max=H)].copy()
    cut[v>H]=0.
    hs=np.zeros(20)
    inside=np.zeros((3,3,3,8))
    theta=np.zeros(1025)
    if v[6]<=H:
        clip=path[v[6]:v[6]+1025]
        hs=long_signs(clip)
        theta=-clip[:,0,A]*clip[:,0,C]/clip[:,0,B]
        for k,lag in enumerate(hs[:3].astype(int)):
            if 0<lag<1024:
                j=v[6]+lag
                inside[k]=path[j-1:j+2]
    indices=[0,1,63,512,2048,8192,H,min(WARM-t,H),min(st,H),min(st+63,H),min(st+512,H)]
    return dict(clock=q,land=v,cut=cut,w=path[indices,0].copy(),long=hs,
                window=inside,theta=theta,terminal=path[-1].copy(),
                seen=critical(path[:WARM-t+1,0]),seenH=critical(path[:,0])),order
