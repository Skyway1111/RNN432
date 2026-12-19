"""Late crossings and same-cost rechecks on the published gap-time rays."""
import numpy as np
from scipy.special import ndtr, ndtri
import flow
from common import CAPS, STREAM, I, P, classify, fn, sha, unpack

_detail = fn('detail','detail',[P,P,P,I,P,P])
WATCH = ('all','last','uniform','lead','T','any','Tweak','combined','none')
EXTRA = .31


def axes(f):
    a,b,c,s=f[:,10:14].astype(int).T
    j=np.arange(2*len(f))
    h=j//2
    q=np.where(j%2,b[h],a[h])
    p=np.where(s[h],np.where(j%2,a[h],b[h]),c[h])
    t=np.where(s[h],c[h],np.where(j%2,a[h],b[h]))
    assert ((p!=q)&(p!=t)&(q!=t)).all()
    return h,p,q,t


def detail(w,f,r,c):
    n=int(c[3]+c[4])
    a=np.empty((2*n,24),'f')
    d=np.zeros(1,np.int32)
    _detail(w.ctypes.data,f.ctypes.data,r.ctypes.data,n,a.ctypes.data,d.ctypes.data)
    k,old,win,anchor=a[:,:4].astype(int).T
    assert anchor.sum()==c[1] and ((anchor==1)&(k>0)).sum()==c[2]
    assert (1-anchor).sum()==c[5] and (k>=2).sum()==c[6] and (k==3).sum()==c[7]
    return a,int(c[0]-d[0])


def shifted(g,p,q,d):
    x=g[:,:10].astype(float)
    i=np.arange(len(p))
    e=np.exp(-d)
    x[i,p]=-ndtri(ndtr(-x[i,p])*e*e)
    x[i,q]=-ndtri(ndtr(-x[i,q])*e)
    return x


def logit(w,x):
    a,r,o=unpack(w)
    h=np.zeros((len(x),16))
    for u in x.T:
        h=np.maximum(h@r.T+u[:,None]*a,0)
    return h@o.T


def chord(left,right,dl,dr,bend,q):
    tied=np.arange(10)[None,:]<q[:,None]
    a=(left>0)|((left==0)&tied)
    b=(right>0)|((right==0)&tied)
    x=np.divide(left,left-right,out=np.zeros_like(left),where=(left!=right))
    lo=np.where(a,x,0).max(1)
    hi=np.where(b,x,1).min(1)
    def survival(v):
        u=v/(v+bend*np.exp(.5*(dl-dr))*(1-v))
        return ((1-u)*np.exp(-dl)+u*np.exp(-dr))**3
    return np.where((a&b).any(1)|(lo>=hi),0,survival(lo)-survival(hi))


def early(w,g,p,q,s,d0,d,earlier,now,eligible,bend):
    # Re-open the final chord of exactly the same checked winners.
    j=np.nonzero(eligible)[0]
    z=np.zeros(len(p))
    if not len(j):
        return z
    y=g[j];a,b=p[j],q[j];i=np.arange(len(j))
    l=d0[j];r=d[j];mid=(l+r)*.5
    x=shifted(y,a,b,mid)
    center=logit(w,x)
    v=center-center[i,b,None]
    def gap(t):
        x=shifted(y,a,b,t)
        return np.where(s[j],x[i,a]-x[i,b],x[i,b])
    gl,gm,gr=gap(l),gap(mid),gap(r)
    u=gap((l+mid)*.5);h=gap((mid+r)*.5)
    z[j]=(chord(earlier[j],v,l,mid,(u-gl)/(gm-u),b)
          +chord(v,now[j],mid,r,(h-gm)/(gr-h),b)
          -chord(earlier[j],now[j],l,r,bend[j],b))
    return z


def checks(w,f,r,c,seed):
    detail0,active=detail(w,f,r,c)
    k,old,winner,anchor=detail0[:,:4].astype(int).T
    h,p,q,t=axes(f[:len(k)//2])
    band=np.maximum(1,np.minimum(p,q))
    i=np.arange(len(p))
    eligible=(k>0)&(winner==1)
    s=f[h,13].astype(int)
    d0=r[s,old].astype(float); d=r[s,k].astype(float)
    earlier,now=detail0[:,4:14].astype(float),detail0[:,14:].astype(float)
    delta=(now-earlier)/np.maximum(1e-7,d-d0)[:,None]
    weight=1/np.bincount(s)[s]*np.where(s,1/3,2/3)
    remain=np.exp(-3*d)
    lead=-now.copy()
    lead[i,q]=np.inf
    weak=lead.min(1)/np.maximum(1e-7,np.ptp(now,axis=1))
    tau=np.divide(lead,delta,out=np.full_like(lead,np.inf),where=delta>0)
    tau[i,q]=np.inf
    crossing=tau[i,t]
    T=np.where(np.isfinite(crossing),-d-crossing,-np.inf)
    all_t=np.min(tau,axis=1)
    speed=np.where(eligible,delta[i,t]/np.maximum(1.e-10,lead[i,t]),0)
    scores=[None,None,None,-weak,T,-d-all_t,speed,
            np.maximum(-d-all_t,-d-weak*15.)]
    take=np.zeros((len(WATCH),len(i)),bool)
    take[0]=eligible
    take[1]=eligible&(p==9)
    rng=STREAM(seed)
    for b in range(1,9):
        ix=rng.permutation(i[eligible&(band==b)])
        count=take[1,ix].sum()
        for j,z in enumerate(scores[2:],2):
            order=ix if z is None else ix[np.argsort(-z[ix],kind='stable')]
            take[j,order[:count]]=True
    cost=take@(464+288*(9-band))
    assert np.all(cost[1:-1]==cost[1])
    x=shifted(f[h],p,q,d+EXTRA)
    y=logit(w,x)
    future=y-y[i,q,None]
    wrong=y.argmax(1)!=q
    end=np.divide(lead,future+lead,out=np.ones_like(lead),where=(future>0)&eligible[:,None])
    lost=np.where(wrong&eligible,np.exp(-3*(d+EXTRA*end.min(1))),0.)
    assert np.all((lost>=0)&(lost<=remain))
    bend=np.where(old==k-1,f[h,20+k],1.)
    mid=early(w,f[h],p,q,s,d0,d,earlier,now,eligible,bend)
    return dict(mid=mid,flags=take,cost=cost,weight=weight,last=d,loss=lost,eligible=eligible,
                falling=np.isfinite(crossing)&eligible,active=active,anchor=anchor,k=k,
                p=p,q=q,t=t,win=winner.astype(bool))


def evaluate(w,f,a,seed,levels):
    # Independent uniform strata in residual survival, conditional on each terminal knot.
    h,p,q,t=axes(f[:len(a['p'])//2])
    n=len(h)
    e=np.zeros((2,2,n))
    for half in range(2):
        rng=STREAM([*seed,half])
        for j in range(0,levels,8):
            u=(rng.uniform(size=(8,n))+np.arange(j,j+8)[:,None])/levels
            d=a['last']-np.log(u)/3
            x=shifted(f[np.tile(h,8)],np.tile(p,8),np.tile(q,8),d.ravel())
            winner=classify(w,x.T.copy())[0].reshape(8,n)
            e[half,0]+=(winner!=q).sum(0)
            e[half,1]+=(winner==t).sum(0)
    e*=np.exp(-3*a['last'])/levels
    take=a['flags']; wt=a['weight']
    miss=e[:,0]
    corr=a['loss']
    mass=take@(wt*miss.mean(0))
    delta=take@(wt*corr)
    trueT=take@(wt*e[:,1].mean(0))
    assert np.all(trueT<=mass+1e-15)
    before=take@(wt*miss[0]*miss[1])
    after=take@(wt*(miss[0]-corr)*(miss[1]-corr))
    late=take@(wt*(corr>0))
    false=take@(wt*corr*(miss.mean(0)==0))
    mid=take@(wt*a['mid'])
    return np.stack([take.sum(1),a['cost'],mass,trueT,delta,before,after,late,false,
                     take@a['falling'].astype(int),mid],axis=1)


def dev(n):
    from common import panel
    f,r=flow.geometry(16)
    x=[]
    for i,w in enumerate(panel(2340000)[0,:n]):
        y,c,z=flow.eval_set(w,f,r,int(CAPS[3]),rays=True)
        a=checks(w,f,r,c,[2340500,i])
        x.append(evaluate(w,f,a,[2340501,i],16))
    m=np.mean(x,0)
    print(*WATCH)
    print('counts, work, mass, T, corr, before, after, late, no observed misses, falling')
    print(np.round(m[:,[0,2,3,4,5,6,9,10]],7))
    print('relative to uniform',m[:,2]/m[2,2])


if __name__=='__main__':
    import sys
    dev(int(sys.argv[1]))
