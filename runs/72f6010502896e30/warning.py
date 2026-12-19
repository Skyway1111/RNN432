"""Which of #1951's unchecked tie winners will subsequently lose?"""
from study import *
from scipy.special import ndtr,ndtri
from policy import axes,logit
from time import process_time
import line
K=8
PROBE=.45
WATCH=('all','uniform','lead','raw','latest','knot','velocity','T','first','blend','pulse','probe','actual','short','scaled')
def anchor(w):
    g=line.geometry(K)
    pred,c,z=line.solve(w,g,line.schedule(K),int(CAPS[K]),rays=True)
    h,p,q,t=axes(g[:c[1]])
    take=(z[:len(q),1]==1)
    assert (p[take]!=9).all() and take.sum()==c[2]-c[3]
    weight=g[h,27].astype(float)
    return g[h[take]].astype(float),p[take],q[take],t[take],weight[take]/weight.sum(),float(pred),c

def cross(z,v):
    return np.divide(-z,v,out=np.full_like(v,np.inf),where=z*v<0.)

def scores(w,g,p,q,t):
    x=g[:,:10]
    n=len(q);i=np.arange(n);dx=np.zeros_like(x)
    dx[i,p]=2*g[:,26];dx[i,q]=g[:,26]
    z0=(2*x[i,p]+x[i,q])/np.sqrt(5)
    vscale=np.sqrt(5)*g[:,26]
    def survival(d):
        return ndtr(-z0-vscale*d)/ndtr(-z0)
    a,r,o=unpack(w)
    h=v=u=np.zeros((n,16))
    times=[];state=[];speed=[]
    for j in range(10):
        z=h@r.T+x[:,j,None]*a
        d=v@r.T+dx[:,j,None]*a
        times.append(cross(z,d))
        h=np.maximum(z,0.)
        v=(z>0)*d
        u=(z>0)*(u@r.T)+np.maximum(z+PROBE*d,0.)-h-PROBE*v
        state.append(z);speed.append(d)
    y=h@o.T
    dy=v@o.T
    lead=y[i,q,None]-y
    low=np.argmin(np.stack(times,1).reshape(n,160),axis=1)
    knot=np.stack(times,1).reshape(n,160)[i,low]
    at=np.where(np.isfinite(knot),knot,0.)
    k=low//16
    dv=np.zeros_like(h)
    for j in range(10):
        vj=k<j
        dv[vj]=(dv[vj]@r.T)*(state[j][vj]>0)
        rows=i[(j==k)&np.isfinite(knot)]
        dv[rows,low[rows]%16]=np.abs(speed[j][rows,low[rows]%16])
    jump=dv@o.T
    old=dy-dy[i,q,None]
    new=old+jump-jump[i,q,None]
    def first_time(v,b):
        return np.divide(np.maximum(b,0),v,out=np.full_like(b,np.inf),where=v>0)
    rate=first_time(old,lead)
    before=rate.min(1)
    after=at+first_time(new,lead-at[:,None]*old).min(1)
    when=np.minimum(before,knot)
    predicted=np.where(before<=knot,before,after)
    outsider=lead.copy();outsider[i,q]=np.inf
    margin=outsider.min(1)
    weak=margin/np.maximum(1e-12,np.ptp(y,axis=1))
    pulse=dy+(u@o.T)/PROBE
    exact=logit(w,x+PROBE*dx)
    other=(exact-y)/PROBE
    def sec(v):
        return first_time(v-v[i,q,None],lead).min(1)
    direct=sec(other)
    loss=np.where(exact.argmax(1)!=q,survival(direct),0.)
    first=survival(predicted)
    short=(logit(w,x+.04*dx)-y)/.04
    score=[None,None,-weak,-margin,p,-knot,-before,-rate[i,t],-predicted,
           first+.2*survival(before)-1.8*weak,-sec(pulse),-direct,loss,-sec(short),-margin/g[:,26]]
    return dict(x=x,dx=dx,alpha=z0,den=vscale,score=score,loss=loss,
                certain=(before<knot),hit=when,guaranteed=survival(when)-survival(knot),target=predicted,gate=k,
                disagree=y.argmax(1)!=q,weak=weak)

def select(w,seed):
    g,p,q,t,weights,pred,counts=anchor(w)
    d=scores(w,g,p,q,t)
    take=np.zeros((len(WATCH),len(q)),bool);take[0]=True
    band=np.maximum(1,np.minimum(p,q))
    gen=rng(*seed)
    for b in range(1,9):
        ix=gen.permutation(np.nonzero(band==b)[0])
        m=len(ix)//5
        for j,s in enumerate(d['score'][1:],1):
            ranked=ix if s is None else ix[np.argsort(-s[ix],kind='stable')]
            take[j,ranked[:m]]=True
    suffix=528+288*(9-band)
    cost=take@suffix
    assert np.all(cost[1:]==cost[1])
    shift=take@(weights*d['loss'])
    # Extra FMA units beyond a stored tie, with dense gate and readout prices.
    deriv=320+336*(9-band)+64*(10-band)
    turn=320+336*(9-d['gate'])
    paid=np.zeros(len(WATCH))
    paid[5:11]=deriv.sum()
    paid[8:10]+=turn.sum()
    paid[10]+=deriv.sum()
    paid[11:14]=suffix.sum()
    roll=take.sum(1)
    frozen=np.column_stack([roll,cost,paid,shift, take@d['certain'].astype(int),take@d['disagree'].astype(int),take@(weights*d['guaranteed'])])
    return d,p,q,t,weights,take,frozen,pred,counts

def truth(w,selector,seed,levels):
    d,p,q,t,wt,take,frozen,pred,counts=selector
    n=len(q)
    tally=np.zeros((2,n,4))
    for half in range(2):
        rr=rng(*seed,half)
        for j in range(0,levels,8):
            u=(rr.uniform(size=(8,n))+np.arange(j,j+8)[:,None])/levels
            gap=(-ndtri(u*ndtr(-d['alpha']))-d['alpha'])/d['den']
            x=d['x'][None]+gap[:,:,None]*d['dx'][None]
            y=classify(w,x.reshape(-1,10).T.copy())
            win=y[0].reshape(8,n)
            tally[half,:,0]+=(win!=q).sum(0)
            tally[half,:,1]+=(win==t).sum(0)
            tally[half,:,2]+=(win==p).sum(0)
            tally[half,:,3]+=((win!=q)&(gap<d['hit'])).sum(0)
    loss=tally[:,:,0]/levels
    mass=take@(wt[:,None]*tally.mean(0)/levels)
    true=take@(wt*loss[0]*loss[1])
    residual=take@(wt*(loss[0]-d['loss'])*(loss[1]-d['loss']))
    return np.column_stack([frozen,mass,true,residual,take@(wt[:,None]*loss.T)]),pred,counts
