"""Alternative audit. Form all pair intersections in each ReLU cell, take direct winners."""
import sys
from study import *

def logits(params,r,x,d):
    a,o=params[:d],params[d:].reshape(d,-1)
    return np.maximum(x[:,None]*a+r,0)@o

def boundaries(params,r,d):
    a,o=params[:d],params[d:].reshape(d,-1)
    i,j=np.triu_indices(o.shape[1],1)
    r0=-r[a!=0]/a[a!=0]
    cuts=np.unique(np.r_[-10.,r0[(r0>-10)&(r0<10)],10.])
    left,right=cuts[:-1],cuts[1:]
    gates=r+(.5*(left+right))[:,None]*a>0
    m,b=(gates*a)@o,(gates*r)@o
    den=m[:,i]-m[:,j]
    with np.errstate(invalid='ignore',divide='ignore'): root=(b[:,j]-b[:,i])/den
    interior=(gates.sum(1)[:,None]>=2) & (root>left[:,None]) & (root<right[:,None])
    return np.unique(np.r_[cuts,root[interior]])

def deduce(x,w,d,dw=None):
    # Independent recursion, differentiating each matrix-vector product in column orientation.
    a,r,o=unpack(w,d)
    dh=h=np.zeros(d)
    if dw is not None: da,dr,do=unpack(dw,d)
    for t in x:
        z=r@h+t*a
        if dw is not None: dh=(dr@h+r@dh+t*da)*(z>0)
        h=np.maximum(z,0)
    return r@h if dw is None else r@h+r@dh+dr@h

def recount(p,row,real,pred,mode=0):
    """Exact independent intersections. Verify every unconditional and conditional mass."""
    d,n=p.d,p.n
    x=p.x[row]
    a,b=x.argsort()[-1:-3:-1]
    s,m=x[b],x[a]
    off=ndtr(s)-ndtr(-m)
    models=[p.base,real,pred]
    cuts=[np.array([s,m])]
    for z in models: cuts.append(boundaries(z[0],z[1][row],d))
    regions=np.unique(np.concatenate(cuts))
    v=.5*(regions[1:]+regions[:-1])
    prob=ndtr(regions[1:])-ndtr(regions[:-1])
    before,new,estimate=[logits(z[0],z[1][row],v,d) for z in models]
    order=np.argsort(-before,axis=1,kind='stable')
    i=order[:,0]
    j=estimate.argmax(axis=1)
    k=new.argmax(axis=1)
    if mode==4:
        allowed=np.zeros_like(estimate,dtype=bool)
        np.put_along_axis(allowed,order[:,:2],True,axis=1)
        j=np.where(allowed,estimate,-np.inf).argmax(1)
    y=np.where(v<s,b,np.where(v>m,a,n-1))
    q=np.zeros(n)
    q[a]=1
    q[b]=-1
    band=(v>s).astype(int)+(v>m).astype(int)
    score=(q[j]-q[i])*(band-1+off)/2
    changed=(i!=j)
    right=j==k
    win=y==j
    lose=y==i
    wrong=~win & ~lose
    pair=(q[i]*q[j]!=0)
    other=(~np.isin(i,[a,b,n-1])) | (~np.isin(j,[a,b,n-1]))
    skipped=order[:,1]!=j
    absent=~np.isin(j,np.unique(i))
    vals=[score,win.astype(int)-lose.astype(int)]
    for z in (changed,wrong,win,lose,skipped,absent,other,pair):
        vals.extend((z,z & right))
    for z in (score,abs(score)):
        if z is not score: vals.append(z)
        vals.extend((z*pair,z*(~pair & ~other),z*other))
    vals.extend([band==j for j in range(3)])
    vals.extend([(band==j)&right for j in range(3)])
    vals.extend((i!=k,wrong & other,wrong & other & right,win & other,lose & other))
    return np.array(vals)@(prob*changed)

def preflight():
    for g in (4,5):
        d,n=sz(g)
        w=raw(g)[0][0,0].astype(float)
        step=prior(g,0)[0][0]
        err=np.zeros(5)
        p=Prefix(w,draw(g,0,7,128),d)
        r=p.full(step)[0]
        z=p.linear(step)
        y,_=p.sweep([p.base,r,z,variant(z,4)])
        for row,x in enumerate(p.x):
            err[0]=max(err[0],np.max(abs(deduce(x,w,d)-p.b[row])))
            err[1]=max(err[1],np.max(abs(deduce(x,w,d,step)-z[1][row])))
            for j,(m,code) in enumerate(((r,0),(z,1),(z,4))):
                err[2+j]=max(err[2+j],np.max(abs(y[j,row]-recount(p,row,r,m,code))))
        assert err.max()<1.e-9,err
        print('independent all-pair preflight, b db full L top2',g,err)
        # Deliberate exact ties and a fully dead final state.
        for trial in (np.zeros_like(w),w.copy()):
            trial[-d:]=trial[-2*d:-d]
            p=Prefix(trial,draw(g,0,8,30),d)
            z=p.linear(step)
            r=p.full(step)[0]
            y,_=p.sweep([p.base,r,z,variant(z,4)])
            for row in range(len(p.x)):
                for j,(m,code) in enumerate(((r,0),(z,1),(z,4))):
                    np.testing.assert_allclose(y[j,row],recount(p,row,r,m,code),atol=1.e-10,rtol=1.e-10)
        print('ties and dead states pass')

if __name__=='__main__': preflight()
