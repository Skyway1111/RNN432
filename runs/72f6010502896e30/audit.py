"""Implementation checks on independent development weights, never accuracy labels."""
from study import *
import line
import closure
import design
import warning
import points
from scipy.special import ndtr
from sweep import sweep
from pick import mode

def logits_and_mask(w,x):
    a,r,o=unpack(w)
    h=np.zeros((16,len(x)));mask=[]
    for u in x.T:
        h=np.maximum(0.,r@h+a[:,None]*u)
        mask.append(h>0.)
    return (o@h).T,np.vstack(mask).T

def warning_check(w):
    g,p,q,t,wt,_,_=warning.anchor(w)
    d=warning.scores(w,g,p,q,t)
    knot=-d['score'][5];before=-d['score'][6]
    take=np.nonzero((knot>1e-6)&(knot<1))[0]
    x=d['x'][take];v=d['dx'][take]
    s=knot[take]
    def endpoint(step):
        return logits_and_mask(w,x+v*np.broadcast_to(step,s.shape)[:,None])
    y,m=endpoint(0);u,a=endpoint(s*.5)
    assert np.all(m==a)
    h=2.e-6
    z,c=endpoint(s+h);b,e=endpoint(s+2*h)
    good=((m!=e).sum(1)==1)&((c==e).all(1))
    ix=np.arange(len(take));target=q[take]
    def inverse(y,v):
        lead=y[ix,target,None]-y
        rate=v-v[ix,target,None]
        return np.divide(np.maximum(0,lead),rate,out=np.full_like(lead,np.inf),where=rate>0.).min(1)
    early=inverse(y,2*(u-y)/s[:,None])
    late=s+h+inverse(z,(b-z)/h)
    projected=np.where(early<=s,early,late)
    err=np.abs(np.exp(-early)-np.exp(-before[take]))
    post=np.abs(np.exp(-projected)-np.exp(-d['target'][take]))
    return np.array([len(s),good.sum(),err.max(initial=0),post[good].max(initial=0)])

def transform(w,i,root=2400510):
    a,r,o=unpack(w)
    rr=rng(root,i)
    j=rr.permutation(16)
    d=np.exp2(rr.integers(-4,5,16))
    return np.r_[a[j]*d,(r[j][:,j]*d[:,None]/d[None,:]).ravel(),(o[:,j]/d).ravel()]

def run():
    print('geometry checks k, maximum packed delta, collapsed mass, duplicate rank values, total weight')
    for k in range(9):
        g=closure.geometry(k)
        i=np.arange(len(g))
        a,b,m=g[:,10:13].astype(int).T
        collapsed=(g[i,a]<=g[i,b])|(g[i,b]<=g[i,m])
        print(k,design.check(k,mode(k),closure.SEEDS[k]),
              (g[collapsed,15:18]*g[collapsed,18:21]).sum(),collapsed.sum(),
              (g[:,15:18]*g[:,18:21]).sum(dtype=float))
        assert (g[i,a]>=g[i,b]).all() and (g[i,b]>=g[i,m]).all()
        y,c,z=closure.solve(np.zeros(432),g,int(CAPS[k]),True)
        ids=g[:c[1],[11,12,10]]
        np.testing.assert_allclose(z[:c[1]],(ids==0)*g[:c[1],18:21],atol=3.e-6)
    a=dev(2,4)
    print('gauge k full delta (max), common head delta (max), changed stops, number')
    for k in range(9):
        g=closure.geometry(k)
        diff=[];same=[];stops=0
        for i,w in enumerate(a):
            v=transform(w,i)
            y,c,_=closure.solve(w,g,int(CAPS[k]))
            z,q,_=closure.solve(v,g,int(CAPS[k]))
            diff.append(abs(y-z))
            if c[1]!=q[1]:
                stops+=1
                h=min(c[1],q[1])
                y=closure.solve(w,g[:h],closure.FULL)[0]
                z=closure.solve(v,g[:h],closure.FULL)[0]
            same.append(abs(y-z))
        print(k,max(diff),max(same),stops,len(a),flush=True)
    check=np.stack([warning_check(w) for w in a])
    print('first derivative and one-gate extrapolation checks, single-gate rows, max exp-time delta',
          check[:,:2].sum(0),check[:,2:].max(0))
    # Independent affine integration compared to #1675 on non-data and degenerate weights.
    g=closure.geometry(3)
    test=np.zeros((3,432))
    test[1,0]=1;test[1,16]=.5;test[1,272+16]=1
    test[2]=rng(2400511).standard_normal(432)*.25
    for j,w in enumerate(test):
        val,counts,pred=closure.solve(w,g,closure.FULL,True)
        d=sweep(unpack(w),g[:,:10].astype(float),g[:,10:13].astype(np.int32),4.5)
        err=np.abs(pred.astype(float)-d[:,:3])
        print('synthetic',j,val,counts[:5],err.max(),err.mean())
        assert counts[1]==len(g)
if __name__=='__main__':run()
