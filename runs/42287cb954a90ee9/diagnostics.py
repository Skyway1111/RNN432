"""Post-score numerical sensitivity and memory diagnostics. No registered scores are replaced."""
import argparse

import numpy as np

from common import AGE, ARMS, CACHE, HERE, NAMES, SIG, canon, decode, geometry, rate, width
from law import FACTOR, basis, mv, recenter, transpose
from score import Sample, loss, corr


def earlier(end,state):
    # Undo the final parameter update with the stored *post*-update moments.
    t=AGE+end
    _,beta,beta2=np.array(list(ARMS.values())).T
    p=1-.9**AGE*beta**end
    q=1-.999**AGE*beta2**end
    w,m,v=np.moveaxis(state,-2,0)
    r=rate(t-1)
    return (w+r/p[:,None]*m/(np.sqrt(v/q[:,None])+1.e-8))/(1.-.001*r)


def lag2(s):
    z=s.table
    prev=z[:,:,2:4].copy()
    square=z[:,:,4:6].copy()
    for j,t,sign in [(-2,2048,1),(-1,4096,-1)]:
        for x in (s.y[:,:,j],canon(earlier(t,s.state[:,:,j]))):
            c=geometry(x)[1]-SIG
            prev+=sign*c/2048
            square+=sign*c*c/2048
    r=(z[:,:,9:11]-s.mean*prev)/np.sqrt(s.var*(square-prev**2))
    assert abs(r).max()<1+1e-8
    print('Corrected ancillary lag2 Pearson with both means and SDs adjusted at edges. Original table')
    print('lag2 observed is unadjusted lag-2 product centered and normalized with lag-0 moments.')
    print('arm, empirical, forecast')
    for i,n in enumerate(NAMES):
        print(n,r[:,i].mean(),(s.pm[:,i,8:10]/s.pvar[:,i]).mean())


def impulse(start,beta,steps=256):
    """Excess v from unforced initial motion in two residual coordinates."""
    x,m,v,_,_=decode(start)
    D=FACTOR/(np.sqrt(v/(1-.999**AGE))+1.e-8)
    S,c,*_=geometry(x)
    base=recenter(x,D)
    _,J,G,dual=basis(base,D)
    kappa=1/(8*np.sqrt(np.pi)*S)
    z=S*(c-SIG)
    p=mv(dual,m)
    excess=np.zeros_like(v)
    for j in range(steps):
        g=kappa*mv(transpose(J),z)
        excess+=.001*(g*g-excess)
        p=beta*p+(1-beta)*kappa*z
        z-=rate(AGE+j)*mv(G,p)
    return excess


def transient(s):
    x,m,v,*_=decode(s.start)
    D=FACTOR/(np.sqrt(v/(1-.999**AGE))+1.e-8)
    base=recenter(x,D)
    _,J,G,dual=basis(base,D)
    shared=J[:,0]*J[:,1]*D
    print('cut G cross-sign minimum and mean',G[:,0,1].min(),G[:,0,1].mean())
    print('share from inputs, readout, recurrence',
          [shared[:,i:j].sum()/shared.sum() for i,j in [(0,2),(2,4),(4,8)]])
    print('Exploratory. Frozen-cut initial oscillation excess v alone at +256.')
    print('arm, observed mean v/pred−1, predicted initial oscillation, corr, MSE before/after')
    for n in ['D','FD','LD','N','F','L']:
        i=NAMES.index(n)
        raw=decode(s.state[:,i,1])[2]
        pred=s.pred['full_v'][:,i,1]
        obs=(raw-pred)/pred
        extra=impulse(s.start,ARMS[n][1])/pred
        print(n,obs.mean(),extra.mean(),corr(obs,extra),(obs**2).mean(),((obs-extra)**2).mean())


def wedge_sensitivity(folder):
    from check_prefix import alternate
    from wedge import trial, NEAR
    p=np.load(folder/'wedge-cut.npz')
    data=np.load(folder/'wedge-post.npz')
    i=97
    j=p['ok'][:i].sum()
    seed=int(p['seeds'][i])
    assert seed==2262097 and p['ok'][i]
    state=alternate((seed,p['W'][i]))
    lev=geometry(canon(state[0]))[0][0]
    other=trial((seed,state,lev))[0]
    W=data['state'][:,:,0].copy()
    def compute(W):
        h=width(canon(W))
        effect=lambda x:x[:,NEAR]-x[:,0]-x[:,9]+x[:,8]
        return [(h[:,NEAR]-h[:,0]).mean()/(h[:,1]-h[:,0]).mean(),
                loss(effect(p['wp'])-effect(W),effect(W)),loss(effect(p['hp'])-effect(h),effect(h))]
    print('P6 alternate 2262097, hold fixed the original forecast. Fraction width, matched MSE W and width')
    print('archived',compute(W))
    W[j]=other[:,0]
    print('substitution',compute(W))


def exchange(folder):
    from score import Tests
    q=np.load(folder/'transfer-post.npz')
    n=len(q['seeds'])
    y=q['state'][:,:,0].reshape(n,2,6,10)
    t=Tests(n)
    print('Descriptive P8 controlled effects. 00,02,20,22 then scalar geometric-mean matches on 0 and 2.')
    for i,name in enumerate(['LD','L']):
        for label,a in [('S',geometry(canon(y))[0]),('width',width(canon(y))),
                        ('error',q['late'][:,:,0].reshape(n,2,6)/2048)]:
            x,z,u,v,b,c=np.moveaxis(a[:,i],1,0)
            transfer=((x-z)+(u-v))/2
            remainder=((x-u)+(z-v))/2
            scale=((x-b)+(c-v))/2
            np.testing.assert_allclose(transfer+remainder,x-v,atol=1e-13)
            if label=='S':
                t.add(name+' slope fraction via v',transfer,x-v)
                t.add(name+' slope via v at zero m dose',x-z)
                t.add(name+' slope via v at double m dose',u-v)
            t.add(name+' '+label+' other state effect',remainder)
            t.add(name+' '+label+' full v minus scalar',transfer-scale)
    t.report(folder==HERE)


def memory_contrasts(folder):
    from check_prefix import alternate
    from memory import CASES, initialize, train
    from score import Tests
    p=np.load(folder/'memory-cut.npz')
    raw=np.load(folder/'memory-post.npz')
    y=raw['state'][:,:,0]
    i=int(np.flatnonzero(p['seeds']==2264118)[0])
    print('P7 alternate 2264118 eligible',p['ok'][i])
    if p['ok'][i]:
        row=p['ok'][:i].sum()
        alt=alternate((2264118,p['initial'][i]))
        _,a,_=train((2264118,initialize(alt[None])[0]))
        def impact(v):
            s=geometry(canon(v))[0][:,:,0]
            d=lambda z:z[:,1:3]-z[:,:1]
            return [(s[:,0]-s[:,1]).mean(),(s[:,0]-s[:,2]).mean(),
                    loss(d(p['preload'])-d(v),d(v))]
        other=y.copy()
        other[row]=a[:,0]
        print('P7 LD mean S0−S1, S0−S2, preload normalized W MSE, archived vs substitute',
              impact(y),impact(other))
    print('Exploratory beta contrasts in P7 with inherited m untouched, using sealed P7 forecasts.')
    T=Tests(len(y))
    for hi,lo in [('LD','D'),('L','N')]:
        i,j=[CASES.index((k,1)) for k in (hi,lo)]
        for what,fn in [('W',lambda w:w),('width',lambda w:width(canon(w))),
                        ('S',lambda w:geometry(canon(w))[0])]:
            diff=lambda z:fn(z[:,i])-fn(z[:,j])
            target=diff(y)
            title=hi+'−'+lo+' '+what
            T.add(title+' observed',target)
            for key in ['original','preload','drag']:
                err=diff(p[key])-target
                T.add(title+' '+key+' MSE',err**2,target**2)
    T.report(folder==HERE)


def sign_noise(folder,limit=None):
    """P3 marginal check at identical weights before trajectory separation."""
    from replay import batch_gradient
    from score import Tests
    p=np.load(folder/'cut.npz')
    idx=np.flatnonzero(p['ok'])[:limit]
    x,m,v,_,_=decode(p['state'][idx])
    D=FACTOR/(np.sqrt(v/(1-.999**AGE))+1.e-8)
    dual=basis(x,D)[3]
    n=128
    rows=[]
    for i,seed in enumerate(p['seeds'][idx]):
        draws=np.random.default_rng([seed,1]).standard_normal((n,2,1024))
        u,y=abs(draws[:,0,:512]),draws[:,1,:512]
        theta=np.tile(x[i],(n,1))
        def centered(a,b):
            g=batch_gradient(theta,a,b)
            return g-g.mean(0)
        pos=centered(u,y)
        neg=centered(-u,-y)
        swap=centered(-np.where(y>0,y,u),-np.where(y>0,u,y))
        dot=lambda a,b:np.sum(a*b*FACTOR)/(n-1)
        proj=lambda a,j:a@dual[i,j]
        q=proj(pos,0)
        r=proj(neg,1)
        s=proj(swap,1)
        rows.append([dot(pos,pos),dot(neg,neg),dot(swap,swap),dot(pos,neg),dot(pos,swap),
                     dot(pos+neg,pos+neg)/4,dot(pos+swap,pos+swap)/4,
                     q@q/(n-1),r@r/(n-1),s@s/(n-1),q@r/(n-1),q@s/(n-1)])
    a,b,c,d,e,f,g,h,j,k,l,m=np.array(rows).T
    np.testing.assert_allclose(4*(g-f),c-b+2*(e-d),atol=1e-15)
    print('P3 fixed cut. Reuse first',n,'paired batches per eligible learner without updating.')
    print('Trace covariance of raw gradients, each sign averaged over 512 samples. Projection uses L at cut.')
    print('Positive half shared exactly. Negative P/M variance ratio refers to the negative sign only.')
    t=Tests(len(idx))
    t.add('positive trace variance',a)
    t.add('negative M trace variance',b)
    t.add('negative P/M trace variance',c,b)
    t.add('sign trace covariance M',d)
    t.add('sign trace covariance P',e)
    t.add('joint m-input trace variance M',f)
    t.add('joint m-input trace variance P/M',g,f)
    t.add('negative projected variance P/M',k,j)
    t.add('projected sign correlation M',l/np.sqrt(h*j))
    t.add('projected sign correlation P',m/np.sqrt(h*k))
    t.report(folder==HERE)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    folder=HERE if p.parse_args().held else CACHE
    sample=Sample(folder)
    lag2(sample)
    transient(sample)
    if folder==HERE:
        wedge_sensitivity(folder)
        exchange(folder)
        memory_contrasts(folder)
        sign_noise(folder)
