"""Can a different joint law of squares matter at identical gradient covariance?"""
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import numpy as np

from couple import measurements,load
from engine import CACHE,I,D,library,draw,batched,evolve,schedule
from pair_report import cross,rms
from report import Stats
from run import digest,rows,gather
from select_pair import AGE,N,H

REPS=16
_challenge=library('challenge','-ffast-math','-fopenmp-simd','-mprefer-vector-width=512').challenge
_challenge.argtypes=(I,I,I,D,D,D,D,D)
_challenge.restype=None


def stream(p,r,k):
    return np.random.default_rng([2229200+10000*bool(p['dev']),int(p['idx']),r,k])


def assign(p,x,sign,u):
    s=np.broadcast_to(p['state'],(2,2,3,32)).copy()
    _challenge(len(x),*map(int,p['sites']),s,x,sign,u,schedule(AGE,len(x)))
    assert np.isfinite(s).all()
    return s


def rel(g):
    x=abs((g[:,:,0]-g[:,:,1]).prod(axis=-1))
    z=(g[:,:,0]+g[:,:,1]).prod(axis=-1)
    value=np.minimum(x[:,0],x[:,1])*abs(z[:,0]-z[:,1])/4
    f=np.sign(z[:,0]-z[:,1])*x[:,1]/x.max(1).clip(min=1.e-280)
    return value,f


def moments(p):
    # Integrate the law over both orderings of the pairs and both coin outcomes.
    i,j=p['sites']
    w,m,v=p['state']
    rng=stream(p,20,1)
    g=np.concatenate([batched(w,draw(rng,64,4))[:,:,[i,j]] for _ in range(8)]).reshape(-1,2,2,2)
    pred,f=rel(g)
    _,other=rel(g[:,::-1])
    signs=np.sign(g[:,:,0]-g[:,:,1]).prod(-1)
    eta,im,iv=schedule(AGE,1)[0]
    step=eta*im*(.9*m[[i,j]]+.1*g)/(np.sqrt((.999*v[[i,j]]+.001*g*g)*iv)+1.e-8)
    def difference(t):
        d=signs*(t[:,:,0]-t[:,:,1]).prod(-1)
        raw=(d[:,0]*f+d[:,1]*other)/4
        scale=t.reshape(-1,2).std(0).prod()
        return raw,scale
    raw,r=difference(g)
    square,s=difference(g**2)
    update,h=difference(step)
    assert abs(raw).max() <= max(r,1.e-30)*1.e-12
    np.testing.assert_allclose(square,pred,rtol=1.e-8,atol=1.e-25)
    return np.array([raw.mean(),r,pred.mean(),s,update.mean(),h,abs(raw).max(),abs(square-pred).max()])


def replicate(p,r,verify=False):
    sign=stream(p,r,0).choice([-1.,1.],N)
    u=stream(p,r,1).random(N)
    x=draw(stream(p,r,2),N,5)
    if verify:
        s=assign(p,x[:1],sign,u)
        state=p['state']
        refs=np.stack([evolve(state,AGE,x[:1,k:k+1].copy()) for k in range(3)])
        ids=p['sites']
        g=batched(state[0],x[:1,1:].copy())[0][:,ids].reshape(1,2,2,2)
        f=rel(g)[1][0]
        for a in range(2):
            for b in range(2):
                high=(2*a-1)*sign[0]>0
                same=u[0]<.5*(1+f*(1-2*b))
                ref=refs[0].copy()
                for k,h in enumerate([high,high==same]):
                    idx=ids[k]
                    first=g[0,0,0,k]>=g[0,0,1,k]
                    ref[:,idx]=refs[1 if first==h else 2,:,idx]
                np.testing.assert_array_equal(ref,s[a,b])
    s=assign(p,x,sign,u)
    s=evolve(s,AGE+N,draw(stream(p,r,3),H))
    return measurements(s[:,:,0],int(p['column']),p['pair'])


def trial(p):
    a=moments(p)
    obs=np.stack([replicate(p,r,not r) for r in range(REPS)])
    return dict(moments=a,obs=obs)


def extra(d,draws,targets):
    o=d['obs']
    s=Stats(len(o),0,draws)
    repeat='moments' not in d
    s.seed=2229202 if repeat else 2229201
    if not repeat:
        m=d['moments']
        s.section('Fixed state. Covariance changes normalized by pooled marginal SD products')
        print('maximum symmetrized residuals raw, squares',m[:,6:].max(0))
        s.add('raw gradient',m[:,0],m[:,1])
        s.add('squared gradient',m[:,2],m[:,3])
        s.add('Adam step',m[:,4],m[:,5])
        s.add('Adam step, absolute difference',abs(m[:,4]),m[:,5])
    s.section('After 32 ordinary steps. Higher-square minus lower-square coupling')
    winner=o[:,:,:,2:4]
    m=2*cross(winner==targets[:,None,None,:1],winner==targets[:,None,None,1:])
    s.add('independent column flip difference',m[:,0]-m[:,1])
    gap=o[:,:,:,1]-o[:,:,:,0]
    s.add('RMS gap ratio',gap[:,:,0]**2,gap[:,:,1]**2,fn=rms)
    for j,k in enumerate(('winner','ray mass','target U'),4):
        s.add(k+' high square',o[:,:,0,j])
        s.add(k+' low square',o[:,:,1,j])
        s.add(k+' difference',o[:,:,0,j]-o[:,:,1,j],hi=0. if repeat and j>4 else np.inf)
    s.show()


def sums(name,draws):
    p=load(name,'forecast')
    z=load(name,'outcome')['observed']
    keep=p['selector']==0
    q=p['pair'][keep]
    win=z[keep,:,1,:,2:4]
    gap=z[keep,:,1,:,:2]
    v=(gap**2).mean((1,3))-cross(gap,gap)
    d=(gap[:,:,:,0]-gap[:,:,:,1])**2
    ind=2*cross(win==q[:,None,None,:1],win==q[:,None,None,1:])
    s=Stats(len(q),1,draws);s.seed=2229201
    s.section('Additional future-risk contrasts on four original assignments')
    s.add('(H+L)/(N+S) paired gap variance',d[:,:,:2],d[:,:,2:])
    s.add('(H+L)/(N+S) independent gap variance',v[:,:2],v[:,2:])
    for a,b,label in [(0,2,'H/N'),(1,3,'L/S'),(2,3,'N/S')]:
        s.add(label+' paired RMS',d[:,:,a],d[:,:,b],fn=rms)
        s.add(label+' paired column flips',z[keep,:,1,a,4],z[keep,:,1,b,4])
        s.add(label+' paired switched mass',z[keep,:,1,a,5],z[keep,:,1,b,5])
        s.add(label+' independent flips',ind[:,a],ind[:,b])
    s.show()


def confirmation(p):
    return dict(obs=np.stack([replicate(p,r,r==32) for r in range(32,40)]))


def run(name,repeat=False):
    t=time.process_time()
    p=[r for r in rows(load(name,'forecast')) if not r['selector']]
    results=[]
    label='confirmation' if repeat else 'challenge'
    with ThreadPoolExecutor(2) as pool:
        for i,d in enumerate(pool.map(confirmation if repeat else trial,p)):
            results.append(d)
            if i%8==7: print(label,i+1,'CPU',round(time.process_time()-t,3),flush=True)
    d=gather(results)
    np.savez(CACHE/f'{name}-{label}.npz',**d)
    print(label,'seal',digest(d))
    draws=20000 if name=='primary' else 500
    extra(d,draws,np.stack([r["pair"] for r in p]))
    if not repeat:
        sums(name,draws)


if __name__=='__main__':
    run(sys.argv[1],'--confirm' in sys.argv)
