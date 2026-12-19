"""Frozen forecasts scored against trajectories. Missing onsets have value 6145."""
import sys
from types import SimpleNamespace
import numpy as np
from resolve import ROOT,AGE,T,RULES,names,open_pre,c,design
from experiments.gate_overlap import Paired
from experiments.gate_noise import leave,ridge,features

def project(vector,mat):
    y=np.einsum('...i,...ij,...j->...',vector,mat,vector)
    return y/np.maximum(mat.trace(axis1=-2,axis2=-1),1.e-50)
def load(root):
    z,k,st=open_pre(root)
    out=[dict(np.load(root/f'o{s}.npz')) for s in k]
    obs=SimpleNamespace(**{name:np.stack([h[name] for h in out]) for name in out[0]})
    assert np.array_equal(k,obs.start)
    table={r:SimpleNamespace(**{key[len(r)+1:]:v for key,v in z.items() if key.startswith(r+'_')}) for r in RULES}
    return k,st,obs,table
def norm(y,h):
    return np.mean((y-h)**2)/np.mean(y**2)
def main(root):
    k,st,z,fc=load(root);n=len(k)
    print('n',n,'bad',z.bad.sum(),'lost',(~z.ok).sum(),'tie',z.tie.max())
    t=Paired(n,np.random.default_rng(3320400));p=t.show
    q=fc['full'];a=[0,1,2,4,5]
    I=[1,2,4,5]
    tr,hot,loc,alt,fire,dc,bar,E,de,S,hotn=z.records.transpose(2,0,1)
    assert np.all(hot>=1024) and np.all(hot<=T+1)
    th0,m,v=c.pack(st,AGE)
    theta=c.pack(z.last[:,:8].reshape(-1,3,10),AGE+T)[0].reshape(n,8,8)
    width=c.width(theta.reshape(-1,8)).reshape(n,8,2)
    drift=theta-th0[:,None]
    wd=z.last[:,:8,0]-st[:,None,0]
    X=features(SimpleNamespace(init=st[:,None],age=AGE))
    X=np.c_[X,np.linalg.norm(m,axis=1),np.linalg.norm(v,axis=1)]
    print('arm, expected t measured d* burst, power predicted and live, reversal, d at burst, tail d, predicted E measured E, predicted S measured S, mean wrong, length')
    u=project(q.u,z.Cmom[:,:8])
    w=project(q.direction,z.Wmom[:,:8])
    for j,name in enumerate(names):
        f=lambda x:float(x[:,j].mean()) if j<x.shape[1] else np.nan
        print(name,*['%.7g'%f(x) for x in (q.t,tr,hot,u,loc,alt,fire,bar,q.E,E,q.S,S,z.error,z.length)])
    print('onset censor',np.sum(hot>T,axis=0),'cross censor',np.sum(tr>T,axis=0))
    print('mean direction power W predicted, instantaneous, best coordinate (oracle)')
    dom=np.diagonal(z.Wmom,axis1=2,axis2=3).max(-1)/np.maximum(z.Wmom.trace(axis1=2,axis2=3),1.e-50)
    print(w.mean(0),z.instant.mean(0),dom.mean(0))
    def vs(x,y):
        return t.ratio((x-y)**2,x*x)
    def rel(x,y):
        return t.ratio(y,x)-1
    def center(x):return x-x.mean(0)
    p('P1 mean crossing MAE',t.mean(abs(q.t[:,a]-tr[:,a])),hi=30)
    dh=abs(q.t[:,a]-hot[:,a])
    p('P1 mean visible MAE',t.mean(dh),hi=50)
    p('P1 within-arm r',t.corr(center(q.t[:,a]),center(hot[:,a])),lo=.75)
    p('P1 MAE / leave mean',t.ratio(dh,abs(hot[:,a]-leave(hot[:,a]))),hi=.65)
    p('P1 MAE / static',t.ratio(dh,abs(hot[:,a]-fc['static'].t[:,a])),hi=.3)
    p('P1 projected motion',t.mean(u[:,a]),lo=.9)
    p('P1 reversal',t.mean(alt[:,a]),lo=.8)
    p('P1 denominator no burst',t.mean(hot[:,3]>T),lo=.96)
    p('P1 N reversal',t.mean(alt[:,9]),hi=.5)
    p('P1 N no d crossing',t.mean(tr[:,9]>T),lo=.95)
    p('P1 W predicted',t.mean(w[:,a]))
    p('P1 W minus oracle coord',t.mean(w[:,a]-dom[:,a]))
    p('P1 mean lag',t.mean(hot[:,a]-tr[:,a]))
    p('P1 MAE with +20 dev lag',t.mean(abs(q.t[:,a]+20-hot[:,a])))
    for label,pred in [('mechanism',q.t),('delay+20',q.t+20),('static',fc['static'].t),('no-beta',fc['common'].t),('arm average',leave(hot)),('ridge',ridge(k,X,hot))]:
        print('MAE',label, np.mean(abs(hot[:,:8]-pred[:,:8]),0),'panel',np.mean(abs(hot[:,a]-pred[:,a])))
    for j,l,d,mx in [(6,7,200,70),(6,8,200,None),(7,0,-40,None),(0,4,650,65),(5,0,650,65),(1,2,650,65)]:
        tag='P2 '+names[j]+' - '+names[l]
        y=hot[:,j]-hot[:,l]
        p(tag,t.mean(y),d,40 if j==7 else None)
        if mx:
            f=q.t[:,j]-q.t[:,l]
            p(tag+' MAE',t.mean(abs(y-f)),hi=mx)
            p(tag+' correlation',t.corr(y,f))
    p('P2 beta fixed MAE',t.mean(abs(hot[:,4:6]-fc['common'].t[:,4:6])),lo=500)
    p('P2 F predicted mode',t.mean(u[:,6]))
    p('P2 L predicted mode',t.mean(u[:,7]))
    p('P2 length F/M',t.ratio(z.length[:,6],z.length[:,8]))
    p('P3 relative E bias',rel(E[:,a],q.E[:,a]),-.18,.18)
    ee=np.sqrt(E[:,a])
    p('P3 RMS NMSE',vs(ee,np.sqrt(q.E[:,a])),hi=.04)
    p('P3 RMS MSE ratio vs free',t.ratio((ee-np.sqrt(q.E[:,a]))**2,(ee-np.sqrt(fc['free'].E[:,a]))**2),hi=.10)
    p('P3 theta change NMSE',vs(drift[:,a],q.theta[:,a]-th0[:,None]),hi=.005)
    p('P3 theta ratio vs free',t.ratio((theta[:,a]-q.theta[:,a])**2,(theta[:,a]-fc['free'].theta[:,a])**2),hi=.10)
    p('P3 W change NMSE',vs(wd[:,a],q.w[:,a]-st[:,None,0]))
    p('P3 S relative bias',rel(S[:,a],q.S[:,a]),-.03,.03)
    dw=width-c.width(th0)[:,None]
    p('P3 width NMSE',vs(dw[:,a],q.width[:,a]-c.width(th0)[:,None]),hi=.03)
    def delta(x):return x[:,I]-x[:,:1]
    p('P3 contrast S sign',t.mean(np.sign(delta(S))==np.sign(delta(q.S))),lo=.93)
    p('P3 contrast theta NMSE',vs(delta(theta),delta(q.theta)),hi=.05)
    p('P3 pooled selective E bias',rel(E[:,6:8],q.E[:,6:8]),-.35,.35)
    for j in [6,7]:
        p('P3 E bias '+names[j],rel(E[:,j],q.E[:,j]))
    p('P3 theta vs no curvature',t.ratio((theta[:,a]-q.theta[:,a])**2,(theta[:,a]-fc['nobend'].theta[:,a])**2))
    p('P3 width vs no curvature',t.ratio((width[:,a]-q.width[:,a])**2,(width[:,a]-fc['nobend'].width[:,a])**2))
    for h,v,fun in [('theta',drift,lambda f:f.theta-th0[:,None]),('width',dw,lambda f:f.width-c.width(th0)[:,None]),('S',S[:,:8],lambda f:f.S),('RMS',np.sqrt(E[:,:8]),lambda f:np.sqrt(f.E))]:
        for g,y in [*((z,fun(f)) for z,f in fc.items()),('leave',leave(v)),('ridge',ridge(k,X,v))]:
            print(h,g,'NMSE',norm(v[:,a],y[:,a]),'contrast',norm(delta(v),delta(y)))
    print('largest onset misses')
    for j in (0,4,5,6,7):
        bad=abs(q.t[:,j]-hot[:,j])
        i=np.argmax(bad)
        print(names[j],k[i],q.t[i,j],tr[i,j],hot[i,j],u[i,j],E[i,j],q.E[i,j],np.quantile(bad,[.5,.9,.99,1]))
    print(t.passed,'of',t.tests)
if __name__=='__main__':main(ROOT/sys.argv[1])
