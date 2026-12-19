"""Separate readout error from credit direction at a shared hidden state."""
from pathlib import Path
from time import process_time
import sys,numpy as np
from az import field,response,panel,zoo
from cube import read,choose,readouts
import bridge as b
ROOT=Path(__file__).resolve().parent
DEV=ROOT/'dev';DEV.mkdir(exist_ok=True)
AGE=[1024,4096,8192]
TASK='NFBO'
def split(u):
    return u[...,:272],u[...,272:]
def join(h,r):return np.concatenate([h,r],axis=-1)
def initialize(u,q):
    h,r=split(u)
    j,k=q
    a=u[0,q]
    z=r.reshape(3,10,16)
    t=z.copy()
    g=a[::-1]/a
    t[:,:,q]=z[:,:,q[::-1]]*np.stack([g,1/g,1/g**2])[:,None]
    return h.copy(),np.stack([r,t.reshape(3,-1)])
def rank(u,q):
    j,k=q
    a,r,o=field.unpack(u[0],16,10)
    w=a[k]*o[:,k]-a[j]*o[:,j]
    e=np.zeros(16);e[j]=1/a[j];e[k]=-1/a[k]
    return w,e
def gradients(hd,out,x,y):
    net=field.unpack(join(hd[0],out[0,0]),16,10)
    h,score=b.forward(net,x)
    O=out[:,0].reshape(2,10,16)
    z=np.stack([score,h[-1]@O[1].T])
    p=b.softmax(z);p[:,np.arange(len(x)),y]-=1
    go=(p.transpose(0,2,1)@h[-1]/len(x)).reshape(2,-1)
    return net,h,O,z,p,go
def hidden(x,h,R,credit):
    a=np.zeros(16);r=np.zeros((16,16))
    for t in range(9,-1,-1):
        credit*=h[t+1]>0
        a+=x[:,t]@credit
        if t:
            r+=credit.T@h[t]
            credit=credit@R
    return np.r_[a,r.ravel()]/len(x)
def step(hd,out,x,y,t,arm):
    net,h,O,z,p,go=gradients(hd,out,x,y)
    forward=arm in 'FO'
    backward=arm in 'BO'
    v=p[int(forward)]@O[int(backward)]
    g=hidden(x,h,net.Wh,v)
    b.step(hd,g,t,16)
    for i in [0,1]:b.step(out[i],go[i],t,16)
    return g
def qprobe(w,q,x):
    a,r,o=net=field.unpack(w,16,10)
    h=field.states(net,x)[0]
    past=np.maximum.accumulate(np.pad(x.clip(0),((0,0),(1,0))),1)[:,:-1].T
    target=np.maximum(x.T-past,0.)
    norm=(target**2).mean()
    drive=h[1:]/np.where(a>0,a,1)
    loss=np.mean((drive-target[...,None])**2,(0,1))/norm
    loss[a<=0]=np.inf
    t=loss.argmin() if np.isfinite(loss.min()) else -1
    l=1/(1+loss)
    u=drive[:,:,q];v=u[:,:,0]-u[:,:,1]
    veto=a*(o[:-1].mean(0)-o[-1])
    return np.r_[t,int(t==q[0])-int(t==q[1]),l[q[0]]-l[q[1]],l[q],np.mean(v[-1]**2)/norm,np.mean(v**2)/norm,veto[q],a[q],-r.diagonal()[q]]
def trial(u,age,s,q,taps,cut=256):
    rng=np.random.default_rng([887103,s,age])
    paths=[initialize(u,q) for _ in TASK]
    x0=np.random.default_rng([887102,s,age]).normal(size=(2048,10))
    result=[]
    def record():
        out=np.stack([join(hd,r[0]) for hd,r in paths])
        w=out[:,0].copy()
        k=TASK.index('O')
        w=np.vstack([w,join(paths[k][0][0],paths[k][1][1,0])])
        p=np.stack([qprobe(y,q,x0) for y in w])
        y,t=panel.choices(w,x0)
        acc=(y==t).mean(1)
        result.append((out,p,acc))
    record()
    diag=[]
    for j in range(taps[-1]):
        x,y=b.batch(rng,10)
        if j<cut:
            gs=np.stack([step(*states,x,y,age+j,arm) for arm,states in zip(TASK,paths)])
            diff=gs-gs[:1]
            a=diff[1];c=diff[2];r=diff[3]-c-a
            diag.append(np.stack([a,c,r,diff[3]])@np.stack([a,c,r,diff[3]]).T)
        else:
            if j==cut:
                for hd,heads in paths[1:]:heads[0]=paths[0][1][0]
            for hd,heads in paths:
                z=join(hd,heads[0])
                b.step(z,b.standard(field.unpack(z[0],16,10),x,y),age+j,16)
                hd[:],heads[0]=split(z)
        if j+1 in taps:record()
    out,p,acc=map(np.stack,zip(*result))
    return dict(state=out,probe=p,acc=acc,diag=np.stack(diag),q=q,taps=np.array([0,*taps]))
def smoke():
    s=865000;age=4096
    from centered import build
    u=read(s,age);x,y=b.batch(np.random.default_rng(887030),10);q=choose(u,x)
    a=build(u,q)[1][16]
    hd,r=initialize(u,q)
    np.testing.assert_allclose(a,join(hd,r[1]),rtol=1.e-12,atol=1e-12)
    net,h,O,z,p,go=gradients(hd,r,x,y)
    w,e=rank(u,q)
    np.testing.assert_allclose(z[1]-z[0],(h[-1]@e)[:,None]*w,atol=1e-13)
    G=np.stack([step(*initialize(u,q),x,y,age,arm) for arm in TASK])
    o=(p[1]-p[0])@w
    print('check',np.linalg.norm(G,axis=1),'interaction',np.linalg.norm(G[3]+G[0]-G[1]-G[2]),'min',min(o*(h[-1]@e)))
    np.testing.assert_allclose(G[3]+G[0]-G[1]-G[2],hidden(x,h,net.Wh,o[:,None]*e),atol=1.e-13)
    t=process_time();v=trial(u,age,s,q,[1,16,64,256,1024])
    for j,m in enumerate((u,a)):
        rng=np.random.default_rng([887103,s,age])
        z=m.copy()
        for k in range(256):
            x,y=b.batch(rng,10)
            b.step(z,b.standard(field.unpack(z[0],16,10),x,y),age+k,16)
        np.testing.assert_allclose(z[:,:272],v['state'][4,3*j,:,:272],atol=1e-12)
    print('scores',v['probe'][:,:4,2],v['acc'],'secs',process_time()-t)
def dev():
    t=process_time()
    for i in range(12):
        s=865000+i
        for age in AGE:
            f=DEV/f'{s}_{age}.npz'
            if f.exists():continue
            u=read(s,age);q=choose(u,np.random.default_rng(887101).normal(size=(1024,10)))
            assert u[0,q].min()>0
            rows=trial(u,age,s,q,[1,4,16,64,256,320,512,1024])
            tmp=f.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**rows)
            tmp.replace(f)
            print('pilot',s,age,'CPU',process_time()-t,flush=True)
if __name__=='__main__':smoke() if 'smoke' in sys.argv else dev()
