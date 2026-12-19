from pathlib import Path
from time import process_time
from hashlib import sha256
import numpy as np
import sys
from turn import ROOT,T,AGE,design,names,follow,record,modes,limit
from forecast import evolve
from az import response,centers as c,overlap as o

N=384
RULES=('full','nobend','free','static','common')
def state(seed):
    return next(o.checkpoints(seed,[AGE]))
def prediction(states):
    cfg=design()[:8]
    n=len(states)
    st=np.repeat(states,8,axis=0)
    o1=np.tile(cfg,(n,1))
    td=c.pack(st,AGE)[0]
    lr=response.rates(2,AGE,T)
    decay=np.prod(1.-.001*o1[:,6:7]*lr,axis=1)
    out={}
    for key in RULES:
        b=np.full(len(o1),.9) if key=='common' else o1[:,7]
        t,u,th,v,C,R,dir1,_=evolve(st,o1,beta=b,block=16,rule=key if key!='common' else 'full')
        w=c.expand(st[:,0],th,decay)
        d=c.expand(st[:,0],dir1,0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        a,b,l,ct=c.coord(th)
        raw=dict(t=t,u=u,theta=th,w=w,v=v,C=C,E=R.trace(axis1=1,axis2=2),S=a+b,
                 width=c.width(th),direction=d)
        for k,x in raw.items():
            assert np.all(np.isfinite(x))
            out[key+'_'+k]=x.reshape(n,8,*x.shape[1:])
    return out
def run(root,starts):
    root.mkdir(exist_ok=True)
    clock=process_time()
    keys=[];allstates=[];mask=[]
    for seed in starts:
        st=state(seed)
        keys.append(seed)
        allstates.append(st)
        mask.append(o.eligible(st[0]))
        if len(keys)%48==0:print('age',AGE,len(keys),sum(mask),round(process_time()-clock,3),flush=True)
    allstates=np.stack(allstates)
    kept=allstates[mask]
    pieces=[]
    for i in range(0,len(kept),48):
        pieces.append(prediction(kept[i:i+48]))
        print('forecast block',i,round(process_time()-clock,2),flush=True)
    out={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    np.savez(root/'lock.npz',seeds=keys,states=allstates,mask=mask,**out)
    digest=sha256((root/'lock.npz').read_bytes()).hexdigest()
    print('commit',len(kept),'of',len(keys),digest,round(process_time()-clock,3))
    (root/'seal.txt').write_text(digest+'\n')
    print('forecast median t',np.median(out['full_t'],0),'mean E',out['full_E'].mean(0),'mean S',out['full_S'].mean(0))

def one(start,s):
    op=design()
    y,bad=follow(start,op,[s,1],strict=False)
    ok=o.oriented(y[:,:,0]).all(axis=0)
    if not np.all(ok):raise ValueError('orientation',s,ok)
    r=record(y,op)
    d,R,cuts,proj,S,lam,D=modes(y,op)
    # Independent input-angle probabilities include any simultaneous inactivity.
    e=o.solve(y[-1024:,:,0].reshape(-1,10))
    err=(1-e['correct']).reshape(1024,len(op))
    av=(y[1:,:,0]-y[:-1,:,0])/2
    cv=np.diff(cuts,axis=0)/2
    Wmom=np.zeros((len(op),10,10))
    Cmom=np.zeros((len(op),2,2))
    istant=np.zeros(len(op))
    for j in range(len(op)):
        k=int(r[j,1])
        sl=slice(k,k+32)
        if k>=T:continue
        dw=av[sl,j];dc=cv[sl,j]
        Wmom[j]=dw.T@dw
        Cmom[j]=dc.T@dc
        u=R[sl,j]
        h=(d[sl,j]*([1,.6] if j==6 else [.6,1] if j==7 else [1,1])).argmax(1)
        u=np.take_along_axis(u,h[:,None,None],axis=2)[:,:,0]
        state=y[sl,j]
        th=c.pack(state,AGE)[0]
        J=c.jac(th)[:,4:]
        dir=D[sl,j]*(u[:,None,:]@J)[:,0]
        v=c.expand(state[:,0],dir,0)
        istant[j]=np.sum((dw*v).sum(1)**2/np.maximum((v*v).sum(1),1e-50))/max(np.sum(dw*dw),1.e-50)
    speed=np.linalg.norm(av,axis=-1)*2
    return dict(start=s,bad=bad,ok=ok,last=y[-1],records=r,Cmom=Cmom,Wmom=Wmom,instant=istant,
                error=err.mean(0),tie=e['tie'].reshape(1024,len(op)).mean(0),
                length=speed.sum(0),l2=(speed*speed).sum(0),
                landmark=y[[1,1024,2048,3072,3584,3840,4096,4352,4608,5120,5632,6144]])
def open_pre(root):
    assert sha256((root/'lock.npz').read_bytes()).hexdigest()==(root/'seal.txt').read_text().strip()
    z=dict(np.load(root/'lock.npz'))
    return z,z['seeds'][z['mask']],z['states'][z['mask']]
def post(root):
    z,k,q=open_pre(root);tic=process_time()
    for i,(s,st) in enumerate(zip(k,q)):
        p=root/f'o{s}.npz'
        if p.exists():
            with np.load(p) as f:assert f['start']==s and f['last'].shape==(10,3,10)
            continue
        out=one(st,s)
        tmp=p.with_suffix('.tmp.npz')
        np.savez(tmp,**out)
        tmp.replace(p)
        if i%16==0:print('processed',i+1,len(k),'CPU',round(process_time()-tic,3),flush=True)
    print('done',len(k),'CPU',round(process_time()-tic,3),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='smoke':
        run(ROOT/'smoke',[3310000,3310001,3310002,3310003,3310004])
        post(ROOT/'smoke')
    if sys.argv[1]=='pre':run(ROOT/'new',range(3320000,3320000+N))
    if sys.argv[1]=='post':post(ROOT/'new')
