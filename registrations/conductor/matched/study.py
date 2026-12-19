"""Measure delivery into the detector, with and without matching the RMS perturbation."""
import numpy as np
from scipy.special import ndtr
from pathlib import Path
import sys
from hashlib import sha256
from time import process_time
from az import panel
from az.estimators import refine
from az.field import states,unpack
from az.impulse import pulse

ROOT=Path(__file__).parent
DATA=ROOT/'held'
CAP=900000<<np.arange(4)
COUNT=1<<19
KEYS=range(48,192)
TAGS='|R| pulse act |R|pulse |R|act pulse/act direct record full finite01 finite05 open drive'.split()
def models():
    with np.load('data/terminals.npz') as z:
        np.testing.assert_array_equal(z['init'],np.arange(2160000,2160192))
        return z['W'].astype(float)
def match(w,i):
    x=np.random.default_rng([3420001,i]).normal(size=(4096,10))
    a,r,o=unpack(w,16,10)
    y,U=pulse((a,r,o))
    c=int(np.argmin(np.where(a>0,((y-1)**2).mean(1),np.inf)))
    valid=a[c]>0
    h=states((a,r,o),x)[0]
    pre=h[1:-1]
    rms=lambda v:np.sqrt(np.mean(v*v,tuple(range(v.ndim-1))))
    act=rms(pre); P=rms(U[1:])
    rank=np.argsort(-P*abs(r[c]),kind='stable')
    row=rank[rank!=c]
    inv=np.divide(float(valid),act[row],out=np.zeros(15),where=act[row]>0)
    z=pre[:,:,row]*inv
    theta=-pre@r[c]/a[c] if valid else np.zeros(pre.shape[:2])
    dn=np.exp(-.5*theta**2)/np.sqrt(2*np.pi)
    direct=(z*dn[...,None]).mean((0,1))
    opened=(z*ndtr(-theta)[...,None]).mean((0,1))
    xx=np.maximum.accumulate(x[:,:-1].clip(0),axis=1).T
    cov=(z*xx[...,None]).mean((0,1))
    change=lambda dose:((ndtr(theta[...,None]+z*dose)-ndtr(theta[...,None]-z*dose))/(2*dose)).mean((0,1))
    response=np.zeros((len(x),16,15))
    switch=np.zeros(15)
    drive=np.zeros(15)
    for t in range(9):
        response=r@response
        response[:,c]+=z[t]
        shift=response[:,c]
        switch+=np.mean(np.abs(shift)*dn[t,:,None],0)/9
        drive+=np.mean(shift**2,0)/9
        response*=h[t+2,:,:,None]>0
    W=abs(r[c,row])
    F=np.stack([W,P[row],act[row],W*P[row],W*act[row],P[row]*inv,direct,cov,switch,change(.01),change(.05),opened,drive])
    amp=a[c]*inv
    delta=np.stack([.05*amp[0]*np.ones(15)*np.sign(inv),.01*amp,.05*amp])
    y=np.broadcast_to(w,(91,432)).copy()
    idx=16+16*c+np.tile(np.repeat(row,2),3)
    y[1+np.arange(90),idx]+=np.repeat(delta.ravel(),2)*np.tile([1,-1],45)
    assert np.all(np.isfinite(y))
    scale=delta*act[row]/max(1.e-20,a[c])
    if valid:np.testing.assert_allclose(scale[1:],np.array([.01,.05])[:,None]*np.sign(inv),atol=1.e-13)
    return dict(w=y,dose=delta,f=F,c=c,row=row,coeff=r[c,row],valid=valid,active=act[row]>0)
def predict(models):
    p=np.zeros((91,4));cost=p.copy();fail=np.zeros_like(p,bool)
    for j,b in enumerate(CAP):
        for i,w in enumerate(models):
            try:
                p[i,j],cost[i,j]=refine.estimate(unpack(w,16,10),int(b))
                if not np.isfinite(p[i,j]) or cost[i,j]>b:raise ArithmeticError()
            except (ArithmeticError,ValueError):
                fail[i,j]=True
                p[i,j]=p[0,j] if i else 0.;cost[i,j]=b
    return dict(pred=p,charge=cost,fail=fail)
def raw(w,i,count=COUNT):
    z=np.zeros((2,len(w),4),np.int64)
    for h in range(2):
        rng=np.random.default_rng([3420002,i,h])
        for _ in range(count//(2*8192)):
            x=rng.normal(size=(8192,10))
            labels,truth=panel.choices(w,x)
            good=labels==truth
            z[h,:,0]+=good.sum(1)
            z[h,:,1]+=(good&~good[0]).sum(1)
            z[h,:,2]+=(~good&good[0]).sum(1)
            z[h,:,3]+=(labels!=labels[0]).sum(1)
    np.testing.assert_array_equal(z[:,:,0]-z[:,0:1,0],z[:,:,1]-z[:,:,2])
    return z.astype(np.int32)
def save(p,**data):
    q=p.with_suffix('.tmp.npz')
    np.savez_compressed(q,**data);q.replace(p)
def lock():
    z=sha256()
    for i in KEYS:z.update((DATA/f'p{i}.npz').read_bytes())
    return z.hexdigest()
def run(which):
    w=models()
    tic=process_time()
    DATA.mkdir(exist_ok=True)
    if which=='post':assert lock()==(DATA/'lock').read_text()
    for k,i in enumerate(KEYS):
        f=DATA/f'p{i}.npz';t=DATA/f't{i}.npz'
        if which=='pre':
            if f.exists():continue
            x=match(w[i],i)
            h=predict(x['w'])
            save(f,**x,**h)
        elif which=='post':
            if t.exists():continue
            x=dict(np.load(f))
            save(t,obs=raw(x['w'],i))
        else:raise ValueError()
        if k%8==7:print(which,k,round(process_time()-tic,3),flush=True)
    if which=='pre':
        d=lock();print('forecast digest',d);(DATA/'lock').write_text(d)
def smoke():
    t=process_time()
    from pilot import layout
    for i in (0,3,12):
        w=models()[i]
        v=match(w,i)
        m,z,row,c=layout(w,np.random.default_rng([3420001,i]).normal(size=(4096,10)))
        np.testing.assert_allclose(m,v['w'],atol=1.e-14)
        z[6]/=np.sqrt(2*np.pi);np.testing.assert_allclose(z[:8],v['f'][:8])
        f=predict(v['w']);assert not f['fail'].any()
        u=raw(m,i,32768)
        print(i, f['charge'].mean(0),u.shape,'cpu',round(process_time()-t,2))
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:run(sys.argv[1])
