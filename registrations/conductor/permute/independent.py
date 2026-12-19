"""Independent equal-scale construction, predictor audit, native AdamW and feature measurements."""
from pathlib import Path
import sys
import numpy as np
import torch
from time import process_time
torch.set_num_threads(1)
root=Path(__file__).parent
ages=[1024,4096,8192]
def view(z):return z[:16],z[16:272].reshape(16,16),z[272:].reshape(10,16)
def flat(a,r,o):return np.concatenate([a,r.ravel(),o.ravel()])
def unit(z,u,power):
    a,r,o=view(z)
    return flat(a*u**power,r*(u[:,None]/u[None,:])**power,o*(1./u)**power)
def make(z,pair,mask,normal):
    j,k=pair
    other=np.setdiff1d(np.arange(16),pair)
    equal=np.ones(16)
    if normal:
        a=z[0,:16]
        equal[pair]=np.sqrt(a[j]*a[k])/a[pair]
    rest=1/equal
    if mask&1:rest[pair]=rest[pair[::-1]]
    rows=[]
    for line,e in zip(z,[1,-1,-2]):
        a,r,o=view(unit(line,equal,e))
        if mask&1:a[pair]=a[pair[::-1]]
        if mask&2:r[np.ix_(pair,other)]=r[np.ix_(pair[::-1],other)]
        if mask&4:r[np.ix_(other,pair)]=r[np.ix_(other,pair[::-1])]
        if mask&8:r[np.ix_(pair,pair)]=r[np.ix_(pair[::-1],pair[::-1])]
        if mask&16:o[:,pair]=o[:,pair[::-1]]
        rows.append(unit(flat(a,r,o),rest,e))
    return np.stack(rows)
def reconstruct(d):
    q=d['q'];c=d['c'];extra=d['extra']
    out=[make(c,q,k,False) for k in range(16)]+[make(c,q,k,True) for k in range(1,16)]
    out.extend([make(c,q,k,False) for k in [16,31,31-extra]])
    out.extend([make(c,q,k,True) for k in [16,31-extra]])
    ratio=np.ones(16);ratio[q]=c[0,q[::-1]]/c[0,q]
    out.append(np.stack([unit(x,ratio,p) for x,p in zip(c,[1,-1,-2])]))
    out.append(np.stack([unit(x,1/ratio,p) for x,p in zip(out[16],[1,-1,-2])]))
    return np.stack(out)

def probe(w,seed,n=2048):
    x=torch.from_numpy(np.random.default_rng(seed).normal(size=(n,10)))
    a,r,o=map(torch.from_numpy,view(w.astype(float)))
    h=torch.zeros((n,16),dtype=torch.float64)
    high=torch.zeros(n,dtype=torch.float64)
    err=torch.zeros(16,dtype=torch.float64)
    for v in x.T:
        h=torch.relu(h@r.T+v[:,None]*a)
        future=torch.maximum(high,v)
        err+=(h/a-(future-high)[:,None]).square().sum(0)
        high=future
    err[a<=0]=float('inf')
    y=torch.argmax(h@o.T,1)
    match=(y==torch.topk(x,k=2).indices[:,1]).double()
    return err.numpy()/(10*n),match.mean().item()

def native(st,age,seed,until=1024):
    cell=torch.nn.RNN(1,16,bias=False,batch_first=True,nonlinearity='relu')
    out=torch.nn.Linear(16,10,bias=False)
    par=[*cell.parameters(),*out.parameters()]
    optimizer=torch.optim.AdamW(par,lr=.01,weight_decay=.001)
    for ix,v in enumerate(par):
        a,m,q=[torch.tensor(view(z)[ix].copy()).float().view_as(v) for z in st]
        v.data.copy_(a);optimizer.state[v]=dict(step=torch.tensor(float(age)),exp_avg=m,exp_avg_sq=q)
    g=torch.Generator().manual_seed(seed)
    snap=[]
    for j in range(until):
        t=age+j
        optimizer.param_groups[0]['lr']=.01*(min(1.,t/16384.)*max(.01,.01**(t/524288)))
        z=torch.randn((1024,10),generator=g)
        y=torch.argsort(z,dim=1)[:,-2]
        optimizer.zero_grad()
        pred=out(cell(z[:,:,None])[1].squeeze(0))
        torch.nn.functional.cross_entropy(pred,y).backward();optimizer.step()
        if j+1 in [64,256,1024]:snap.append(torch.cat([p.detach().flatten() for p in par]).numpy())
    return np.stack(snap)
def check(i,k,d,end=1024,held=False):
    from collect import arms
    a=reconstruct(d)
    b=arms(d['c'],d['q'],int(d['extra']))
    np.testing.assert_allclose(a,b,atol=1.e-12)
    np.testing.assert_array_equal(a.astype('f'),b.astype('f'))
    if held:
        z=dict(np.load(root/'cases'/f'{i}_{k}_post.npz'))['w']
        h=dict(np.load(root/'cases'/f'{i}_assay.npz'))
    else:
        from learn import run
        z=run(b[:2],ages[k],885100+3*i+k,[end])[:,:,0].astype('f')
    cases=[0,1] if not held else [0,2,16,19,27,34,36,37]
    for j in cases:
        y=native(a[j],ages[k],885100+3*i+k,end)
        np.testing.assert_array_equal(y,z[:,j])
        if not held:continue
        for it,w in enumerate([a[j,0],*y]):
            m,_=probe(w,[885402,i,k])
            np.testing.assert_allclose(m,h['lst'][k,it,j],rtol=1.e-11,atol=1.e-13)
            _,acc=probe(w,[885404,i,k],8192)
            assert acc==h['accuracy'][k,it,j]
    print('exact',i,k,len(cases),end,flush=True)
def block(d):
    from scoring import full,qid,coef
    from scipy.linalg import hadamard
    p=d['q']
    z=full(qid(d['top'],p))
    H=hadamard(32)
    np.testing.assert_array_equal(H,coef*32)
    v=np.empty_like(z)
    for j in range(32):
        v[...,j]=(z[...,H[j]>0].sum(-1)-z[...,H[j]<0].sum(-1))/32
    np.testing.assert_array_equal(v,z@coef)
    np.testing.assert_array_equal((v*v).sum(-1),np.mean(z!=0,-1))
    print('power exact',z.shape,flush=True)
if __name__=='__main__':
    t=process_time()
    if sys.argv[1]=='smoke':
        from cube import read,choose
        from collect import xp
        c=read(865004,4096)
        check(2001,1,dict(q=choose(c,xp),c=c,extra=3),64)
    else:
        from scoring import read
        block(read())
        for i,k in [(0,0),(37,1),(93,2)]:
            check(i,k,dict(np.load(root/'cases'/f'{i}_{k}_pre.npz')),held=True)
    print('CPU',process_time()-t)
