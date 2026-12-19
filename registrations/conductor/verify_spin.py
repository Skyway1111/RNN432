"""Check the retuned clock using dual left eigenvectors and a second inference backend."""
import sys
from pathlib import Path
from time import process_time
import torch as t
import numpy as np
from scipy.linalg import eig
t.set_num_threads(1)
t.set_default_dtype(t.float64)
root=Path(__file__).resolve().parent/'rhythm/rotate'
def load(tag,s):return dict(np.load(root/f'{tag}-{s}.npz'))
def choices(rows,x,b):
    params=t.tensor(rows).reshape(-1,432)
    a=params[:,:16]
    R=params[:,16:272].reshape(-1,16,16)
    o=params[:,272:].reshape(-1,10,16)
    h=t.zeros(len(a),len(x),16)
    for j in range(10):
        h=t.baddbmm(x[:,j,None]*a[:,None],h,R.mT).relu_()
    k=(h@o.mT).argmax(2)
    return k.reshape(*rows.shape[:-1],-1)
def group_signal(k,y,b):
    # angle contrast for each of the two neighbor groupings
    labels=t.tensor(b)
    r=[]
    for j in (0,2):
        c=labels[j]
        r.append((c[k]==c[y]).double().mean(-1))
    score=r[0]-r[1]
    return (score[...,0]-score[...,1])/2
def adjust(p):
    R=p[16:272].reshape(16,16)
    L,V,Q=eig(R,left=True,right=True)
    k=np.argmax(abs(L)*(L.imag>1e-8))
    assert L[k].imag>0
    outer=np.outer(Q[:,k],V[:,k].conj())/np.vdot(V[:,k],Q[:,k])
    D=2*np.real((np.exp(1j*np.array([-1,1])*np.pi/5)-1)[:,None,None]*L[k]*outer)
    return (R+D).reshape(2,256)
def one(s,x):
    f=load('body',s)
    b=f['b']
    assert np.all(b.sum(-1)==0)
    peaks=np.square(abs(np.fft.rfft(b[:5])[:,1:]))
    peaks[:,-1]*=.5
    assert np.array_equal(peaks.argmax(1),np.arange(5))
    c=t.from_numpy(b[5])
    e=load('edit',s)
    tr=load('train',s)
    y=x.topk(2,dim=1).indices[:,1]
    V=[]
    for k in range(3):
        rec=adjust(f['body'][1+k,1])
        g=e['v'][k,1:3]
        np.testing.assert_allclose(rec,g[:,16:272],atol=1e-10,rtol=0.)
        block=np.stack([g,tr['a'][k,1:3,-1],tr['b'][k,1:3,-1],e['new'][k,1:3,-1],
            tr['l'][1,k],tr['l'][2,k],e['locks'][2,k]])
        K,W,Z,P,L,F,H=choices(block,x,b)
        dist=t.nn.functional.one_hot(y,10).double()
        mean=(c[K]@dist)
        guess=t.tensor(e['score'][k,1:3,0])
        def code(A):
            return A.argsort(1,descending=True).argsort(1)<5
        ok=code(mean)==code(guess)
        unequal=W[0]!=W[1]
        row=[ok.double().mean(),ok.all(1).double().mean(),(code(mean/dist.sum(0))==code(guess)).double().mean()]
        row+=list(group_signal(t.stack([W,Z,P,L,F]),y,b[k:k+3]))
        row+=[(W==P).double().mean(),(W==Z).double().mean(),(W==H).double().mean(),(W!=L).double().mean(),
              (W==y).double().mean(),(L==y).double().mean(),unequal.double().sum(),(unequal&(W==P).all(0)).sum()]
        V.append(row)
    return np.array(V)
if __name__=='__main__':
    tic=process_time()
    x=t.randn(8192,10,generator=t.Generator().manual_seed(868815))
    rows=[]
    for i in range(1 if 'smoke' in sys.argv else 64):
        rows.append(one(868000+i,x))
        if (i+1)%16==0:print('checked',i+1,process_time()-tic,flush=True)
    z=np.stack(rows).mean((0,1))
    print('site all normalized J repeat forecast lockedR frozenBody predicted repeated projectedOnly Rchange Nacc Racc changed count joint matches',z)
    print('joint recall',z[-1]/z[-2])
