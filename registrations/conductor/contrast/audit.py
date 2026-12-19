"""Independent reconstruction from sealed inputs and class counts."""
import numpy as np
from scipy.special import ndtri,ndtr
import ctypes as ct
from pathlib import Path
import sys,time
from hashlib import sha256
R=Path(__file__).parent
N=1<<20
caps=900000<<np.arange(9)
lib=ct.CDLL(str(Path(sys.argv[1])/'.cache/direct.so'))
P=ct.c_void_p
lib.audit.argtypes=[P,P,ct.c_int,P]
def states(z):
    f=np.load(R/f'f{z}.npz')
    assert z==f['i']
    w=f['weights'];a=w[0,:16];r=w[0,16:272].reshape(16,16)
    p=np.zeros(16);v=[]
    for j in range(9):
        p=np.maximum(0,r@p+(j==0)*a)
        v.append(p)
    err=np.linalg.norm((r@np.stack(v).T)+a[:,None],axis=1)/abs(a)
    c=np.where(a>0,err,np.inf).argmin()
    score=np.linalg.norm(np.stack(v)[1:],axis=0)*abs(r[c])
    cand=sorted((h for h in range(16) if h!=c),key=lambda h:-score[h])
    j=cand[0]
    k=min(cand[-7:],key=lambda h:abs(abs(r[c,j])-abs(r[c,h])))
    np.testing.assert_array_equal(f['meta'][:3],[c,j,k])
    noise=np.random.default_rng([3410000,z]).standard_normal((4,432))
    changed=[w[0],*(w[0]+.002*noise),*(w[0]+.004*noise)]
    for h in (j,k):
        for δ in (.001,-.001,.01,-.01,.1,-.1):
            edited=w[0].copy()
            edited[16*(c+1)+h]+=r[c,j]*δ
            changed.append(edited)
    np.testing.assert_array_equal(w,changed)
    pred=f['pred']
    assert np.all((pred[:,:6,:,1]>0)&(pred[:,:6,:,1]<=caps[:6,None]))
    return w,pred[...,0]

def check(z,w,n=N):
    totals=[]
    for h in (0,1):
        rng=np.random.default_rng([3410001,z,h])
        v=0
        for k in range(n//2//8192):
            x=rng.standard_normal((8192,10))
            inp=x.T.copy()
            out=np.empty((21,4,len(x)),np.int32)
            for i in range(21):
                hits=lib.audit(w[i].ctypes.data,inp.ctypes.data,len(x),out[i].ctypes.data)
                assert hits==sum_fast(out[i,0]==out[i,1])
            if k==0:
                np.testing.assert_array_equal(np.argsort(-x,axis=1)[:,1],out[0,1])
            labels=out[:,0];y=(labels==out[:,1]).astype(int)
            dy=y-y[:1]
            f=np.sum(labels!=labels[0],1)
            diffs=np.zeros(21,int);diffs[9:15]=np.sum(y[9:15]!=y[15:21],1)
            v+=np.stack([np.sum(y,1),np.sum(dy==1,1),np.sum(dy==-1,1),f,diffs],1)
        totals.append(v)
    if n==N:
        np.testing.assert_array_equal(totals,np.load(R/f't{z}.npz')['reference'])
        print('verified',z,'all',21*N)
    else:print('smoke',z,n,'checked')
def sum_fast(x):return int(np.sum(x))
if __name__=='__main__':
    tic=time.process_time()
    if sys.argv[2]=='smoke':
        w,_=states(0);check(0,w,16384);exit()
    refs=[];m=[];full=[];h=sha256()
    for i in range(192):
        w,b=states(i);m.append(b)
        h.update((R/f'f{i}.npz').read_bytes())
        with np.load(R/f't{i}.npz') as f:
            refs.append(f['reference'])
            full.append(f['full'])
        if i in (0,58,120,191):check(i,w)
    assert h.hexdigest()==(R/'lock').read_text().strip()
    ref=np.stack(refs)
    cnt=ref[:,:,:,0].sum(1)
    data=np.stack(m)
    change=cnt-cnt[:,0:1]
    switch=ref[:,:,:,1:3].sum((1,3))
    assert np.all(ref[:,:,:,0]-ref[:,:,0:1,0]==ref[:,:,:,1]-ref[:,:,:,2])
    risk=(switch*N-change**2)/(N*(N-1))
    for i in (9,11,13):
        a=slice(i,i+2)
        g=change[:,a].astype(float)
        second=(g*g-switch[:,a])/(N*(N-1))
        iid=risk[:,a].mean()/(caps//2880)
        print('edit',i,'zero ratio',second.mean()/iid)
        for k in [0,1,3]:
            δ=data[:,a,:,k]-data[:,:1,:,k]
            mse=δ**2-2*δ*g[...,None]/N+second[...,None]
            print(k,'all budgets',mse.mean((0,1))/iid)
    true=cnt[:,19:21]-cnt[:,13:15]
    pred=data[:,19:21,3,1]-data[:,13:15,3,1]
    direct=np.array(full)[:,19:21,3]-np.array(full)[:,13:15,3]
    print('true',np.unique(np.sign(true),return_counts=True))
    for name,y in [('always',np.ones_like(true)),('model',pred),('direct',direct)]:
        print(name,np.sum(y*true>0),np.sum(y*true==0),'wrong',np.sum(y*true<0))
    print('exact 7.2M misses rows',np.argwhere(pred*true<=0).tolist())
    print('largest absolute change',abs(g/N).max(),'signed target/sham',change[:,13:15].mean()/N,change[:,19:21].mean()/N,
          'switch,abs ratios',switch[:,13:15].sum()/switch[:,19:21].sum(),abs(g).sum()/abs(change[:,19:21]).sum(),'CPU',time.process_time()-tic)
