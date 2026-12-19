"""Reconstruct every dose, verify all rankings, and repeat dense inference separately."""
from pathlib import Path
import ctypes as ct
import sys,time
import numpy as np
from scipy.special import ndtr
from hashlib import sha256
R=Path(__file__).parent/'held'
N=524288
caps=900000<<np.arange(4)
lib=ct.CDLL(str(Path(sys.argv[1])/'.cache/direct.so'))
P=ct.c_void_p
lib.audit.argtypes=[P,P,ct.c_int,P]
def design(z,f):
    w=f['w']
    a=w[0,:16];r=w[0,16:272].reshape(16,16)
    h=np.zeros(16);U=[]
    for j in range(9):
        h=np.maximum(0,r@h+(j==0)*a)
        U.append(h)
    cost=np.linalg.norm(np.array(U)@r.T+a,axis=0)/abs(a)
    c=np.where(a>0,cost,np.inf).argmin()
    delay=np.linalg.norm(np.stack(U)[1:],axis=0)*abs(r[c])
    idx=sorted((h for h in range(16) if h!=c),key=lambda h:-delay[h])
    assert c==f['c'] and a[c]>0
    np.testing.assert_array_equal(idx,f['row'])
    x=np.random.default_rng([3420001,z]).standard_normal((4096,10))
    h=np.zeros((16,len(x)))
    v=[]
    for xx in x[:,:-1].T:
        h=np.maximum(0,r@h+a[:,None]*xx)
        v.append(h)
    hh=np.concatenate(v,axis=1)
    rms=np.linalg.norm(hh,axis=1)/np.sqrt(hh.shape[1])
    thr=-r[c]@hh/a[c]
    zed=hh[idx]/np.where(rms[idx,None]>0,rms[idx,None],1)
    eps=1.e-5
    fd=(ndtr(thr)-ndtr(thr-eps*zed))/eps
    mid=(ndtr(thr+eps*zed)-ndtr(thr-eps*zed))/(2*eps)
    np.testing.assert_allclose(f['f'][6],mid.mean(1),atol=5.e-10)
    np.testing.assert_allclose(f['f'][2],rms[idx],atol=1.e-12)
    for t in range(90):
        row=idx[(t//2)%15]
        v=w[0].copy();z0=16*(c+1)+row
        dose=(.05,.01,.05)[t//30]
        scale=rms[row] if t>=30 else rms[idx[0]]
        if scale>0 and rms[row]>0:v[z0]+=(-1)**t*dose*a[c]/scale
        np.testing.assert_allclose(v,w[t+1],rtol=1.e-10,atol=1.e-12)
    return max(abs(mid.mean(1)-f['f'][6]))
def reference(z,w,n):
    totals=[]
    for h in (0,1):
        rng=np.random.default_rng([3420002,z,h])
        count=0
        for k in range(n//2//8192):
            x=rng.normal(size=(8192,10))
            xt=x.T.copy()
            out=np.empty((91,4,len(x)),np.int32)
            for j in range(91):
                correct=lib.audit(w[j].ctypes.data,xt.ctypes.data,len(x),out[j].ctypes.data)
                assert correct==np.sum(out[j,0]==out[j,1])
            y=out[:,0]
            truth=np.argsort(-x,axis=1)[:,1]
            np.testing.assert_array_equal(truth,out[0,1])
            good=(y==truth).astype(int)
            jump=good-good[0]
            count+=np.column_stack([g.sum(1) for g in (good,jump>0,jump<0,y!=y[0])])
        totals.append(count)
    if n==N:
        np.testing.assert_array_equal(totals,np.load(R/f't{z}.npz')['obs'])
        print('verified',z,n*91,flush=True)
    else:print('smoke',z,n,'checked')
def trial(smoke):
    if smoke:
        import study
        f=study.match(study.models()[0],0)
        print('derivative err',design(0,f))
        reference(0,f['w'],16384)
        return
    assert all((R/f't{i}.npz').exists() for i in range(48,192))
    h=sha256();eps=0
    d=[];q=[];pred=[];feats=[]
    for z in range(48,192):
        file=R/f'p{z}.npz'
        h.update(file.read_bytes())
        f=dict(np.load(file));eps=max(eps,design(z,f))
        if z in [48,81,125,191]:reference(z,f['w'],N)
        hits,up,down,flip=np.load(R/f't{z}.npz')['obs'].astype('int64').sum(0).T
        np.testing.assert_array_equal(hits[0]-hits,down-up)
        d.append((hits[0]-hits[1:]).reshape(3,15,2))
        q.append((up[1:]+down[1:]).reshape(3,15,2))
        pred.append((f['pred'][0]-f['pred'][1:]).reshape(3,15,2,4))
        feats.append(f['f'])
    assert h.hexdigest()==(R/'lock').read_text()
    print('max error',eps)
    y=np.array(d);v=np.array(q);p=np.array(pred)
    sq=(y*y-v)/(N*(N-1))
    mse=sq[...,None]-2*y[...,None]*p/N+p*p
    sigma=(N*v-y*y)/(N*(N-1))
    print('MSE ratio',mse.mean((0,2,3))/sigma.mean((0,2,3))[:,None]*(caps//2880))
    Q=v.mean(3)
    D=y.mean(3)
    print('target/weak',Q[:,:,0].mean(0)/Q[:,:,8:].mean((0,2)))
    def rank(a,b):
        return np.mean([np.mean(np.where(g==0,.5,g>0)) for i in range(15) for j in range(i) for g in [(a[:,i]-a[:,j])*(b[:,i]-b[:,j])]])
    print('Q concordance',[rank(Q[:,j],np.array(feats)[:,2 if j==0 else 6]) for j in range(3)])
    print('D concordance',rank(D[:,2],p[:,2,:,:,-1].mean(-1)))
if __name__=='__main__':
    t=time.process_time()
    trial('pilot' in sys.argv)
    print('seconds',time.process_time()-t)
