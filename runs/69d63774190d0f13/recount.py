"""NumPy FP64 verification, alternate definitions and hidden-coordinate checks."""
from time import monotonic
import sys
from scipy.special import logsumexp
from measure import panel,evaluate,METRICS
from spec import *

def logits(w,x):
    a,r,o=split(w.astype(float))
    h=np.zeros((len(x),16))
    for v in x.T:
        h=np.maximum(0,h@r.T+v[:,None]*a)
    return h@o.T

def direct(x,z,n,base,w):
    order=x.argsort(1,kind='stable')
    y=order[:,-2]
    m=order[:,-1]
    row=np.arange(len(z))
    out=z.argmax(1)
    correct=out==y
    last=m[:n]==9
    I=y[:n]==9
    loss=logsumexp(z[:n],axis=1)-z[:n][row[:n],y[:n]]
    s=np.sort(z[:n],1)
    gap=s[:,-1]-s[:,-2]
    L=z[:n,:9].mean(1)-z[:n,9]
    M=(z[:n].mean(1)-z[:n][row[:n],m[:n]])*10/9
    V=z[:n].var(1)
    low=z[:n].argmin(1)
    miss=out[:n]!=base
    now=correct[:n]
    was=base==y[:n]
    H=last
    def avg(y):
        return np.mean(y)
    far=(x[:n,9]-x[:n,:9].max(1))>.1
    v=[avg(now),avg(loss),loss.max(),avg(gap**2),avg(V),avg(miss),avg(now&~was),avg(was&~now),
       avg(~was&~now&miss),avg(out[:n]==9),avg(L[H]**2),avg(now[H]),avg(out[:n][H]==9),
       avg(loss[H]),avg(low[H]==9),.09*avg((low==9)*H*(L**2)),avg(L[H]),avg(gap[H]**2),
       avg(miss[H]),avg((L**2*far)[H]),avg(M[~H]**2),avg(now[~H]),avg(loss[~H]),avg(low[~H]==m[:n][~H]),
       avg(miss[~H]),avg(now[I]),avg(loss[I]),avg(miss[I]),avg(out[:n]==m[:n]),avg(gap==0)]
    if len(z)>n:
        tq=z[n:]
        yt=y[n:]
        true=tq[np.arange(len(yt)),yt]
        a=tq.copy()
        a[np.arange(len(yt)),yt]=-np.inf
        strict=true>a.max(1)
        alt=yt.reshape(-1,4)[:,[2,3,0,1]].ravel()
        pair=(true-tq[np.arange(len(yt)),alt]).reshape(-1,4)
        D=pair.mean(1)
        a,r,o=split(w.astype(float))
        q=x[n:].reshape(-1,4,10)
        h=np.zeros((len(q),2,16))
        for l in range(9):
            h=np.maximum(h@r.T+q[:,::2,l,None]*a,0)
        u,v0=np.moveaxis(h@r.T,1,0)
        e,f=[-q[:,k,9,None]*a for k in (0,1)]
        cap=np.maximum(0,np.minimum(np.maximum(u,v0),np.maximum(e,f))-np.maximum(np.minimum(u,v0),np.minimum(e,f)))
        contrast=o[yt[::4]]-o[yt[1::4]]
        exact=.25*(cap*np.sign((u-v0)*a)*contrast).sum(1)
        np.testing.assert_allclose(exact,D,atol=1e-9,rtol=1e-9)
        v.extend([avg(strict.reshape(-1,4).all(1)),avg((pair>0).all(1)),avg(exact>0),avg(D),avg(D**2)])
    else:
        v.extend([0.]*5)
    peak=s[H,-1]
    v.extend([np.max(abs(L[H])),avg(z[:n,9][H]-peak),avg(peak-z[:n,9][H]>20),
              avg(miss&(out[:n]==m[:n])),avg(miss&(out[:n]==9)),avg(miss&(base==9)),avg(loss>10)])
    return np.array(v)

def gauge(w,x,z,key):
    rng=np.random.default_rng(key)
    a,r,o=split(w.astype(float))
    pi=rng.permutation(16)
    scale=np.exp(rng.uniform(-1.5,1.5,16))
    w2=np.r_[a[pi]*scale,(r[pi][:,pi]*scale[:,None]/scale).ravel(),(o[:,pi]/scale).ravel()]
    j,s=address(w.astype(float))
    other,peak=address(w2)
    assert (s==0 or j==pi[other]) and np.isclose(s,peak)
    z2=logits(w2,x)
    np.testing.assert_allclose(z,z2,atol=1e-6,rtol=1e-8)
    # Recenter output columns. Both veto and top-two margins are invariant.
    z3=logits(np.r_[w[:272],(o-o.mean(0)).ravel()],x)
    np.testing.assert_allclose(z-z.mean(1,keepdims=True),z3,atol=1e-6,rtol=1e-8)
    return np.max(abs(z-z2))

def check(stage,age,rep,nstarts):
    dev=stage=='dev'
    bad=stage=='bad'
    count=0
    errors=np.zeros(42)
    ga=0.
    tic=monotonic()
    for i in range(nstarts):
        k,r=divmod(i,GROUP)
        if r==0:
            name=f'{stage}{k}_{age}_{rep}'
            rows=read(name)['w']
            obs=read('metric'+name)['val']
        key=DEV+400+i if dev else START+3000+rep*1000+i
        x=panel(key,8192,0 if bad else 4096)
        # Independent ranking and four-case target law.
        if not bad:
            q=x[8192:].reshape(-1,4,10)
            top2=q[:,:,:9].argsort(2)[:,:,-2:]
            assert (top2[:,0,0]==top2[:,2,1]).all()
            pair=q.argsort(2)[:,:,-2]
            np.testing.assert_array_equal(pair,top2[:,0,[1,0,0,1]])
        w=rows[r,-1]
        base=logits(w[0],x).argmax(1)[:8192]
        if not bad:
            ga=max(ga,gauge(w[0],x[:512],logits(w[0],x[:512]),START+7100+i))
        for arm in range(len(w)) if dev or i<4 else ([0,3,4,6] if bad else [0,1,2,3,4]):
            z=logits(w[arm],x)
            got=direct(x,z,8192,base,w[arm])
            ref=obs[r,-1,arm]
            errors=np.maximum(errors,abs(got-ref)/(1+abs(got)))
            np.testing.assert_allclose(got,ref,rtol=1e-8,atol=1e-8)
            count+=1
        if (i+1)%32==0:
            print('recounted',i+1,'elapsed',monotonic()-tic)
    print('verified',stage,age,rep,'arm-starts',count,'max scaled error',errors.max(),
          'hit,Y,flip,wrong',errors[[0,30,5,8]],'gauge max',ga)

if __name__=='__main__':
    mode,age,rep,n=sys.argv[1:]
    check(mode,int(age),int(rep),int(n))
