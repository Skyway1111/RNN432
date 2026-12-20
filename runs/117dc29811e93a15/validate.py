"""Independent numerical reference, paired controls, warm timings, reruns."""
import itertools
import sys
import time
import numpy as np
from scipy.special import gammaincinv,ndtr
from panel import B,J,L,K,SETUP,P4,quadrature,save,hits,rescale,four,ten,prefixes
from study import D,BASE,solve,direct,flux,angular,TMP
from controls import sobol,covariance

PERMS=np.array(list(itertools.permutations(range(4))))

def measure4(w,b,j,cost,fast=False):
    # 96 MAC dense, grant the free first zero state (80) to point controls.
    draws=int(cost//80//64*64)
    key=[5584000+b,j]
    iid=np.random.default_rng(key+[0]).standard_normal((4,draws))
    raw=hits(w,iid)
    q=sobol(key+[1],4,(int(cost)+79)//80)
    full=hits(w,q.T.copy())
    qfixed=hits(w,q[:draws].T.copy())
    r=sobol(key+[2],4,(draws+23)//24)
    ranks=np.sort(r)[:,PERMS].reshape(-1,4)
    ranked=hits(w,ranks.T.copy())
    # Product shift of iid uniforms is iid and paired across alternate shifts.
    shifted=(ndtr(iid)+np.array([.25,.5,.75,.125])[:,None])%1
    from scipy.special import ndtri
    sh=hits(w,ndtri(shifted))
    if j==0:
        assert direct(w,4,q[:4096]).mean()==hits(w,q[:4096].T.copy())
    ref=solve(w,4,P4,18,1,eps=5e-15)
    gauge=solve(rescale(w,4,4,key+[3]),4,P4,K)
    a,ap=quadrature(w,16384 if not fast else 256)
    m=max(8,int(cost//(ap/(16384 if not fast else 256))//8*8))
    # Midpoint control with one-dimensional angle grid and exact S² angular mass.
    cm=angular(w,(np.arange(m)+.5)*(2*np.pi/m))
    mean=cm[:,0].mean()
    return np.r_[ref[:,0],ref[:,11],gauge[:,0],a,ap,raw,sh,full,qfixed,ranked,
                 draws,len(q),len(ranks),mean,cm[:,1].sum()+40*m,covariance(w)]

def replay4():
    a=np.load(D/'p4.npy')
    v=np.load(D/'v4.npy')
    for b in (0,5,15):
        for j in (0,6):
            w=four(b,j)
            z=solve(w,4,P4,K)
            np.testing.assert_array_equal(z,a[b,j])
            r=measure4(w,b,j,z[:,1].sum()+SETUP)
            np.testing.assert_array_equal(r,v[b,j])
    print('exact replays of 6 forecasts, independent numerical integrals and controls')

def v4():
    a=np.load(D/'p4.npy')
    out=[]
    for b in range(B):
        t=time.perf_counter()
        out.append([measure4(four(b,j),b,j,a[b,j,:,1].sum()+SETUP) for j in range(J)])
        print('n4 validated base',b,'seconds',round(time.perf_counter()-t,3))
    save('v4',out)

def timed4():
    rng=np.random.default_rng(5584100)
    a=np.load(D/'p4.npy')
    rows=[]
    for b in range(B):
        w=four(b,0)
        c=int((a[b,0,:,1].sum()+SETUP)//80//64*64)
        x=rng.standard_normal((4,c))
        q=sobol([5584101,b],4,c).T.copy()
        cases=[lambda:solve(w,4,P4,K),lambda:hits(w,x),lambda:hits(w,rng.standard_normal((4,c))),
               lambda:hits(w,q),lambda:hits(w,sobol([5584102,b],4,c).T.copy())]
        for f in cases:f()
        times=np.zeros((9,len(cases)))
        for j in range(len(times)):
            for i in rng.permutation(len(cases)):
                t=time.perf_counter()
                cases[i]()
                times[j,i]=time.perf_counter()-t
        z=np.median(times,axis=0)
        qcount=round(len(q.T)*z[0]/z[3])
        warm=sobol([5584103,b],4,qcount)
        wallq=hits(w,warm.T.copy())
        rows.append(np.r_[c,z,qcount,len(warm),wallq])
    rows=np.array(rows)
    print('time4 n, solve/bank/fresh/sobol-bank/new Sobol seconds, wall-Sobol allowed, rounded up, p')
    for b,row in enumerate(rows):
        print(b,*[f'{v:.9g}' for v in row])
    print('timing4 medians',np.median(rows,0))
    np.save(TMP/'time4.npy',rows)

def physical(w,pre,key,c,check=False):
    from az.panel import choices
    # 16 to scale the known prefix, 3*272 suffix, 160 readout.
    count=int(c//992//32*32)
    rng=np.random.default_rng(key+[0])
    x=rng.standard_normal((count,10))
    x[:,:7]=np.linalg.norm(x[:,:7],axis=1)[:,None]*pre
    a,y=choices(w,x)
    iid=(a==y).sum()
    if check: np.testing.assert_array_equal((a==y)[:2048],direct(w,10,x[:2048]))
    q=sobol(key+[1],4,(int(c)+991)//992)
    z=np.empty((len(q),10))
    z[:,:7]=np.sqrt(2*gammaincinv(3.5,ndtr(q[:,0])))[:,None]*pre
    z[:,7:]=q[:,1:]
    a,y=choices(w,z)
    return np.array([count,iid,len(q),(a==y).sum(),(a[:count]==y[:count]).sum()])

def whole(w,b):
    from az.panel import choices
    # Two independent full-input halves for a reference-corrected unconditional check.
    def count(seed):
        rng=np.random.default_rng(seed)
        total=0
        for _ in range(64):
            x=rng.standard_normal((65536,10))
            a,y=choices(w,x)
            total+=(a==y).sum()
        return total
    return [2**22,count([5587500+b,0]),count([5587500+b,1])]

def v10():
    a=np.load(D/'p10.npy')
    out=[]
    for b in range(len(BASE)):
        t=time.perf_counter()
        w=ten(b)
        pre=prefixes(b)
        hits10=[]
        for j,p in enumerate(pre):
            hits10.append(physical(w,p,[5587000+b,j],a[b,j,1]+SETUP,j<4))
        rows=np.asarray(hits10)
        out.append(rows)
        print('n10 validated base',b,'seconds',round(time.perf_counter()-t,3))
        np.save(TMP/f'physical{b}.npy',rows)
    save('v10',out)
    save('whole',[whole(ten(b),b) for b in range(len(BASE))])

def audit10():
    a=np.load(D/'p10.npy')
    out=[]
    for b in range(len(BASE)):
        w=ten(b)
        pre=prefixes(b)
        ref=solve(w,10,pre,18,1,eps=5e-15)
        out.append(ref[:,[0,11,9,8]])
        gauge=solve(rescale(w,10,16,[5587600,b]),10,pre[:12],K)
        replay=solve(w,10,pre[:12],K)
        np.testing.assert_array_equal(replay,a[b,:12])
        print('audit10',b,'higher/order mass closure',max(abs(ref[:,0]-a[b,:,0])),
              max(abs(ref[:,11]-1)),'gauge',max(abs(gauge[:,0]-replay[:,0])))
    save('audit10',out)

def smoke():
    from study import weights,directions
    w=np.load(TMP/'pilot.npy')[0].astype(float)
    cost=SETUP+solve(w,4,P4)[:,1].sum()
    print('controls',measure4(w,800,0,cost,True))
    w=weights(0)
    pre=directions(5580009,3,10)
    t=time.perf_counter()
    for j,p in enumerate(pre):
        print('iid and QMC',physical(w,p,[5580010,j],1.25e8,True))
    print('seconds 3 physical',time.perf_counter()-t)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
