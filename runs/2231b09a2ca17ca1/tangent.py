"""Open either side of an otherwise fixed true tie. Resolve the shift and slope channels of R."""
from geometry import *
from scipy.special import expit
from paired import Table

GAPS=(.005,.05)
SUBSETS=('all','binary','changed','rest')


def unit(d):
    norm=np.linalg.norm(d,axis=1)
    return d/np.maximum(1.e-30,norm[:,None]),norm


def study_gap(w,x,kind,check=False):
    a,r,o=w
    rows=np.arange(len(x))
    z=mate(x,kind)
    mid=.5*(x+z)
    start=x.argsort(1)[:,-2]
    end=z.argsort(1)[:,-2]
    direction=.5*(np.eye(10)[start]-np.eye(10)[end])*(-1 if kind=='A' else 1)
    h,p=field.states(w,mid)
    u=np.zeros_like(h)
    for j,v in enumerate(direction.T):
        u[j+1]=(u[j]@r.T+v[:,None]*a)*(h[j+1]>0)
    d=field.backward(w,h,np.eye(10)[start]-np.eye(10)[end])
    proj=lambda b:(d[:,1:].swapaxes(1,2)@b[1:-1].swapaxes(0,1)).reshape(len(x),256)
    normal,size=unit(proj(h))
    q=proj(u)
    shift=project(normal,q)
    tangent,rise=unit(q-shift[:,None]*normal)
    singular=rise<=1.e-7*np.linalg.norm(q,axis=1)
    tangent[singular]=0
    rise[singular]=0
    odds=o[start]-o[end]
    bias=project(odds,h[-1])
    effect=project(odds,u[-1])
    high=(p[rows,start]+p[rows,end]>.99)
    out=[]
    for gap in GAPS:
        plus=mid+gap*direction
        minus=mid-gap*direction
        np.testing.assert_array_equal(plus.argsort(1)[:,-2],start)
        np.testing.assert_array_equal(minus.argsort(1)[:,-2],end)
        f,_,h1=recurrent(w,plus,ret=True)
        g,_,h2=recurrent(w,minus,ret=True)
        changed=((h1>0)!=(h2>0)).any((0,2))
        stable=~changed
        if check:
            assert np.any(stable)
            for h0,sgn in ((h1,1),(h2,-1)):
                np.testing.assert_allclose(h0[:,stable],(h+sgn*gap*u)[:,stable],rtol=1.e-9,atol=1.e-10)
            np.testing.assert_allclose(project(tangent,normal),0,atol=1.e-8)
        k=expit(-bias-gap*effect)*expit(bias-gap*effect)
        pred=(-k*(size**2-(gap*shift)**2),k*(gap*rise)**2)
        traces=[]
        for v,b in zip((normal,tangent),pred):
            i,j=project(v,f),project(v,g)
            actual=i*j
            metrics=np.stack((np.ones(len(i)),actual,.5*(i*i+j*j),actual>0,actual<0,
                              b,abs(b-actual),abs(actual)),axis=1)
            masks=(np.ones(len(i),bool),stable&high,changed,stable&~high)
            traces.append(np.stack([metrics[sel].sum(0) for sel in masks]))
        out.append(np.stack(traces))
    return np.stack(out)


def acquire(dev=False):
    if dev:
        from az import zoo
        states=[np.stack([field.pack(zoo.checkpoint(i,t*1024)) for t in (16384,65536)]) for i in range(5)]
    else:states=load(ROOT/'prefix.npz')['state'][:,2:,0]
    out=[]
    for i,steps in enumerate(states):
        x=conditional(2048,[DEV+1510+i if dev else 2339000+i,2])
        out.append([[study_gap(unpack(w),p,k,dev) for p,k in zip(x,'AB')] for w in steps])
        if (i+1)%16==0:print('tangent',i+1,'CPU',process_time())
    if dev:
        table(np.stack(out))
        print('CPU',process_time())
    else:put(ROOT/'tangent.npz',data=np.stack(out),gaps=GAPS)


def table(z):
    # axes start, age, tie, gap, channel, subset, metric
    print('P2 slope check n',len(z),'coverage, normal alignment, tangent alignment, tangent positive, power tangent/normal, binary rel L1 normal/tangent')
    t=Table(len(z),BOOT+10)
    for j,gap in enumerate(GAPS):
        for l,k in enumerate('AB'):
            for i,sel in enumerate(SUBSETS):
                x=z[:,:,l,j,:,i].mean((0,1))
                q,s=x
                print(gap,k,sel,np.round([q[0]/2048,q[1]/q[2],s[1]/s[2],s[3]/s[0],s[2]/q[2],
                                         q[6]/q[7],s[6]/s[7]],7))
            for i in (0,1):
                normal,tangent=z[:,:,l,j,:,i].transpose(2,3,0,1)
                label=f'{gap} {k} {SUBSETS[i]}'
                t.ratio(label+' normal',normal[1],normal[2],upper=-.25 if j==0 else np.inf)
                t.ratio(label+' tangent',tangent[1],tangent[2],.20 if j==0 else -np.inf)
                t.ratio(label+' positive tangent',tangent[3],tangent[0],.65 if i==1 and j==0 else -np.inf)
                t.ratio(label+' relative power',tangent[2],normal[2],upper=.01 if i==1 and j==0 else np.inf)
    t.report()


if __name__=='__main__':
    if sys.argv[1]=='report':table(load(ROOT/'tangent.npz')['data'])
    else:acquire(sys.argv[1]=='dev')
