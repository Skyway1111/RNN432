"""At a final crossing, which side of the kink does the record gate implement?"""
from cohort import *
from time import process_time


def trial(w,x,e):
    a,r,o=w
    x=x[x[:,:9].max(1)>0]
    n=len(x)
    i=np.arange(n)
    prev=x[:,:9]
    k=prev.argmax(1)
    m=prev[i,k]
    s=np.maximum(np.sort(prev,1)[:,-2],0)
    gap=(m-s)*.5
    h,_=field.states(w,x)
    z=h[-2]@r.T+m[:,None]*a
    offsets=np.array([-1,0,1])[:,None]*gap
    hidden=np.maximum(z[None]+offsets[:,:,None]*a,0)
    logits=hidden@o.T
    f=logits[:,i,k]-logits[:,:,9]
    y=np.stack((np.full(n,9),k))
    good=logits[[0,2]].argmax(2)==y
    delta=hidden[[0,2],:,e]-hidden[1,:,e]
    v=delta*(o[k,e]-o[9,e])
    clamped=logits[[0,2]]-delta[:,:,None]*o[:,e]
    credit=good.mean(1)-(clamped.argmax(2)==y).mean(1)
    d=f[[0,2]]-f[1]
    # The only kinks in final logits come from these 16 gates.
    def moments(x):
        return [x[0].mean(),x[1].mean(),(x[1]+x[0]).mean(),(x[1]-x[0]).mean()]
    return np.r_[a[e]>0,good.mean(1),credit,moments(v),moments(d),moments(d-v),
                 (o[:,e].mean()-o[9,e])*abs(a[e]),np.mean(abs(delta),1)]


def dev():
    q=load(CACHE/'dev32_65536.npz')
    rows=[]
    for i,ws in enumerate(q['w'][:,:,-1]):
        x=np.random.default_rng(DEV+1120+i).normal(size=(2048,10))
        p=np.random.default_rng(DEV+1210+i).normal(size=(1024,10))
        for row in ws:
            w=unpack(row)
            a,r,o=w
            h,_=field.states(w,p)
            e=np.mean((h[-2]@r.T/a+p[:,:9].max(1).clip(0)[:,None])**2,axis=0).argmin()
            rows.append(trial(w,x,e))
    rows=np.stack(rows)
    for sign in (0,1):
        mask=rows[:,0]==sign
        print('E sign',sign,mask.sum(),'hit ±, clamped credit ±, E,total,rest (below above sum diff), readout, abs delta')
        print('mean',rows[mask].mean(0).round(5))
        print('median',np.median(rows[mask],0).round(5))
    print('CPU',process_time())


if __name__=='__main__' and sys.argv[1]=='dev':
    dev()


SUBSET=('N','D','C','D/C','DC','CD','H','A','B','L','F','U')
KEYS=('positive','e','old','new','below','above','belowRest','aboveRest','natural','sham',
      'rival','share','max','positiveMass','dominant','gains','recruit','gated','elastic','shamNatural')


def probe(w,x,e,rotation,include_std=False):
    a,r,o=w
    prev=x[:,:9]
    k=prev.argmax(1)
    m=prev.max(1)
    s=np.maximum(np.sort(prev,1)[:,-2],0)
    gap=(m-s)*.5
    assert (m>0).all()
    h=np.zeros((len(x),16))
    for v in prev.T:
        h=(h@r.T+v[:,None]*a).clip(0)
    mid=h@r.T+m[:,None]*a
    center=mid.clip(0)
    lower=(mid-gap[:,None]*a).clip(0)
    upper=(mid+gap[:,None]*a).clip(0)
    value=(o[k]-o[9])*(upper-lower)
    absolute=abs(value).mean(0)
    mass=absolute/(absolute.sum()+1.e-30)
    rival=mass.copy()
    rival[e]=-1.
    c=rival.argmax()
    both=np.stack((lower,upper))
    logits=both@o.T
    y=np.stack((np.full(len(k),9),k))
    right=logits.argmax(2)==y
    def change(j,roll=0):
        dose=both[:,:,j]-center[:,j]
        q=logits-dose[:,:,None]*np.roll(o[:,j],roll)
        return right.mean(1)-(q.argmax(2)==y).mean(1)
    # x10 is untouched here. Keep the same positive-prefix subset, truth by all ten ranks.
    y0=x.argsort(1)[:,-2]
    actual=(mid+(x[:,9]-m)[:,None]*a).clip(0)
    z=actual@o.T
    def natural(roll):
        q=z-(actual[:,e]-center[:,e])[:,None]*np.roll(o[:,e],roll)
        return (z.argmax(1)==y0).mean()-(q.argmax(1)==y0).mean()
    swing=value.mean(0)
    values=np.r_[a[e]>0,e,right.mean(1),change(e),change(c),natural(0),change(e,rotation).mean(),
                 c,mass[e],mass.max(),mass[a>0].sum(),mass.argmax()==e,swing[e],swing.sum()-swing[e],
                 mass[e]>.5,np.sum(mass**2),natural(rotation)]
    return np.r_[values,z.std(1).mean()] if include_std else values


def batch(d,arms,panel,number,seed,n):
    from time import process_time
    q=[]
    for i,ws in enumerate(d):
        rng=np.random.default_rng([seed+i,number])
        x=rng.normal(size=(n,10))
        x=x[x[:,:9].max(1)>0]
        k=rng.integers(1,10)
        q.append([probe(unpack(w),x,int(e),k) for w,e in zip(ws,panel[i])])
        if (i+1)%64==0:print('probe',i+1,round(process_time(),3))
    q=np.stack(q)
    assert q.shape==(len(d),len(arms),len(KEYS)) and np.isfinite(q).all()
    return q


def develop():
    z=load(CACHE/'dev32_65536.npz')
    ids=[list(z['arms']).index(k) for k in SUBSET]
    w=z['w'][:,ids,-1]
    gates=[]
    for i,p in enumerate(w):
        x=np.random.default_rng(DEV+1210+i).normal(size=(1024,10))
        u=[]
        for t in p:
            a,r,o=unpack(t)
            h,_=field.states((a,r,o),x)
            u.append(np.mean((h[-2]@r.T/a+x[:,:9].max(1).clip(0)[:,None])**2,axis=0).argmin())
        gates.append(u)
    q=batch(w,SUBSET,gates,6,DEV+1120,2048)
    print(*KEYS)
    for sign in (0,1):
        print('conditional',sign,q[q[:,:,0]==sign].mean(0).round(4))
    for k,v in zip(SUBSET,q.mean(0)):print(k,v.round(4))
    print('CPU',process_time())


def measure(repeat):
    z=load(ROOT/'main_end.npz')
    m=load(ROOT/'main_res.npz')
    ids=[list(z['arms']).index(k) for k in SUBSET]
    panel=m['data'][:,-1,ids,list(m['keys']).index('gate')]
    n=128 if repeat else 512
    q=batch(z['w'][:n,ids],SUBSET,panel[:n],6,2334000 if repeat else TEST,4096)
    put(ROOT/('crossing_repeat.npz' if repeat else 'crossing_obs.npz'),arms=np.array(SUBSET),keys=np.array(KEYS),data=q)


if __name__=='__main__' and sys.argv[1]!='dev':
    dict(test=develop,run=lambda:measure(False),repeat=lambda:measure(True))[sys.argv[1]]()
