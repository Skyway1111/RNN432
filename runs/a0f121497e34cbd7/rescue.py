"""Matched activation substitutions of the sender predicted to oppose the treatment."""
from report import *


def observe(w,p,c):
    a,r,o = w
    h = forward(w,p.x[:,:9])
    v = forward(w,p.donor[:,:9])
    b = -r[c]/a[c]
    q = (v-h)*b
    t = h@b
    z = forward(w,p.x[:,9:],h)@o.T
    u = impulse.pulse(w)[1]*b
    pair = (forward(w,onlytwo(p.donor[:,:9]))-forward(w,onlytwo(p.x[:,:9])))*b
    def act(delta):
        return perturb(w,c,p.x[:,-1],z,t,delta)
    return q,u,pair,act,z.argmax(1)


def restorations(orig,target,bad,answer,y):
    hit = target==answer
    change = bad!=target
    wrong = target!=y
    error = wrong & (orig==y)
    return np.array([len(y),change.sum(),(change&hit).sum(),(~change&~hit).sum(),hit.sum(),
                   wrong.sum(),(wrong&change).sum(),(wrong&change&hit).sum(),(wrong&hit).sum(),
                   error.sum(),(error&change).sum(),(error&change&hit).sum(),(error&hit).sum(),
                   (answer==y).sum(),(bad==y).sum(),(target!=orig).sum()])


def trial(n,f,p,ids,s,oracle,rng):
    c,j,k,r = ids
    diff = f[0]-n[0]
    du = f[1]-n[1]
    dx = f[2]-n[2]
    score = -(du.T@du[:,s])
    score[s] = -np.inf
    order = np.argsort(-score,kind='stable')
    b,b2 = order[:2]
    alt = k if s==j else j
    native = np.where(np.arange(16)==s,-1,(n[1]**2).sum(0)).argmax()
    A,B = diff[:,s],diff[:,b]
    random = B*rng.choice([-1.,1.],size=len(B))
    denominator = np.linalg.norm(diff[:,b2])
    normed = diff[:,b2]*np.linalg.norm(B)/max(1e-50,denominator)
    choices0 = dict(partner=B,second=diff[:,b2],native=diff[:,native],alternative=diff[:,alt],
                    measured=diff[:,oracle],reverse=-B,sign=random,match=normed,
                    all=diff.sum(1)-A,none=np.zeros_like(B))
    out = dict(ids=np.array([s,b,b2,native,alt,oracle]),mom=np.array([A@A,B@B,A@B,denominator]))
    for h,(sign,src) in enumerate(((1,n),(-1,f))):
        act = src[3]
        movement = src[0].sum(1)
        target = act(movement)
        bad = act(movement+sign*A)
        real = act(movement+sign*(A+B))
        for key,val in choices0.items():
            z = act(movement+sign*(A+val))
            out[str(h)+'/'+key] = restorations(src[-1],target,bad,z,p.y)
        for key,q in [('pulse',du[p.lag,b]*p.step),('two',dx[:,b]),('flat',du[:,b].mean()*p.step)]:
            pred = act(movement+sign*(A+q))
            out[str(h)+'/'+key] = choices(bad,real,pred,p.y)
        assert np.array_equal(out[str(h)+'/none'][[2,3]],[0,0])
    return out


def measure(age,dev=False,repeat=False):
    if dev:
        z = data(CACHE/'dev.npz')
        weights = {k:z['w'][:,l,-1] for l,k in enumerate(ARMS[:4])}
        ids,n = z['ids'],4
    else:
        z = data(HERE/f'comp{age}.npz')
        weights = paired_array(age)
        ids = data(HERE/'active.npz')['ids']
        n = GROUP if repeat else min(COUNT,len(z['a']))
    rows = []
    for i in range(n):
        p = Panel([DEV+1760 if dev else 2176970+int(repeat),i],1024 if dev else 8192)
        rng = np.random.default_rng([DEV+1760 if dev else 2176970+int(repeat),i,1])
        c,j,k,r = ids[i]
        native = observe(unpack(weights['N'][i]),p,c)
        out = []
        for arm,s in (('J',j),('K',k)):
            partner = observe(unpack(weights[arm][i]),p,c)
            oracle = (k if s==j else j) if dev else int(z['a'][i,list(z['arms']).index(arm),4])
            q = trial(native,partner,p,ids[i],s,oracle,rng)
            if not dev:
                assert q['ids'][1]==z['pulse'][i,list(z['arms']).index(arm),4]
            out.append(q)
        rows.append(stack(out))
        if (i+1)%32==0:
            print('through',i,'CPU',round(process_time(),2))
    if not dev:
        save('restore'+str(age)+('_repeat' if repeat else ''),rows)
    return stack(rows)


def summarize(z):
    print('starts',len(z['ids']),'both J,K, b matches second ranked candidate or strongest native or other tested site or oracle',
          np.mean(z['ids'][:,:,1,None]==z['ids'][:,:,2:],axis=(0,1)))
    for i in [0,1]:
        print('N anchor' if i==0 else 'F anchor')
        v = {k[2:]:q.sum(1) for k,q in z.items() if k.startswith(str(i)+'/')}
        print('method | gross restoration, new damage/N, net gain/N, wrong restored, new wrong restored, raw first 13')
        for name,d in v.items():
            q = d.sum(0)
            if d.shape[1]==15:
                print('response forecast',name,fmt(2*q[2]/(q[0]+q[1]),q[4]/q[3],q[6]/q[5]),*q[:7])
            else:
                print(name,fmt(q[2]/q[1],q[3]/q[0],(q[2]-q[3])/q[0],q[7]/q[6],q[11]/q[10]),*q[:13])
        a = v['partner']
        show('partner restoration',ratio(a[:,2],a[:,1]))
        show('partner restoration on target errors',ratio(a[:,7],a[:,6]))
        show('partner restoration new wrong destinations',ratio(a[:,11],a[:,10]))
        show('pulse F1 vs actual repair',f1(v['pulse']))
        show('two F1 vs actual repair',f1(v['two']))
        for name in ('none','native','second','alternative','sign','reverse','match','measured','all'):
            b = v[name]
            show('partner gross less '+name,ratio(a[:,2]-b[:,2],a[:,1]))
            show('partner net less '+name,ratio(a[:,4]-b[:,4],a[:,0]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for fn in sorted(HERE.glob('restore*.npz')):
            print(fn.name)
            summarize(data(fn))
    else:
        summarize(measure(int(sys.argv[1]),'dev' in sys.argv,'repeat' in sys.argv))
