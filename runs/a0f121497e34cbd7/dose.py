"""Use one pulse to decide how much of one opposing sender to transplant."""
from rescue import *


def fraction(x,y):
    return np.divide(-x,y,out=np.zeros_like(x),where=y!=0).clip(0,1)


def perrow(values,s):
    x = values[:,s]
    opposite = -np.sign(x)[:,None]*values
    opposite[:,s] = -np.inf
    best = opposite.argmax(1)
    lam = fraction(x,values[np.arange(len(x)),best])
    return best,lam


def trialdose(n,f,p,s,rng):
    diff = f[0]-n[0]
    du = f[1]-n[1]
    two = f[2]-n[2]
    A = diff[:,s]
    G = du[:,s]
    ix,l = np.arange(len(A)),p.lag
    dot = du.T@G
    dot[s] = np.inf
    b = dot.argmin()
    glob = fraction(dot,(du**2).sum(0))
    fitted = ((G[:,None]+glob*du)**2).sum(0)
    fitted[s] = np.inf
    best = fitted.argmin()
    fixed = fraction(G,du[:,b])
    partner,lam = perrow(du,s)
    j2,v2 = perrow(two,s)
    oracle,alpha = perrow(diff,s)
    later = (l+1)%9
    target = diff[ix,partner[l]]*lam[l]
    scrambled = diff[ix,partner[later]]*lam[later]
    controls = dict(whole=diff[:,b],fixed=glob[b]*diff[:,b],least=glob[best]*diff[:,best],
                    same=fixed[l]*diff[:,b],pulse=target,shift=scrambled,
                    matched=scrambled*np.linalg.norm(target)/max(1e-24,np.linalg.norm(scrambled)),
                    coin=target*rng.choice([-1.,1.],size=len(ix)),two=diff[ix,j2]*v2,
                    oracle=diff[ix,oracle]*alpha,all=diff.sum(1)-A,none=np.zeros_like(A))
    out = dict(sites=np.array([s,b,best]),lam=lam,partner=partner)
    for k,(sgn,src) in enumerate(((1,n),(-1,f))):
        act = src[3]
        movement = src[0].sum(1)
        ref = act(movement)
        bad = act(movement+sgn*A)
        for name,delta in controls.items():
            repaired = act(movement+sgn*(A+delta))
            out[str(k)+'/'+name] = np.r_[restorations(src[-1],ref,bad,repaired,p.y),
                                         delta@delta,np.sum((delta+A)**2),A@A]
    return out


def evaluate(age,dev=False,repeat=False):
    if dev:
        z = data(CACHE/'dev.npz')
        w = {a:z['w'][:,l,-1] for l,a in enumerate(ARMS[:4])}
        ids,n = z['ids'],4
    else:
        w = paired_array(age)
        ids = data(HERE/'active.npz')['ids']
        n = min(len(w['J']),len(w['K']),GROUP if repeat else COUNT)
    rows = []
    for i in range(n):
        key = DEV+1930 if dev else 2176972+int(repeat)
        p = Panel([key,i],1024 if dev else 8192)
        rng = np.random.default_rng([key,i,1])
        c,j,k,r = ids[i]
        native = observe(unpack(w['N'][i]),p,c)
        out = []
        for arm,s in (('J',j),('K',k)):
            partner = observe(unpack(w[arm][i]),p,c)
            q = trialdose(native,partner,p,s,rng)
            out.append(q)
        rows.append(stack(out))
    if not dev:
        save('dose'+str(age)+('_repeat' if repeat else ''),rows)
    return stack(rows)


def results(z):
    print('Adaptive change to one compensating edge, starts',len(z['lam']))
    print('mean dosage, fraction partial and partner changes across delays',z['lam'].mean(),
          ((z['lam']>0)&(z['lam']<1)).mean(),np.mean(z['partner']!=z['sites'][:,:,1,None]))
    for i in [0,1]:
        print('N anchor' if i==0 else 'F anchor')
        v = {k[2:]:q.sum(1) for k,q in z.items() if k.startswith(str(i)+'/')}
        print('method, gross restoration, new damage/N, net gain/N, wrong restored, new wrong restored, RMS dose, residual SSE ratio, raw disrupted restored new-harm')
        for name,d in v.items():
            q = d.sum(0)
            print(name,fmt(q[2]/q[1],q[3]/q[0],(q[2]-q[3])/q[0],q[7]/q[6],q[11]/q[10],
                           np.sqrt(q[16]/q[0]),q[17]/q[18]),*q[1:4].astype(int))
        a = v['pulse']
        show('adaptive pulse gross',ratio(a[:,2],a[:,1]))
        show('adaptive pulse net/disrupted',ratio(a[:,2]-a[:,3],a[:,1]))
        show('adaptive pulse on target errors',ratio(a[:,7],a[:,6]))
        show('adaptive pulse on newly induced errors',ratio(a[:,11],a[:,10]))
        for name in ('none','whole','fixed','least','same','shift','coin','matched','two','oracle','all'):
            b = v[name]
            show('adaptive pulse net less '+name,ratio(a[:,4]-b[:,4],a[:,0]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for fn in sorted(HERE.glob('dose*.npz')):
            print(fn.name)
            results(data(fn))
    else:
        results(evaluate(int(sys.argv[1]),'dev' in sys.argv,'repeat' in sys.argv))
