"""Frequency-independent prefix noise. Calibrators never see perturbed states."""
from landmark import *
from study import *

MODELS = ('smooth','pair','one','avg','ind','head','early','rank2','single','shuffle')
LOCAL = ('jac','avg','ind','head','rank2','single','sham')
SHARES = ('Q','clip','first','second','wrong','clean','early')
BOTH = ('n','signed','one','joint','nwrong','wrong','nold','old','ncleanwrong','cw')
RESP = ('change','broken','fixed','rewrong','pairgap','clipchange','clipgap','below','ties')
FIT = ('exact','change','guess','hit','wrong','rightwrong','nwrong','joint','kept','same')


def noise(dev):
    base = 1899966 if dev else 1894002
    return np.concatenate([np.random.default_rng(base+i).normal(size=(PANEL,16)) for i in range(2)])


def norm(v):
    return max(np.linalg.norm(v),1e-20)


def counters(guess,c,t,y):
    diff,call = t!=c,guess!=c
    exact = t==guess
    changed = diff&exact
    wrong = t!=y
    same = ~diff
    return np.array([exact.sum(),diff.sum(),call.sum(),changed.sum(),(changed&wrong).sum(),
                     (changed&wrong&(c==y)).sum(),(diff&wrong).sum(),
                     (exact.all(0)&(t[0]!=t[1])).sum(),(same&exact).sum(),same.sum()])


def orient(q,eta,u,v,y,c):
    z = eta@q.T
    i = np.arange(len(z))
    diff = z[i,u]-z[i,v]
    hi,lo = z==z.max(1,keepdims=True),z==z.min(1,keepdims=True)
    a,b = hi[i,u]/hi.sum(1),lo[i,v]/lo.sum(1)
    wrong = (u!=y).sum()+(v!=y).sum()
    old = (u<8)&(v<8)
    return np.array([len(z),(diff>0).sum()+.5*(diff==0).sum(),a.sum()+b.sum(),(a*b).sum(),
                     wrong,(a*(u!=y)).sum()+(b*(v!=y)).sum(),old.sum(),(old&(diff>0)).sum(),
                     (c!=y).sum(),((a+b)*(c!=y)).sum()])


def response(v,cal,panel,eta,early,sham,full=True):
    x,_,y,_ = panel
    a,r,o = weights(v.astype(float))
    raw = o
    o = center(o)
    h = prefix(x,a,r)
    m,z,p = suffix(h,x,a,r,o)
    c = (z@raw.T).argmax(1)
    hc = prefix(cal,a,r)
    sd,_ = scales(hc)
    dh = eta*sd*EPS
    t = perturbed(h,x,a,r,o,dh)
    Q = susceptibility(t,eta)
    diff = t!=c
    wrong = c!=y
    gap = t[0]!=t[1]
    wc = (t!=y)
    res = dict(q=Q,spec=spectrum(Q),choice=np.stack([diff.mean(),gap.mean(),wc.mean()]))
    if not full:
        return res
    tc = perturbed(h,x,a,r,o,dh,True)
    f = susceptibility(tc,eta)
    first,second = [susceptibility(t[:,i:i+PANEL],eta[i:i+PANEL]) for i in (0,PANEL)]
    F = susceptibility(t[:,wrong],eta[wrong]) if wrong.any() else np.zeros_like(Q)
    M,Z,P = suffix(hc,cal,a,r,o)
    sd10,_ = scales(Z)
    L,B = gates(o,r,sd,M>0,Z>0)
    A = boundary(P,r,o,sd,M>0,Z>0,EPS)
    tau = max(norm(L)*EPS*np.sqrt(6/10)/np.pi,.05)
    sm = soft(P,r,o,sd,M>0,Z>0,EPS,tau)
    one = soft(P,r,o,sd,M>0,Z>0,EPS,1.)
    O = o*sd10
    plane = rank2(sm)
    Fk = fproj(spectrum(sm).argmax()+1)
    u,w = t[:,gap]
    op = [sm,A,one,L,B,O,early,plane@sm,Fk@sm,sm@sham]
    mse,blind = [],[]
    for mat in op:
        mse.append([((spectrum(mat)-spectrum(Q))**2).sum(),(mat*Q).sum()/(norm(mat)*norm(Q)),
                    norm(mat-Q)/norm(Q),((spectrum(mat)-spectrum(f))**2).sum()])
        blind.append(orient(mat,eta[gap],u,w,y[gap],c[gap]))
    jac = linear(dh,r,o,m>0,z>0)
    guesses = [jac,eta@L.T,eta@B.T,eta@O.T,jac@plane,jac@Fk,linear((eta@sham.T)*sd*EPS,r,o,m>0,z>0)]
    stats = [counters(paired(p,q*(norm(jac)/norm(q))),c,t,y) for q in guesses]
    amt = np.array([diff.mean(),(wc&~wrong).mean(),(~wc&wrong).mean(),(wc&wrong&diff).mean(),
                    gap.mean(),(tc!=c).mean(),(tc[0]!=tc[1]).mean(),
                    .5*((h+dh<0).mean()+(h-dh<0).mean()),((p==p.max(1,keepdims=True)).sum(1)>1).mean()])
    res.update(power=np.stack([spectrum(j) for j in (Q,f,first,second,F,sm,early)]),
               pred=sm,mse=np.stack(mse),blind=np.stack(blind),local=np.stack(stats),effects=amt,
               angle=theta(center(Q[:8])),magnitude=norm(Q))
    assert sum(amt[1:4])==amt[0]
    return res


def stack_rows(rows):
    return {k:np.asarray([[v[k] for v in row] for row in rows]) for k in rows[0][0]}


def measure(dev,start,stop,branch):
    st = process_time()
    p = evaluation(dev)
    eta = noise(dev)
    cal = stimulus(1899971 if dev else CALIBRATION)[0]
    for i in range(start,stop,BLOCK):
        w = arrays(dev,i,branch+'2')['w'][:,:,-1]
        early = arrays(dev,i,'land')['q']
        rows = []
        for j,model in enumerate(w):
            rng = np.random.default_rng((1899700 if dev else 1894200)+i+j)
            sham = np.eye(16)[rng.permutation(16)]*rng.choice([-1.,1.],size=16)
            rows.append([response(v,cal,p,eta,early[j,k],sham,branch=='A') for k,v in enumerate(model)])
        data = stack_rows(rows)
        write(path(dev,i,'causal' if branch=='A' else 'causalB'),**data)
        print('through',i+8,'seconds',process_time()-st)


def demo(n):
    data = concat(True,n,'causal')
    for a in FULL:
        ix = [i for i,k in enumerate(KEYS) if k.startswith(a)]
        print(a,'effects',data['effects'][:,ix].mean((0,1)).round(4))
        if len(ix)>1:
            v = jstat(data['power'][:,ix])
            print(' J',v.mean(0).round(5),'SE',(v.std(0)/len(v)**.5).round(5))
    for j,k in enumerate(MODELS):
        r = data['blind'][:,:,j].sum((0,1))
        q = np.array([r[1]/r[0],r[2]/(2*r[0]),r[3]/r[0],r[5]/r[4],r[7]/r[6],r[9]/(2*r[8])])
        print('blind',k,data['mse'][:,:,j].mean((0,1)).round(5),q.round(5))
    for j,k in enumerate(LOCAL):
        s = data['local'][:,:,j].sum((0,1))
        r = np.array([s[3]/s[1],s[3]/s[2],2*s[3]/(s[1]+s[2]),s[4]/s[6],s[7]/data['blind'][:,:,0,0].sum(),s[8]/s[9]])
        print('local',k,r.round(5))


if __name__=='__main__':
    if sys.argv[1]=='demo':
        demo(int(sys.argv[2]))
    else:
        _,mode,i,j,branch = sys.argv
        assert mode in ('dev','held') and branch in ('A','B')
        measure(mode=='dev',int(i),int(j),branch)
