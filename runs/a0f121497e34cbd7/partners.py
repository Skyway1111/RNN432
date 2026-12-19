"""Context-dependent cancellation inside one unmodified learner, including actual errors."""
from report import *
from filter import context

SLOTS = np.array([(a,b) for a in range(9) for b in range(9) if a!=b])
FREE = np.array([[j for j in range(9) if j not in pair] for pair in SLOTS])


def index(a,b):
    return 8*a+b-(b>a)


def artificial(w,c):
    unit = np.eye(9)
    a,b = SLOTS.T
    np.testing.assert_array_equal(index(a,b),np.arange(len(SLOTS)))
    pair = unit[a]+.5*unit[b]
    h = forward(w,pair)
    def displacement(sign):
        x = pair[:,None]+sign*.5*unit[FREE]
        q = forward(w,x.reshape(-1,9)).reshape(len(pair),7,16)
        return (q-h[:,None])*w.Wh[c]
    def gram(d):
        return d.swapaxes(-2,-1)@d
    def bank(x):
        return gram(forward(w,x)*w.Wh[c])
    pos,neg = gram(displacement(1)),gram(displacement(-1))
    return dict(pulse=bank(unit),negative=bank(-unit),positiveOnly=pos,negativeOnly=neg,
                pooled=(pos+neg).sum(0),both=pos+neg)


def contacts(G,s,count=1):
    G = np.broadcast_to(G,(72,16,16))
    d = G.diagonal(axis1=1,axis2=2)
    used = np.zeros_like(d,dtype=bool)
    used[:,s] = True
    a = np.zeros_like(d)
    a[:,s] = 1
    result = []
    i = np.arange(len(G))
    for k in range(count):
        proj = np.einsum('ij,ijk->ik',a,G)
        alpha = np.divide(-proj,d,out=np.zeros_like(d),where=d>0).clip(0,1)
        gain = -alpha*(2*proj+alpha*d)
        gain[used] = -np.inf
        b = gain.argmax(1)
        used[i,b] = True
        a[i,b] = alpha[i,b]
        result.append((b,a[i,b]))
    return result


def actual(w,c,p,low):
    r = w.Wh[c]
    h = forward(w,p.x[:,:9])
    x = (forward(w,low)-h)*r
    a,b = (-p.x[:,:9]).argsort(1)[:,:2].T
    return x,index(a,b),h


def score(yes,bad,pred,y,shift,before):
    need = yes!=bad
    hit = pred==yes
    wrong = yes!=y
    return np.array([len(y),need.sum(),(need&hit).sum(),(~need&~hit).sum(),
                     (wrong&need).sum(),(wrong&need&hit).sum(),(wrong&~need&~hit).sum(),
                     (pred==y).sum(),(yes==y).sum(),(bad==y).sum(),shift@shift,
                     (before+shift)@(before+shift),before@before])


def trial(w,cal,test,rng):
    a,r,o = w
    gam,u = impulse.pulse(w)
    c = selected(gam,a)[0]
    s = strongest(w,u)[c]
    p,low = test
    x,slot,h = actual(w,c,*test)
    aux,lab,_ = actual(w,c,*cal)
    G = artificial(w,c)
    def grams(values,groups):
        return np.stack([v.T@v for v in (values[groups==k] for k in range(72))])
    G["calibrated"] = grams(aux,lab)
    gold,lam = contacts(grams(x,slot),s)[0]
    compared = []
    i = np.arange(len(x))
    before = x[:,s]
    choice = {}
    for name,gram in G.items():
        rows = contacts(gram,s,4 if name=='both' else 1)
        addresses,gain = rows[0]
        compared.append([np.sum((addresses==gold)&(gain>0)&(lam>0)),np.sum(lam>0),np.sum(gain>0)])
        delta = np.zeros(len(x))
        for k,(b,dose) in enumerate(rows,1):
            delta += x[i,b[slot]]*dose[slot]
            if k in (1,2,4):
                choice[name if k==1 else name+str(k)] = delta.copy()
            if name=='both' and k==1:
                first,frac = b,dose
    sign = np.sign(before)
    gain = -sign[:,None]*x
    gain[:,s] = -np.inf
    who = gain.argmax(1)
    best = np.minimum(abs(before),gain[i,who].clip(0))
    j,k = SLOTS[slot].T
    wrong_slot = index((j+1)%9,(k+1)%9)
    moved = x[i,first[wrong_slot]]*frac[wrong_slot]
    dose = choice['both']
    choice.update(whole=x[i,first[slot]],shifted=moved,
                  matched=moved*np.linalg.norm(dose)/max(np.linalg.norm(moved),1e-50),
                  random=dose*rng.choice([-1.,1.],size=len(i)),oracle=-sign*best,
                  all=x.sum(1)-before,none=np.zeros_like(before))
    np.testing.assert_allclose(np.linalg.norm(choice["random"]),np.linalg.norm(dose),atol=1e-12)
    if np.linalg.norm(moved)>1e-50:
        np.testing.assert_allclose(np.linalg.norm(choice["matched"]),np.linalg.norm(dose),atol=1e-12)
    z = h@r.T+p.x[:,-1:]*a
    state = z.clip(0)
    def act(v):
        state[:,c] = (z[:,c]+v).clip(0)
        return (state@o.T).argmax(1)
    base,bad = act(0.),act(before)
    out = {name:score(base,bad,act(before+v),p.y,v,before) for name,v in choice.items()}
    np.testing.assert_array_equal(act(x.sum(1)),act(before+choice['all']))
    assert out['none'][2]==out['none'][3]==out['oracle'][3]==0
    assert np.isfinite(np.array(list(out.values()))).all()
    return dict(out,c=c,s=s,sign=a[c]>0,b=first,alpha=frac,compared=np.array(compared),
                methods=np.array(list(G)),degenerate=(np.linalg.norm(moved)<=1e-50))


def collect(dev=False,repeat=False):
    if dev:
        w = data(CACHE/'dev.npz')['w'][:4,0,-1]
    else:
        w = native_array()[:GROUP if repeat else COUNT,-1]
    rows = []
    for i,v in enumerate(w):
        key = DEV+2126 if dev else 2176989+int(repeat)
        test = context(key,i,1024 if dev else 8192)
        cal = context(DEV+2127 if dev else 2176991,i,1024 if dev else 8192)
        rows.append(trial(unpack(v),cal,test,np.random.default_rng([key,i,2])))
        if (i+1)%32==0:
            print('through',i,'CPU',round(process_time(),2))
    if not dev:
        save('partners'+('_repeat' if repeat else ''),rows)
    return stack(rows)


def summary(z):
    n = len(z['c'])
    print('Swapping the pulse-selected edge alone on a held-leader donor. Starts',n,
          'median distinct partners per learner',np.median([len(np.unique(b)) for b in z['b']]))
    print("degenerate shifted doses",z["degenerate"].sum())
    for name,q in zip(z["methods"][0],z["compared"].sum(0)):
        print(name,"best partner hit, measurable, positive dose",*q,fmt(q[0]/q[1]))
    print('mean dose, zero, partial',z['alpha'].mean(),(z['alpha']==0).mean(),((z['alpha']>0)&(z['alpha']<1)).mean())
    print('rule raw turns, restored, harmed, disrupted errors, same errors restored, harm on errors, gross, net/disrupted, restored errors, net/disrupted errors, change in correct, residual SSE ratio')
    v = z['both']
    for key,row in z.items():
        if row.shape!=(n,13): continue
        q = row.sum(0)
        print(key,*q[1:7].astype(int),fmt(q[2]/q[1],(q[2]-q[3])/q[1],q[5]/q[4],(q[5]-q[6])/q[4],
                                  (q[7]-q[8])/q[0],q[11]/q[12]))
        assert np.array_equal(row[:,1],v[:,1])
        if key!='both':
            show('net/disrupted both minus '+key,ratio(v[:,2]-v[:,3]-row[:,2]+row[:,3],v[:,1]))
    show('j alone answer change',ratio(v[:,1],v[:,0]))
    show('both net/disrupted',ratio(v[:,2]-v[:,3],v[:,1]))
    show('both net/disrupted wrong',ratio(v[:,5]-v[:,6],v[:,4]))
    for s in (True,False):
        if (z['sign']==s).any():
            a = v[z['sign']==s].sum(0)
            print('c positive?',s,(z['sign']==s).sum(),fmt((a[2]-a[3])/a[1],a[1]/a[0]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for path in sorted(HERE.glob('partners*.npz')):
            summary(data(path))
    else:
        summary(collect('dev' in sys.argv,'repeat' in sys.argv))
