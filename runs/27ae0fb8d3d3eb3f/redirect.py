"""Can 64 unlabelled current examples redirect the stale pressure?"""
import sys
from time import monotonic
from renew import Point,move
from panel import *
from second import join

METHODS = ('N','stale','J','cell','rival','weight','live','bias','ridge','ridge16','ridge256',
           'last','earlier','head','hidden')
FIELDS = ('Y','acc','H','I','L','harm','save','wrong','change','same','ymove')
SCORES = ('cell_agree','rival_agree','both_agree','weighted_both','cosine','norm')

def role(z,y):
    _,r,b,_,j = cells(z,y)
    return j,r,b

def direction(old,cell,rival,within):
    y = old.y
    i = np.arange(len(y))
    margin = np.zeros((len(y),4,10))
    weight = np.where(within[i,cell],1.,2.)*old.mass
    margin[i,cell,y[i,cell]] = weight
    margin[i,cell,rival[i,cell]] = -weight
    gd = old.votes(old.mass)[0]
    g = (margin.reshape(-1,10)-gd).T@old.h@old.P
    return g.ravel()/max(np.linalg.norm(g),1e-30)

def choices(w,a,key,check=False):
    cal = panel(key(0),NCAL,NCAL)
    fit = panel(key(1),NDOSE)
    q,y,_ = cal
    old,new = Point(w,*cal),Point(a,*cal)
    o1,o2 = split(w)[2],split(a)[2]
    z1,z2 = old.h@o1.T,new.h@o2.T
    pos1,pos2 = z1[:,:9].mean(1),z2[:,:9].mean(1)
    last = z1.copy()
    last[:,9] += (z2[:,9]-pos2)-(z1[:,9]-pos1)
    early = z2.copy()
    early[:,9] = z1[:,9]-pos1+pos2
    x = np.random.default_rng(key(3)).standard_normal((256,10))
    h = hidden(x,w)
    shift = hidden(x,a)@o2.T-h@o1.T
    def ridge(n):
        c = h[:n].T@h[:n]
        mat = np.linalg.solve(c+np.eye(16)*RIDGE*c.trace()/16,h[:n].T@shift[:n])
        return z1+old.h@mat
    pred = dict(stale=z1,J=z2,bias=z1+shift[:64].mean(0),ridge=ridge(64),
                ridge16=ridge(16),ridge256=ridge(256),last=last,earlier=early,
                head=old.h@o2.T,hidden=new.h@o1.T)
    roles = {k:role(z.reshape(-1,4,10),y) for k,z in pred.items()}
    roles['cell'] = (roles['J'][0],*roles['stale'][1:])
    roles['rival'] = (roles['stale'][0],*roles['J'][1:])
    vec = {k:direction(old,*v) for k,v in roles.items()}
    vec['weight'] = move(old.votes(new.mass),old.h,old.P)[1]
    vec['live'] = move(new.votes(new.mass),new.h,new.P)[1]
    vec['N'] = np.zeros(160)
    dose,diagnostic = crossing(w,*fit[:2],vec,['stale'])
    if check:
        di = design(w,cal,fit)
        np.testing.assert_allclose(di['delta'][2],dose['stale']*vec['stale'],atol=1e-11)
        np.testing.assert_allclose(vec['J'],move(new.votes(old.mass),old.h,old.P)[1],atol=1e-11)
    # All challenges change real output weights by the same length. Preserve FP32 deployment.
    base = np.repeat(a[None],len(METHODS),0).astype('f')
    stores = []
    for k,m in enumerate(METHODS):
        base[k,272:] += (dose['stale']*vec[m]).astype('f')
        cell,r,_ = roles.get(m,roles['J' if m=='live' else 'stale'])
        same = cell==new.cell
        match = r[np.arange(len(q)),cell]==new.other
        stores.append([same.mean(),match.mean(),(same&match).mean(),new.mass@(same&match),
                       vec[m]@vec['J'],np.linalg.norm(base[k,272:].astype(float)-a[272:])])
    return base,np.array(stores),diagnostic

def measure(base,key):
    q,y,x = panel(key,NQ,NI)
    out = base[:,272:].reshape(-1,10,16).astype(float)
    hh = hidden(np.concatenate([q.reshape(-1,10),x]),base[0].astype(float))
    order = x.argsort(1)
    label = order[:,-2]
    high,mid = order[:,-1]==9,label==9
    i = np.arange(4*NQ)
    rows = []
    hits = []
    for z in out:
        v = hh@z.T
        pred = v[4*NQ:].argmax(-1)
        tq = v[:4*NQ]
        true = tq[i,y.ravel()]
        tq[i,y.ravel()] = -np.inf
        yes = (true>tq.max(1)).reshape(-1,4).all(1)
        correct = pred==label
        if not rows:
            success,answer,ok = yes,pred,correct
        hits.append(yes)
        rows.append([yes.mean(),correct.mean(),correct[high].mean(),correct[mid].mean(),
                    correct[~(high|mid)].mean(),(success&~yes).mean(),(~success&yes).mean(),
                    ((pred!=answer)&~ok&~correct).mean(),(pred!=answer).mean(),0.,(yes!=success).mean()])
    for row,yes in zip(rows,hits):
        row[-2] = (yes==hits[METHODS.index("J")]).mean()
    return np.array(rows)

def group(j,pilot):
    tic = monotonic()
    if pilot:
        w = read(file('devstate',4,65536))['s'][:2,0]
        weights = np.stack([w,w[::-1]],axis=1)
    else:
        weights = read(file('last',j))['w']
    rows = []
    for i,(w,a) in enumerate(weights.astype(float)):
        def key(k):
            return [DEV+1400+i if pilot else START+700+j*GROUP+i,k]
        base,metrics,fit = choices(w,a,key,i<2)
        test = np.stack([measure(base,key(k)) for k in (2,4)])
        rows.append(dict(w=base[:,272:],diagnostic=metrics,fit=fit,test=test))
    if not pilot:
        store(file('redirect',j),**join(rows))
    print('redirect',j,'n',len(weights),'elapsed',monotonic()-tic)

def contrasts(x):
    def get(a,metric='Y'):
        return x[:,METHODS.index(a),FIELDS.index(metric)]
    live = get('J')-get('stale')
    ridge = get('ridge')-get('stale')
    return [
        ('J-stale',.02,live),('J-weight',.02,get('J')-get('weight')),
        ('cell-rival',.005,get('cell')-get('rival')),
        ('ridge-stale',.015,ridge),('ridge-bias',.003,get('ridge')-get('bias')),
        ('ridge recovery over .60',0,ridge-.60*live),
        ('ridge-stale iid',0,get('ridge','acc')-get('stale','acc'))]

def report(x):
    from endpoints import bounds
    names,cuts,vals = zip(*contrasts(x))
    b = np.random.default_rng(START+7903).multinomial(COUNT,np.full(COUNT,1/COUNT),size=20_000)/COUNT
    cv,interval = bounds(np.stack(vals,axis=1),b)
    print(f'Joint central 95% start bootstrap, max standardized critical {cv:.6f}')
    print('All oriented above registered bound. Start signs strictly positive / zero / negative.')
    flags = []
    for name,cut,(v,l,h),a in zip(names,cuts,interval,vals):
        flag = 'pass' if l>cut else 'opposite' if h<cut else 'unresolved'
        flags.append(flag)
        print(f'{name:27s} >{cut:.3f} {v:+.6f} [{l:+.6f},{h:+.6f}] {flag:10s} {(a>0).sum()}/{(a==0).sum()}/{(a<0).sum()}')
    print('pass,opposite,unresolved',*(flags.count(k) for k in ('pass','opposite','unresolved')))

if __name__=='__main__':
    if sys.argv[1]=='report':
        data = np.concatenate([read(file('redirect',j))['test'] for j in range(COUNT//GROUP)])
        for k in (0,1):
            report(data[:,k])
    elif sys.argv[1]=='pilot':
        group(0,True)
    else:
        for j in range(COUNT//GROUP):
            group(j,False)
