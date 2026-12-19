"""Locked paired-start analyses. Use the same row index for every arm and observation."""
from causal import *
from risk import *

DRAWS, BOOT = 20000, 1898000
DNAME = ('answers','wrong','same','S','Y','M','O','dual')


def ix(a):
    return [i for i,k in enumerate(KEYS) if k[0]==a]


def dmetrics(a,b,y):
    rows = []
    for arm in REPEAT[1:]:
        j = ix(arm)
        u,v = a['win'][:,j],b['win'][:,j]
        same = .5*(quartet(u,u,True)+quartet(v,v,True))
        parts = [quartet(u,v,True),quartet(u,v,True,y),same,
                 quartet(a['spec'][:,j,-1],b['spec'][:,j])]
        rows.append(np.concatenate([p.reshape(len(u),-1,2) for p in parts],1))
    return np.stack(rows,1)


@cache
def boot_weights(n):
    rng = np.random.default_rng(BOOT)
    index = rng.integers(n,size=(DRAWS,n),dtype=np.int32)
    a = np.zeros((DRAWS,n))
    np.add.at(a,(np.arange(DRAWS)[:,None],index),1./n)
    return a


class Table:
    def __init__(self):
        self.records = []

    def __call__(self,k,v,limit=None):
        x = np.asarray(v,dtype=float)
        assert x.ndim==1 and np.isfinite(x).all(),k
        memo = x.mean(),boot_weights(len(x))@x
        self.record(k,memo,limit)

    def ratio(self,k,v,w,limit=None):
        m = boot_weights(len(v))
        assert w.sum()>0 and np.isfinite(v).all() and np.isfinite(w).all()
        self.record(k,(v.sum()/w.sum(),(m@v)/(m@w)),limit)

    def record(self,k,row,limit):
        v,draws = row
        assert np.isfinite(draws).all(),k
        a,b = np.quantile(draws,[.025,.975])
        rule,passed = '',None
        if limit is not None:
            if isinstance(limit,tuple):
                lo,hi = limit
                passed = lo<a and b<hi
                rule = '('+str(lo)+','+str(hi)+')'
            else:
                passed = a>limit
                rule = '>'+str(limit)
        self.records.append((k,v,a,b,rule,passed))
        print(k,rule,f'{v:.6f} [{a:.6f},{b:.6f}]',('PASS' if passed else 'MISS') if rule else '')


def peak(z):
    hi = z==z.max(-1,keepdims=True)
    return hi/hi.sum(-1,keepdims=True)


def j(z,a):
    return jstat(z[:,ix(a)])


def imprint(out,cut,mid,late,q,leader,delta):
    c,t,s = cut['spec'][:,:,1,0],mid['spec'][:,:,-1,0],late['spec'][:,:,-1,0]
    e = ix('E')
    out('P1 cut S',j(c,'E'),.42)
    out('P1 cut peak',peak(c[:,e])[:,np.arange(4),[0,0,3,3]].mean(1),.90)
    out('P1 late S upper',-j(s,'E'),-.12)
    out('P1 drop',j(c,'E')-j(s,'E'),.30)
    now = peak(s[:,e])
    then = peak(late['spec'][:,e,-2,0])
    out('P1 peak change excess',((then-peak(c[:,e]))*now).sum(-1).mean(1),.10)
    out('P1 cut W',j(c,'W'),.018)
    out('P1 late S lower',j(s,'E'),.015)
    out('P1 rebound vs 8192',j(s,'E')-j(t,'E'),.008)
    z = late['spec'][:,:,-1]
    o,m = z[:,:,3],z[:,:,2]
    ang = late['ang'][:,e,-1,3]
    out('P1 late head',j(o,'E'),.050)
    out('P1 late max',j(m,'E'),.035)
    out('P1 angle',ang[:,2:].mean(1)-ang[:,:2].mean(1),9.)
    out('P1 R-only S',j(s,'R'),.005)
    out('P1 R-only head',j(o,'R'),.018)
    qp = q['power'][:,:,0]
    out('P1 late answers E',j(qp,'E'),.025)
    out('P1 late answers R',j(qp,'R'),.012)
    out('P1 late answers G',j(qp,'G'),0)
    out('P1 late answers R-O',j(qp,'R')-j(qp,'O'),.005)
    out('P1 late answers R-I',j(qp,'R')-j(qp,'I'),.005)
    out('P1 late answers E-P',j(qp,'E')-j(qp,'P'),.022)
    out('P1 late answers P',j(qp,'P'),(-.020,.020))
    out('P1 late answers W',j(qp,'W'),(-.025,.025))
    out('P1 clipped E',j(q['power'][:,:,1],'E'),.020)
    out('P1 E wrong-noise',j(q['power'][:,:,4],'E'),.015)
    err = late['freq'][:,:,-1]
    out('P1 wrong lag E',j(err,'E'),.017)
    out('P1 wrong lag R',j(err,'R'),.006)
    y = leader@BASIS.T/28
    out('P1 lose six E',-j(y[:,:,0],'E'),.008)
    out('P1 lose six R',-j(y[:,:,0],'R'),.003)
    out('P1 lose max vs second E',j(y[:,:,4]-y[:,:,3],'E'),.003)
    for a,d in (('E',.012),('W',.018),('R',.012)):
        h = REPEAT[1:].index(a)
        out('P1 D '+a,delta[:,h,0,0],d)
        out('P1 D wrong '+a,delta[:,h,1,0],d*.45)
    for a,lim in (('E',0),('W',(-.0025,.0025)),('P',(-.0025,.0025))):
        h = REPEAT[1:].index(a)
        out('P1 D extra '+a,delta[:,h,0,0]-delta[:,h,0,1],lim)


def distribution(out,late,q,pred,target,predrisk):
    s = late['spec'][:,:,-1]
    y = np.stack([s[:,:,0],s[:,:,3],q['power'][:,:,0],s[:,:,2]],2)
    err = {k:np.square(z-y).mean((1,3)) for k,z in pred.items()}
    v = err['winner']
    b = err['mean']
    for i,lim in enumerate([.79,.78,.80]):
        out.ratio('P2 ratio '+TARGETS[i],-v[:,i],b[:,i],-lim)
    for k,lim in [('teacher',.12),('exchange',.20),('single.raw',.15),('single.gated',.15),('Rphase',.15),('Gphase',.15),('Ophase',.06),
                  ('single.O',.03),('single.M8',.02),('single.Q',.02),('single.L',.02),('runnerQ',.025)]:
        out.ratio('P2 Q gain '+k,err[k][:,2]-v[:,2],b[:,2],lim)
    clipped = {k:w[:,0,2] for k,w in pred.items()}
    ny = y[:,0,2]
    out.ratio('P2 Q ratio N',-np.square(clipped['winner']-ny).sum(-1),
              np.square(clipped['mean']-ny).sum(-1),-.86)
    for a,lim in (('E',.65),('R',.78)):
        z,t = j(pred['winner'][:,:,2],a),j(y[:,:,2],a)
        out.ratio('P2 paired Q ratio '+a,-(z-t)**2,t*t,-lim)
        out('P2 paired signs '+a,.5+.5*np.sign(z)*np.sign(t),.67)
    for k,lim in [('wrong',.79),('old',.91),('six',.915),('margin',.77)]:
        loss = np.square(predrisk[k]-target[k][:,:,None]).mean((1,3))
        full,base,now = [loss[:,METHOD.index(h)] for h in ('all','mean','now')]
        out.ratio('P2 risk '+k,-full,base,-lim)
        out.ratio('P2 gain vs now '+k,now-full,base,.010 if k=='wrong' else .04)


def decisions(out,q):
    errs = q['mse'].mean(1)
    b = q['blind'].sum(1)
    v = q['local'].sum(1)
    sm,pair,one,avg,ind = range(5)
    out('P3 smooth cosine',errs[:,sm,1],.955)
    out('P3 smooth relative',-errs[:,sm,2],-.27)
    out('P3 pair spectrum loss',-errs[:,pair,0],-.0045)
    out('P3 pair spectrum vs avg',errs[:,avg,0]-errs[:,pair,0],.010)
    den = b[:,0,0]
    for idx,scale,limit,k in [(1,1,.91,'sign'),(2,2,.30,'destination'),(3,1,.075,'both')]:
        out.ratio('P3 blind '+k,b[:,0,idx],scale*den,limit)
    out.ratio('P3 blind wrong',b[:,0,5],b[:,0,4],.32)
    out.ratio('P3 earlier blind',b[:,6,2],2*den,.19)
    for i,d in [(3,.004),(7,.04),(8,.10),(9,.16)]:
        out.ratio('P3 destination gain '+MODELS[i],b[:,0,2]-b[:,i,2],2*den,d)
    out.ratio('P3 local F1',2*v[:,0,3],v[:,0,1]+v[:,0,2],.84)
    out.ratio('P3 local recall wrong',v[:,0,4],v[:,0,6],.82)
    m = boot_weights(len(v))
    def f1(i):
        hit = v[:,i,3]*2
        total = v[:,i,1]+v[:,i,2]
        return hit.sum()/total.sum(),(m@hit)/(m@total)
    for i,d in [(1,.16),(4,.24)]:
        out.record('P3 local F1 gain '+LOCAL[i],tuple(x-y for x,y in zip(f1(0),f1(i))),d)


def load_scored(dev,n):
    cut = concat(dev,n,'scorecut')
    mid = concat(dev,n,'scoreA1')
    late = concat(dev,n,'scoreA2')
    q = concat(dev,n,'causal')
    lead = concat(dev,n,'leaders')['score']
    small = 16 if dev else n
    repeat = concat(dev,small,'scoreB2')
    delta = dmetrics({k:v[:small] for k,v in late.items()},repeat,evaluation(dev)[2])
    return cut,mid,late,q,lead,delta


def primary(dev):
    n = DEVN if dev else N
    cut,mid,late,q,lead,delta = load_scored(dev,n)
    if dev:
        pred = freeze(dev,n)
        pred_risk = forecast_risk(dev,n,pred)
    else:
        with np.load(WORK/'frozen.npz') as z:
            pred = dict(z)
        with np.load(WORK/'risk.npz') as z:
            pred_risk = dict(z)
    out = Table()
    imprint(out,cut,mid,late,q,lead,delta)
    distribution(out,late,q,pred,truth(dev,n),pred_risk)
    decisions(out,q)
    print('strict pointwise bounds',sum(int(v[-1]) for v in out.records),'of',len(out.records))


if __name__=='__main__':
    assert sys.argv[1] in ('dev','held')
    primary(sys.argv[1]=='dev')
