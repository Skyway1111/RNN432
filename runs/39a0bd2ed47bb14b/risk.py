"""Site, seed, and growth forecasts. Fit scaled ridge on the earlier 64 starts only."""
import sys
from scipy.optimize import linear_sum_assignment
from features import *

EPS = 1e-30
CALI = design(4096,1711000)
PANEL = np.random.default_rng(1711001).normal(size=(4096,10))
NAMES = 'a pol acc gain all q detector rec survive pressure raw speed initial f prior rate adam'.split()
MODELS = dict(clock=[],a=['a'],pol=['pol'],acc=['acc'],gain=['gain'],all=['all'],raw=['raw'],
              detector=['detector'],early=['initial'],mom=['adam'],extrap=['a','prior'],
              basic=['a','pol','acc','gain'],weight=['a','pol','all','q','prior'],
              noPressure=['a','pol','all','q','detector'],
              mechanistic=['a','pol','all','q','detector','rec','survive','pressure'])


def site(w,w0):
    a,r,o = unpack(w)
    s,v,cos = extract(w,*CALI,w0)
    j = s['j']
    # Counterfactual signs use passage through open gates only.
    unit = np.sqrt((v['q']+.025)*(v['frac']+.025))*(1+.5*np.tanh(v['r'])+.25*np.tanh(v['z']))
    ranking = np.argsort(-unit)
    ranking = ranking[ranking!=j]
    alt = np.where((a>0)&(np.arange(16)!=j),cos,-np.inf)
    j2 = alt.argmax() if np.isfinite(alt).any() else np.where(np.arange(16)!=j,cos,-np.inf).argmax()
    sites = np.r_[j,ranking[:3],j2,ranking[3:6]]
    return sites,s,v,cos


def sites_only(prefix,early):
    return np.stack([site(w,w0)[0] for w,w0 in zip(prefix,early)])


def panel_acc(w):
    o = unpack(w)[2]
    return ((run(w,PANEL)@o.T).argmax(1)==PANEL.argsort(1)[:,-2]).mean()


def vector(state,early):
    w,m,vv = state.astype(float)
    a,r,o = unpack(w)
    ix,s,v,cos = site(w,early)
    j,I = ix[0],ix[1:4]
    x,inc = CALI
    h,u,_ = fields(w,x)
    use = u[:,:,I]*h[:,:,j:j+1]
    g = use.sum(1)
    rec = (use*(inc>0)[...,None]).sum(1)
    k = 16+16*I+j
    qm,vm = m[k],vv[k]
    def descent(x):
        return (.9*qm+.1*x)/((.999*vm+.001*x*x)**.5+1e-8)
    G,D = g.mean(0),rec.mean(0)
    delta = (descent(G)-descent(G-D))*RATES[8192]
    prior = path(early)
    acc = panel_acc(w)
    q = v['q']
    norm = np.linalg.norm
    l = np.log1p
    row = [l(s['A']),s['pol'],acc,acc-panel_acc(early),l(s['q2']),l(s['all']),
           -np.log(1.-s['cos']**2+.001),l(norm(q*v['r'].clip(min=0))),
           l(norm(q*v['z'].clip(min=0))),l(norm(v['r'][I].clip(min=0))),
           l(norm((-r[:,j]).clip(min=0))),l(norm(w-early)),l(select(early).gain),
           l(s['frac']),l(norm(prior)),l(s['rate']),np.mean(qm/(np.sqrt(vm)+1e-8))]
    # Rows index receiver. Keep for signed-change and static-ranking comparisons.
    edge = np.column_stack((q,v['frac'],v['r'],v['z'],v['g'],v['risk'],v['s'],v['weight'],
                            v['pre'],cos,v['p'],v['e'],v['rate']))
    direct = np.stack([delta,D,G,descent(G)*RATES[8192],RATES[8192]*qm/(np.sqrt(vm)+1e-8)])
    return ix,np.asarray(row),edge,direct


def forecasts(prefix,early):
    items = [vector(s,e) for s,e in zip(prefix,early)]
    return {k:np.stack(v) for k,v in zip(('sites','x','edge','direct'),zip(*items))}


def fit(train,y,test,keys,lam=16.):
    cols = [NAMES.index(k) for k in keys]
    center = train[:,cols].mean(0)
    scale = train[:,cols].std(0).clip(min=1e-10)
    X,Z = [(v[:,cols]-center)/scale for v in [train,test]]
    b = np.linalg.solve(X.T@X+np.eye(len(cols))*lam, X.T@(y-y.mean(0)))
    return y.mean(0)+Z@b


def all_fits(x,y,z):
    return np.stack([fit(x,y,z,v) for v in MODELS.values()],axis=1)


def match(x,risk):
    # Minimum total squared standardized distance at the cut, no replacement.
    n = len(x)//5
    order = np.argsort(-risk,kind='stable')
    g,b = order[:n],order[n:]
    m = x[:,[NAMES.index(k) for k in ['a','all','pol','acc','gain']]]
    m = (m-m.mean(0))/m.std(0).clip(min=1.e-8)
    d = np.sum((m[g,None]-m[None,b])**2,-1)
    rows,cols = linear_sum_assignment(d)
    np.testing.assert_array_equal(rows,np.arange(n))
    return np.column_stack((g,b[cols]))


def change(w,scale,p):
    a,r,o = unpack(w)
    return np.r_[(a*scale)[p],(r*scale[:,None]/scale)[np.ix_(p,p)].ravel(),(o/scale)[:,p].ravel()]


def check():
    rng = np.random.default_rng(PILOT)
    high = previous()
    print('fixed 8192 sites and later natural top 3; archive, no holdout claims')
    for i,(v,w) in enumerate(high[:,:2]):
        sites,s,f,cos = site(w,v)
        p = rng.permutation(16)
        scale = 2.**rng.uniform(-4,4,16)
        u,t = (change(q,scale,p) for q in (w,v))
        k,a,q,d = site(u,t)
        assert (p[k]==sites).all()
        np.testing.assert_allclose([a[n] for n in ('A','all','q2','pol','cos')],
                                   [s[n] for n in ('A','all','q2','pol','cos')],atol=2e-11)
        np.testing.assert_allclose(path(u),path(w)[np.ix_(p,p)],atol=2e-11)
        for name in ('q','frac','r','z'):
            np.testing.assert_allclose(q[name],f[name][p],atol=2e-10)
        if max(old(high[i,[7,15]]))>3:
            print(813000+i,sites,round(s['cos'],4),select(high[i,7]),select(high[i,15]))
    for label,w,e in [('s2',zoo(2,8192),zoo(2,4096))]:
        print(label,'predicted at cut',site(w,e)[0])
    print('Gauge and permutation invariance passed on 64 development starts')


if __name__=='__main__':
    check()
