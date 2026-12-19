"""Independent starts. A common panel only within one start and its forks."""
from scipy.special import ndtr
from experiments.gate_memory import reflect, perturb
from spec import *


def gaussian(seed,n):
    return np.random.default_rng(seed).normal(size=(n,10))


def forward(w,x,h=None):
    a,r,_ = w
    if h is None:
        h = np.zeros((len(x),len(a)))
    for v in x.T:
        h = (h@r.T+v[:,None]*a).clip(0)
    return h


def choices(base,actual,guess,y,truth=None):
    """Exact changed destination, false positives, mistakes and newly induced errors."""
    if truth is None:
        truth = y
    change = actual!=base
    new = guess!=base
    target = change & (actual!=truth)
    hit = change & (actual==guess)
    wrong = change & (guess!=truth)
    return np.array([change.sum(),new.sum(),hit.sum(),target.sum(),(target&hit).sum(),
                     (target&(base==y)).sum(),(target&hit&(base==y)).sum(),(target&(base!=y)).sum(),
                     (target&hit&(base!=y)).sum(),(actual==guess).sum(),len(y),(guess==truth).sum(),
                     (actual==truth).sum(),wrong.sum(),(new & (guess!=truth)).sum()])


def selected(gam,a):
    err = np.sqrt(((gam-1)**2).mean(1))
    c = err.argmin()
    cp = np.where(a>0,err,np.inf).argmin() if (a>0).any() else c
    return c,cp


def strongest(w,u):
    return (w.Wh**2*(u*u).mean(0)).argmax(1)


class Panel:
    def __init__(self,seed,n):
        self.x = x = gaussian(seed,n)
        self.y = x.argsort(1)[:,-2]
        self.lead = m = impulse.leaders(x)
        self.maximum = m.second+m.gap
        self.donor,self.lag,self.step = reflect(x)
        self.tru = self.donor.argsort(1)[:,-2]


def markers(w,p,ids,full=False):
    """Actual E, E+, J for every receiver. Frozen physical site c does not follow reassignments."""
    a,r,o = w
    c,j,k,other = ids
    h,pr = field.states(w,p.x)
    prev = h[:-1]
    tau = prev @ (-r.T/a)
    inc = (p.x.T-p.maximum).clip(0)
    mse = ((tau-p.maximum[:,:,None])**2).mean((0,1))
    err = ((h[1:]/a-inc[:,:,None])**2).mean((0,1))
    e = mse.argmin()
    ep = np.where(a>0,err,np.inf).argmin() if (a>0).any() else -1
    gam,u = impulse.pulse(w)
    cz,cp = selected(gam,a)
    f = strongest(w,u)
    h9 = prev[-1]
    dh = forward(w,p.donor[:,:9])-h9
    sd = h9.std(0)
    power = (dh**2).mean(0)*r**2
    top = power.argmax(1)
    ordered = np.sort(power,axis=1)
    gap = (ordered[:,-1]-ordered[:,-2])/np.maximum(ordered[:,-1],1e-80)
    base = pr.argmax(1)
    z = h[-1]@o.T
    assert np.array_equal(z.argmax(1),base)
    x = p.x
    true = p.y
    b = -r[c]/a[c]
    raw = dh*b
    move = raw.sum(1)
    fx = -r[c]*u/a[c]
    d = dict(E=e,Ep=ep,c=cz,cp=cp,edge=top,pred=f,power_gap=gap,
             a=a,veto=a*(o[:-1].mean(0)-o[-1]),diag=-r.diagonal(),sd=sd,
             gamma=gam,model_acc=np.mean(base==true),model_nll=-np.log(np.maximum(pr[np.arange(len(x)),true],1e-300)).mean(),
             gate_rmse=np.sqrt(mse),inc_rmse=np.sqrt(err),gate_cdf=np.mean(np.abs(ndtr(tau[:,:,c])-ndtr(p.maximum))),
             sign=a[c]>0,open=(h[-1,:,c]>0).mean(),orient=(a[cz]>0),eplus=a[e]>0,
             base=base.astype('i1'),true=true.astype('i1'))
    parts = [move,raw[:,c],raw[:,j],raw[:,k],move-raw[:,c],move-raw[:,j],move-raw[:,k],move-raw[:,c]-raw[:,j]-raw[:,k]]
    masks = (p.lag==0,p.lag>=1)
    d['rms'] = np.array([[np.sqrt(np.mean(v[q]**2)) for v in parts] for q in masks])
    d['phi'] = np.array([np.mean((fx[:,src])**2) for src in (j,k,c)])
    d['move'] = np.array([np.mean(move[q]*p.step[q])/np.mean(p.step[q]**2) for q in masks])
    d['direct'] = np.array([np.sum(perturb(w,c,x[:,-1],z,tau[-1,:,c],v)!=base) for v in parts[:4]])
    d['truth'] = np.array([np.sum((p.lag==l)&(base==true)) for l in range(9)])
    d['lagN'] = np.bincount(p.lag,minlength=9)
    if full:
        d.update(tau=tau[:,:,c],message=prev[:,:,j]*b[j],z=z,
                 h=h[-1,:,c],sender=h9[:,j],w=w)
    return d


def binary(w,c,ratio=1.):
    """Threshold if the maximum is 1 and the smaller value is ratio, in their true slots."""
    m = np.zeros((9,9,9))
    i,j = np.indices((9,9))
    m[i,j,8-i] = 1
    m[i,j,8-j] += ratio
    return (forward(w,m.reshape(-1,9))@(-w.Wh[c]/w.Wi[c])).reshape(9,9)


def coefficients(w,c,x):
    h,_ = field.states(w,x)
    m = impulse.leaders(x)
    t = h[:-1]@(-w.Wh[c]/w.Wi[c])
    design = np.stack([m.second,m.gap],-1)
    return np.stack([np.linalg.lstsq(design[q],t[q],rcond=None)[0] for q in (m.lag==l for l in range(9))])


def rivals(g,r):
    """Constrained lag laws fitted to the isolated pulse only."""
    lag = np.arange(9)
    even = np.array([g[::2].mean(),g[1::2].mean()])[lag%2]
    grid = np.linspace(-2,2,801)[:,None]**lag
    pred = (grid@g/(grid*grid).sum(1))[:,None]*grid
    power = pred[((pred-g)**2).sum(1).argmin()]
    def wave(angle):
        v = np.stack((np.ones(9),np.cos(lag*angle),np.sin(lag*angle)),1)
        return v@np.linalg.lstsq(v,g,rcond=None)[0]
    fourier = np.fft.rfft(g)
    k = 1+abs(fourier[1:]).argmax()
    z = np.linalg.eigvals(r)
    pair = np.where(z.imag>1e-8,abs(z),0)
    phase = np.angle(z[pair.argmax()]) if pair.max()>0 else np.pi
    return dict(pulse=g,maximum=np.ones(9),flat=np.full(9,g.mean()),shift=np.roll(g,1),
                parity=even,power=power,wave=wave(k*2*np.pi/9),eigen=wave(phase))


def approximations(w,c,m,g,fit):
    s,d,i,j = m
    t = {k:m.threshold(v) for k,v in rivals(g,w.Wh).items()}
    # With only one positive leader, the unused lag can exceed eight.
    j = np.minimum(j,8)
    eq = binary(w,c)[i,j]
    mid = binary(w,c,.5)[i,j]
    t['binary'] = eq*s+g[i]*d
    t['mid'] = g[i]*(d-s).clip(0)+2*mid*np.minimum(s,d)+eq*(s-d).clip(0)
    t['two'] = impulse.two_inputs(w,m,c)
    t['fit'] = fit[i,0]*s+fit[i,1]*d
    return t


def intervention(w,p,cal,trace=False):
    a,r,o = w
    gamma,u = impulse.pulse(w)
    c,cp = selected(gamma,a)
    j = strongest(w,u)[c]
    m = p.lead
    x = p.x
    h,_ = field.states(w,x)
    scale = -r[c]/a[c]
    t = h[:-1]@scale
    z = h[-1]@o.T
    y = p.y
    base = z.argmax(1)
    fit = coefficients(w,c,cal)
    lev = approximations(w,c,m,gamma[c],fit)
    out = dict(c=c,j=j,sign=a[c]>0)
    paths = {}
    for name,v in lev.items():
        guess = impulse.replace(w,x,[c],v[...,None]).argmax(1)
        paths[name] = guess
        out['sub/'+name] = np.r_[len(x),(base==y).sum(),(guess==y).sum(),(guess==base).sum(),
                                  (base!=y).sum(),((guess==base)&(base!=y)).sum(),
                                  np.sum((t[-1]-v[-1])**2),np.sum((t-v)**2)]
    v = p.donor
    h2 = forward(w,v[:,:9])
    future = (forward(w,v[:,9:],h2)@o.T).argmax(1)
    raw = (h2-h[-2])*scale
    gain = u*scale
    out['rank'] = (raw**2).mean(0)
    out['rank_guess'] = (gain**2).mean(0)
    out['alternatives'] = [np.abs(r[c]).argmax(),np.abs(r[c]*a).argmax(),
                            (np.abs(r[c])*h[-2].std(0)).argmax(),(np.abs(r[c])*u.mean(0)).argmax(),c]
    out['true'] = raw.var(0)
    out['lag'] = np.array([np.bincount(p.lag,weights=q,minlength=9) for q in
                           [raw[:,j]**2,raw[:,c]**2,(raw.sum(1)-raw[:,c])**2,raw.sum(1)**2,p.step**2]])
    other = forward(w,onlytwo(v[:,:9]))
    old = forward(w,onlytwo(x[:,:9]))
    pair = (other-old)*scale
    def change(delta,level=t[-1]):
        return perturb(w,c,x[:,-1],z,level,delta)
    moved = np.empty((len(x),16),dtype='i1')
    for src in range(16):
        moved[:,src] = change(raw[:,src])
    out['causes'] = (moved!=base[:,None]).sum(0)
    out['wrong'] = ((moved!=base[:,None]) & (moved!=y[:,None])).sum(0)
    for tag,delta,g,duo in [('row',raw.sum(1),gamma[c],pair.sum(1)),('edge',raw[:,j],gain[:,j],pair[:,j])]:
        actual = change(delta)
        guesses = {k:f[p.lag]*p.step for k,f in rivals(g,r).items()}
        guesses['two'] = duo
        if tag=='row':
            guesses['fit'] = fit[p.lag,1]*p.step
            guesses['blind'] = guesses['pulse']
        for name,q in guesses.items():
            guess = change(q,lev['pulse'][-1] if name=='blind' else t[-1])
            out[tag+'/'+name] = np.r_[choices(base,actual,guess,y),delta@delta,(delta-q)@(delta-q)]
            if name=='pulse':
                out[tag+'/reachable'] = choices(base,future,guess,y,p.tru)
            if trace:
                paths[tag+'/'+name] = guess
        paths[tag+'/actual'] = actual
    out['base'] = np.array([len(x),(base==y).sum(),(future==p.tru).sum(),(future!=base).sum()])
    if trace:
        paths.update(base=base,future=future)
        return out,paths
    return out


def onlytwo(x,n=2):
    j = np.argsort(x,axis=1)[:,-n:]
    z = np.zeros_like(x)
    np.put_along_axis(z,j,np.take_along_axis(x,j,axis=1).clip(0),axis=1)
    return z
