"""Within a one-pulse null space, find genuine decision changes invisible on every single positive pulse."""
from report import *

DOSE = .04
DIRECTIONS = ('max','min','random','visible','near','equal')


def unit(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True)


def pulses(w):
    v = np.eye(9)
    both = np.vstack([v[i]+ratio*v[j] for i in range(9) for j in range(9) if j!=i for ratio in (.25,.5,.75,1.)])
    return forward(w,both)


def directions(w,cal,seed):
    u = impulse.pulse(w)[1]
    C = pulses(w)
    h = forward(w,cal[:,:9])
    _,s,P = np.linalg.svd(u,full_matrices=True)
    rank = (s>s.max()*1e-13).sum()
    N = P[rank:].T
    _,ev,B = np.linalg.svd(C@N,full_matrices=False)
    high,low = N@B[0],N@B[-1]
    rng = np.random.default_rng(seed)
    trial = unit(rng.normal(size=(65,16))@N@N.T)
    orth = unit(trial[1:]-(trial[1:]@high)[:,None]*high)
    hd = np.linalg.norm(h@high)
    denom = np.linalg.norm(h@orth.T,axis=0)
    index = np.argmin(abs(denom-hd))
    scale = hd/denom[index] if denom[index]>1e-14 else 1.
    edits = np.stack([high,low,trial[0],P[0],orth[index],orth[index]*scale])
    return edits*DOSE,rank,ev,hd,denom[index]


def simulate(w,p,cal,seed,witness=False):
    patches,rank,sv,hd,dn = directions(w,cal,seed)
    a,r,o = w
    gam,u = impulse.pulse(w)
    c = selected(gam,a)[0]
    x = p.x
    h,pr = field.states(w,x)
    z = h[-1]@o.T
    base = z.argmax(1)
    y = p.y
    t = h[:-1]@(-r[c]/a[c])
    old = impulse.two_inputs(w,p.lead,c)
    hh = forward(w,onlytwo(x[:,:9]))
    cm = pulses(w)
    out = dict(rank=rank,c=c,sign=a[c]>0,svmax=sv[0],svmin=sv[-1],edits=patches,
               hd=hd,dn=dn,base=np.array([len(x),(base==y).sum()]))
    def change(g):
        return (z+((a[c]*(x[:,-1]-t[-1])+g).clip(0)-h[-1,:,c])[:,None]*o[:,c]).argmax(1)
    for i,name in enumerate(DIRECTIONS):
        v = patches[i]
        drive = h[:-1]@v
        direct = drive[-1]
        two = hh@v
        rows = {}
        for sign in (-1,1):
            newr = r.copy()
            newr[c]+=sign*v
            new = type(w)(a,newr,o)
            gamma,states = impulse.pulse(new)
            err = max(abs(gamma-gam).max(),abs(states-u).max())
            if name!='visible':
                np.testing.assert_allclose(gamma,gam,rtol=3e-10,atol=1e-9)
                np.testing.assert_allclose(states,u,rtol=3e-10,atol=1e-9)
                assert selected(gamma,a)[0]==c
                assert np.linalg.norm(u@v)<1e-9
            final = change(sign*direct)
            actual = (forward(new,x)@o.T).argmax(1)
            one = p.lead.gap*(gamma[c]-gam[c])[p.lead.lag] if name=='visible' else np.zeros_like(t)
            duo = impulse.two_inputs(new,p.lead,c)-old
            def forced(q):
                return impulse.replace(w,x,[c],(t+q)[...,None]).argmax(1)
            endGuess = change(sign*two)
            fullGuess = forced(duo)
            val = {'last':choices(base,final,endGuess,y),
                   'all':choices(base,actual,fullGuess,y),
                   'fixed':choices(base,actual,forced(-drive*sign/a[c]),y),
                   'one':choices(base,actual,forced(one) if name=='visible' else base,y),
                   'lastToAll':choices(base,actual,final,y),
                   'stats':np.r_[np.linalg.norm(v),np.linalg.norm(u@v),np.linalg.norm(cm@v),err,
                                 direct@direct,(two-direct)@(two-direct),len(x)]}
            for k,q in val.items():
                rows[k] = rows.get(k,0)+q
            if witness and name=='max' and sign==1:
                hit = (actual!=base)&(base==y)&(actual!=y)&(fullGuess==actual)
                if hit.any():
                    j = np.flatnonzero(hit)[0]
                    out['witness'] = np.r_[j,y[j],base[j],actual[j],fullGuess[j],err,x[j]]
                else:
                    out['witness'] = np.full(16,-1.)
        out.update({name+'/'+k:v for k,v in rows.items()})
    return out


def summary(z):
    print('One-pulse nullspace. Independent starts',len(z['rank']),'rank',np.unique(z['rank'],return_counts=True))
    print('calibration degenerate',np.count_nonzero(z['dn']<1e-14))
    print('name, norm min/median/max, max ||U v||, median ||C v||, max state/gamma residual, RMS last change, relative SSE pair, choice change % last/all')
    for name in DIRECTIONS:
        s = z[name+'/stats']
        a,b = z[name+'/last'],z[name+'/all']
        print(name,fmt(*np.quantile(s[:,0]/2,[0,.5,1])),f'{s[:,1].max()/2:.3g}',round(np.median(s[:,2])/2,6),
              f'{s[:,3].max()/2:.3g}',fmt(np.sqrt(s[:,4].sum()/s[:,6].sum()),s[:,5].sum()/s[:,4].sum(),
              a[:,0].sum()*100/a[:,10].sum(),b[:,0].sum()*100/b[:,10].sum()))
        for k in ('last','all','fixed','one','lastToAll'):
            q = z[name+'/'+k].sum(0)
            print(name,k,'F1 wrongRecall newRecall',fmt(2*q[2]/max(1,q[0]+q[1]),q[4]/max(1,q[3]),q[6]/max(1,q[5])),*q[:7])
    for tag in ('last','all'):
        def rate(name):
            v = z[name+'/'+tag]
            return ratio(v[:,0],v[:,10])
        show(tag+' rate changed max', rate('max'))
        show(tag+' max null two-leader F1',f1(z['max/'+tag]))
        for k in DIRECTIONS[1:]:
            show(tag+' max null changed minus '+k,rate('max')-rate(k))
    positive = np.flatnonzero(z['witness'][:,0]>=0)
    print('starts with witness',len(positive))
    if len(positive):
        j = positive[0]
        print('first witness index',j,'row y base edited twoForecast residual then input',z['witness'][j])
        print('c and delta R_c',z['c'][j],z['edits'][j,0])


def run(dev=False,repeat=False):
    if dev:
        z = data(CACHE/'dev.npz')
        models = z['w'][:4,0,-1]
    else:
        models = native_array()[:GROUP if repeat else COUNT,-1]
    rows = []
    for i,w in enumerate(models):
        key = DEV+1700+i if dev else ([2176950,i] if repeat else 2172500+i)
        calkey = DEV+1800+i if dev else 2174500+i
        dirkey = DEV+1900+i if dev else 2175500+i
        rows.append(simulate(unpack(w),Panel(key,1024 if dev else PANEL),gaussian(calkey,2048),dirkey,True))
        if (i+1)%16==0:
            print('through',i,'CPU',round(process_time(),2))
    if not dev:
        save('nullspace'+('_repeat' if repeat else ''),rows)
    summary(stack(rows))


if __name__=='__main__':
    if 'report' in sys.argv:
        summary(data(HERE/'nullspace.npz'))
        summary(data(HERE/'nullspace_repeat.npz'))
    else:
        run('dev' in sys.argv,'repeat' in sys.argv)
