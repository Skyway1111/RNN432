"""Exploratory onset and gauge-invariant factors in the winning incoming message."""
from report import *


def matrix(w,c,p):
    a,r,_ = w
    u = impulse.pulse(w)[1]
    h = forward(w,p.x[:,:9])
    dh = forward(w,p.donor[:,:9])-h
    sd = h.std(0)
    delta = np.sqrt(np.mean(dh**2,0))
    rms = np.sqrt(np.mean(u**2,0))
    scale = np.where(sd>0,sd,np.where(rms>0,rms,1.))
    b = -r[c]/a[c]
    v = u*b
    response = v.sum(1)
    # Once the positive input unit closes after a pulse, it cannot send the next delay's message.
    if a[c]>0:
        np.testing.assert_allclose(v[1:,c],-r[c,c]*(-response[:-1]).clip(0),rtol=1e-9,atol=1e-11)
    real = dh*b
    sq = (real**2).mean(0)
    winner = sq.argmax()
    comp = real.sum(1)-real[:,c]
    lag = []
    for m in (p.lag==0,p.lag>=1):
        s = np.stack([p.step[m],real[m,c],comp[m],real[m].sum(1),real[m,winner]],1)
        lag.append(s.T@s)
    return dict(weight=np.abs(b),pulse=rms,scale=scale,ratio=delta/scale,link=np.abs(b)*scale,
                align=rms/scale,pos=(b>0),rho=response,clean=(response[:-1]>0).all(),real=sq,
                lr=np.stack(lag),available=(sd>0),n=(sq.max()/max(sq.sum(),1e-30)),j=winner,
                self0=v[0,c],others0=v[0].sum()-v[0,c],own=np.sqrt(np.mean(v[1:,c]**2)))


def one(i,arr,nat):
    p = Panel(2170000+i,PANEL)
    cp = nat['Ep'][i,-1]
    z = stack([matrix(unpack(arr[i,GRID.index(t)]),cp,p) for t in AGES])
    np.testing.assert_array_equal(z['j'],nat['edge'][i,:,cp])
    return z


def first_stable(ok):
    return np.logical_and.accumulate(ok[:,::-1],1)[:,::-1]


def energy(lr,dest):
    return np.sqrt(ratio(lr[:,dest,dest],lr[:,0,0]))


def summarize(nat,z):
    e = nat['Ep'][:,-1]
    i = np.arange(len(e))
    ages = np.array(AGES)
    c = nat['cp']==e[:,None]
    j = z['j'][:,-1]
    P = nat['pred'][i[:,None],np.arange(len(AGES)),e[:,None]]
    predicted = P==j[:,None]
    actual = z['j']==j[:,None]
    pulse = z['weight']*z['pulse']
    np.testing.assert_array_equal(pulse.argmax(2),P)
    np.testing.assert_allclose(z['link']*z['align'],pulse)
    np.testing.assert_allclose((z['link']*z['ratio'])**2,z['real'])
    A = first_stable(c)
    B = first_stable(predicted)
    D = first_stable(actual)
    print('\nFixed terminal positive increment receiver E+. Exploratory chronology, age equals update')
    print('age c+Stable jForecastStable jMeasuredStable fActual sdLink uOnly rawR eventualR-times-u earlyR-times-finalU earlyLink-times-finalAlign finalLink-times-earlyAlign finalLink-times-earlyMeas earlyLink-times-finalMeas')
    def match(v):
        return (v.argmax(1)==j).mean()
    for m,t in enumerate(ages):
        def swap(k,l):
            return match(z[k][:,m]*z[l][:,-1])
        print(t,fmt(A[:,m].mean(),B[:,m].mean(),D[:,m].mean(),actual[:,m].mean(),match(z['link'][:,m]),
                    match(z['pulse'][:,m]),match(z['weight'][:,m]),swap('pulse','weight'),swap('weight','pulse'),
                    swap('link','align'),swap('align','link'),swap('ratio','link'),swap('link','ratio')))
    print('first grid age with sustained assignment, right-censored after final age')
    for name,q in [('pulse c+',A),('pulse J',B),('observed J',D)]:
        start = np.r_[ages,np.inf][np.where(q.any(1),q.argmax(1),len(ages))]
        print(name,'none',(~q.any(1)).sum(),'quartiles',np.quantile(start,[.25,.5,.75],method="higher"))
    show('early c+ minus largest a',mean(c[:,0]*1-(nat['a'][:,0].argmax(1)==e)))
    show('at 8192 c+ minus largest a',mean(c[:,1]*1-(nat['a'][:,1].argmax(1)==e)))
    print('E+ sign at prediction age may differ. Subsequent identity computed at fixed E+ index.')
    print('age sign+ clean pulse, median full max-error, mean self now, mean others now, delayed self RMS, leading energy share, inactive sender scales')
    for m,t in enumerate(ages):
        cpos = nat['a'][i,m,e]>0
        print(t,fmt(cpos.mean(),z['clean'][:,m].mean(),np.median(np.sqrt(((z['rho'][:,m]-1)**2).mean(1))),
                    z['self0'][:,m].mean(),z['others0'][:,m].mean(),np.sqrt((z['own'][:,m]**2).mean()),
                    z['n'][:,m].mean(),(~z['available'][:,m]).sum()))
    print('For E+ held, terminal sender is self',sum(j==e),'positive threshold coefficient',z['pos'][i,-1,j].sum())
    print('For E+ held, normalized actual RMS immediate/delayed [self, others, all, top]')
    for mask in [np.ones(len(e),bool),nat['eplus'][:,-1],~nat['eplus'][:,-1]]:
        print('n',mask.sum())
        for m,t in enumerate(ages):
            lr = z['lr'][mask,m].sum(0)
            val = (np.diagonal(lr,axis1=1,axis2=2)[:,1:]/lr[:,0,0,None])**.5
            print(t,fmt(*val.ravel()))
    L = z['lr'][:,-1]
    show('terminal self/others RMS immediate',energy(L[:,0],1)/energy(L[:,0],2))
    show('terminal others/self RMS delayed',energy(L[:,1],2)/energy(L[:,1],1))
    print('positive c+ pulse SD split by measured terminal E sign')
    q = nat['gamma'][i[:,None],np.arange(len(ages)),nat['cp']]
    t = nat['gamma'][i[:,None],np.arange(len(ages)),nat['c']]
    for mask in [nat['eplus'][:,-1],~nat['eplus'][:,-1]]:
        for k in [q,t]:
            sd = k[mask].std(2)
            print('n',mask.sum(),'positive' if k is q else 'either sign','means',fmt(*sd.mean(0)),'medians',fmt(*np.median(sd,axis=0)))
            show('terminal minus 65536',mean(sd[:,-1]-sd[:,list(AGES).index(STOP)]))


if __name__=='__main__':
    nat = data(HERE/'natural.npz')
    if 'report' in sys.argv:
        z = data(HERE/'growth.npz')
    else:
        w = native_array()
        n = 4 if 'smoke' in sys.argv else COUNT
        rows = [one(i,w,nat) for i in range(n)]
        if n<COUNT:
            print('computed',n,'checked across ages')
            sys.exit()
        z = stack(rows)
        save('growth',rows)
    summarize(nat,z)
