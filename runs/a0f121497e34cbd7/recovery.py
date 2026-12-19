"""Released contacts. Split continuous preference into standardized weight and activity terms."""
from report import *

PAIRS = {0:('N','J','K'),2:('N','zJ','zK')}


def measure(w,p,c):
    a,r,o = w
    h = forward(w,p.x[:,:9])
    d = forward(w,p.donor[:,:9])-h
    sd = h.std(0)
    rms = np.sqrt(np.mean(d*d,0))
    # Fallback for an inactive sender. A zero measured movement contributes zero.
    sd = np.where(sd>0,sd,np.where(rms>0,rms,1.))
    beta = abs(r[c]/a[c])*sd
    rep = rms/sd
    rank = (d*d).mean(0)*r[c]**2
    np.testing.assert_allclose(rank,(beta*rep*a[c])**2,rtol=1e-10,atol=1e-18)
    score = rank/max(rank.sum(),1e-80)
    pulse = impulse.pulse(w)
    ep = selected(pulse[0],a)[1]
    edge = strongest(w,pulse[1])[c]
    base = (forward(w,p.x[:,9:],h)@o.T).argmax(1)
    return dict(link=beta,rep=rep,who=score.argmax(),share=score,cp=ep,guess=edge,
                a=a[c],sd=sd,base=base,pulse=(pulse[0][c]-1).std())


def collect(group,smoke=False):
    arms = PAIRS[group]
    w = native_array()
    act = data(HERE/'active.npz')
    ages = [STOP,*RETURN]
    # Archives group GPU jobs. The zJ and zK controls are in separate files.
    series = {}
    for file in sorted(HERE.glob('late?.npz')):
        archive = data(file)
        np.testing.assert_array_equal(archive['steps'],RETURN)
        for j,name in enumerate(archive['arms']):
            assert name not in series
            series[name] = archive['w'][:,j]
    late = np.stack([series[arm] for arm in arms[1:]],axis=1)
    assert late.shape==(COUNT,2,len(RETURN),432)
    n = 4 if smoke else COUNT
    start = [act['w'][:,list(act['arms']).index(arm),-1] for arm in arms[1:]]
    rows = []
    for i in range(n):
        c = act['ids'][i,0]
        p = Panel(2170000+i,PANEL)
        times = []
        for t,age in enumerate(ages):
            v = late[i,:,t-1] if t else [u[i] for u in start]
            q = stack([measure(unpack(u),p,c) for u in (w[i,GRID.index(age)],*v)])
            a,b,d = q.pop('base')
            q['errors'] = np.array([(b!=d).sum(),(b!=p.y).sum(),(d!=p.y).sum(),
                                    ((b==d)&(b!=p.y)).sum(),(a!=p.y).sum(),(a!=b).sum(),(a!=d).sum()])
            times.append(q)
        rows.append(stack(times))
        if (i+1)%32==0:
            print('starts',i+1,'CPU',round(process_time(),2))
    meta = dict(ids=act['ids'][:n],ages=np.array(ages),arms=np.array(arms))
    out = dict(stack(rows),**meta)
    compare(out,STOP)
    if not smoke:
        save(f'return{group}',rows,**meta)
    return out


def compare(z,t):
    d = data(HERE/f'paired{t}.npz')
    c = z['ids'][:,0]
    n = len(c)
    for j,name in enumerate(z['arms']):
        k = list(d['arms']).index(name)
        ref = d['edge'][np.arange(n),k,c]
        np.testing.assert_array_equal(ref,z['who'][:,list(z['ages']).index(t),j])
    print('release/primary measured senders exact',t,z['arms'])


def metrics(z):
    assert tuple(z['arms']) in PAIRS.values()
    c,j,k,_ = z['ids'].T
    i = np.arange(len(c))
    def factor(l,r):
        g = (z['link'][:,:,l]*z['rep'][:,:,r])**2
        g /= g.sum(2,keepdims=True).clip(1e-80)
        if l==r:
            np.testing.assert_allclose(g,z['share'][:,:,l],atol=1e-14)
        return g[i,:,j]-g[i,:,k]
    def pref(who):
        d = (who==j[:,None,None])*1.-(who==k[:,None,None])
        return (d[:,:,2]-d[:,:,1])/2
    q = z['who']
    g0,g1,g2,g3 = factor(1,1),factor(1,2),factor(2,1),factor(2,2)
    link = (g2-g0+g3-g1)/4
    repr_ = (g1-g0+g3-g2)/4
    continuous = (g3-g0)/2
    np.testing.assert_allclose(continuous,link+repr_,atol=1e-14)
    gap = np.sort(z['share'],axis=-1)
    clear = ((gap[:,:,1:,-1]-gap[:,:,1:,-2])>.1).all(2)
    err = z['errors'].transpose(2,0,1)
    same_c = (z['cp']==c[:,None,None]).all(2)
    return dict(assigned=pref(q),pulse=pref(z['guess']),share=continuous,link=link,repr=repr_,
                switched=q[:,:,1]!=q[:,:,2],clearSwitch=(q[:,:,1]!=q[:,:,2])&clear,stable=same_c,
                stays=(q[:,:,1:]==q[:,:1,1:]).mean(2),tv=abs(z['share'][:,:,1]-z['share'][:,:,2]).sum(2)/2,
                answers=err[0]/PANEL,wrong2=2*err[3]/(err[1]+err[2]),alignment=(q==z['guess']).mean(2))


def report_return(z):
    print('Return',z['arms'],'starts',len(z['ids']))
    m = metrics(z)
    print('age',*m)
    for t,age in enumerate(z['ages']):
        print(age,fmt(*(v[:,t].mean() for v in m.values())))
    for key in ('assigned','share','link','repr','switched','clearSwitch','tv','answers'):
        v = m[key]
        show('terminal '+key,mean(v[:,-1]))
        show('terminal minus release '+key,mean(v[:,-1]*1.-v[:,0]))
    return m


def report_all():
    stats = []
    for group,arms in PAIRS.items():
        z = data(HERE/f'return{group}.npz')
        np.testing.assert_array_equal(z['arms'],arms)
        for age in (STOP,131072,END):
            compare(z,age)
        stats.append(report_return(z))
    print('Full minus random-sign arms')
    for key in stats[0]:
        q = stats[0][key]*1.-stats[1][key]
        for t,label in ((0,'at release'),(-1,'terminal')):
            show(key+' '+label,mean(q[:,t]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        report_all()
    else:
        report_return(collect(int(sys.argv[1]),'smoke' in sys.argv))
