"""Predict the future strongest sender from the common pre-treatment row and optimizer."""
from report import *
from filter import context,reading
from scipy.stats import spearmanr


def project(V,y,theta,pre,ridge):
    # Minimize ||Vb-y||^2/n + lambda (b-theta)^T P^-1 (b-theta).
    P = np.sqrt(pre/pre.mean())
    A = V*P
    lam = ridge*(A*A).mean()
    scale = np.linalg.solve(A.T@A/len(A)+lam*np.eye(16),A.T@(y-V@theta)/len(y))
    return theta+P*scale


def forecast_one(w,m,v,ids,seed,i,ridge):
    a,r,o = w
    c,j,k,_ = ids
    p,low = context(seed,i,PANEL)
    h,d,g = reading(w,p,low)
    u = impulse.pulse(w)[1]
    s = h.std(0)
    s = np.where(s>0,s,np.where(abs(a)>0,abs(a),1.))
    theta = -r[c]*s/a[c]
    rms = lambda v:np.sqrt((v*v).mean(0))
    pulse = rms(u)/s
    movement = rms(g)/s
    delayed = rms(u[1:])/s
    address = 16+16*c+np.arange(16)
    second = np.sqrt(v[address]/(1-.999**CUT))+1e-8
    step = m[address]/(1-.9**CUT)/second
    adam = theta+np.sum(LR[CUT:CUT+64])*step*s/a[c]
    metric = s**2/second
    scores = dict(raw=abs(r[c]),input=abs(a),link=abs(theta),pulse=abs(theta)*pulse,
                  movement=abs(theta)*movement,delayed=abs(theta)*delayed,activity=rms(u),
                  representation=movement,adam64=abs(adam)*pulse,
                  full_reach=rms(g),residual=abs((1-u@(-r[c]/a[c]))@(u/s)))
    for name,V,y in [('unit',u,np.ones(9)),('maximum',h,p.maximum[-1]),
                     ('contrast',np.vstack((g,d)),np.r_[p.step,np.zeros(len(p.x))])]:
        for mode,pre in [('std',np.ones(16)),('adam',metric)]:
            fit = project(V/s,y,theta,pre,ridge)
            scores[name+'_'+mode] = abs(fit)*pulse
            scores[name+'_'+mode+'_actual'] = abs(fit)*movement
    return np.stack(list(scores.values())),np.array(list(scores))


def collect(dev,ridge,file):
    if dev:
        z = data(CACHE/'dev.npz')
        src = z['cut'][:3]
        ids = z['ids'][:3]
        q,m,v = src.transpose(1,0,2)
    else:
        q = native_array()[:,GRID.index(CUT)]
        moments = data(HERE/'moments.npz')
        m,v = moments['m'],moments['v']
        ids = sites(q)
    rows = []
    for i,(w,start) in enumerate(zip(q,ids)):
        score,names = forecast_one(unpack(w),m[i].astype(float),v[i].astype(float),start,DEV+2201 if dev else 2176987,i,ridge)
        assert np.isfinite(score).all()
        rank = (-score).argsort(1,kind='stable')
        rank_d = rank[list(names).index('delayed')]
        np.testing.assert_array_equal(rank_d[rank_d!=start[0]][:2],start[1:3])
        rows.append(dict(score=score))
    print('all addresses agree. Pre-treatment forecasts',len(rows),len(names),digest(*stack(rows).values()))
    if not dev:
        save(file,rows,names=names,ids=ids)


def summarize(z,tag,edge):
    n = len(edge)
    c,j,k,_ = z['ids'][:n].T
    i = np.arange(n)
    print('pre-treatment forecast for',tag,'starts',n,'self strongest',np.sum(edge[:,0]==c))
    print('rule, native exact hit / top three / mean reciprocal rank / mean match to J and K futures / fraction j or k forecast / Spearman early jk share vs signed treatment shift')
    d = (edge==j[:,None])*1.-(edge==k[:,None])
    lift = (d[:,2]-d[:,1])/2
    for l,name in enumerate(z['names']):
        a = z['score'][:n,l]
        order = (-a).argsort(1,kind='stable')
        winner = order[:,0]
        rank = order.argsort(1)[i,edge[:,0]]+1
        hit = winner==edge[:,0]
        q = a*a
        val = (q[i,j]+q[i,k])/np.maximum(q.sum(1),1e-80)
        rho = spearmanr(val,lift).statistic
        print(name,fmt(hit.mean(),(rank<=3).mean(),(1/rank).mean(),(winner[:,None]==edge[:,1:]).mean(),
                       ((winner==j)|(winner==k)).mean(),rho))
        if name=='raw':
            raw = hit
        if name=='pulse':
            base = hit
        if name in ('pulse','link','delayed','unit_adam','maximum_adam','contrast_adam'):
            show(name+' hit minus raw',mean(hit*1.-raw))
            if name not in ('link','pulse'):
                show(name+' hit minus pulse',mean(hit*1.-base))
            bins = np.array_split(val.argsort(),4)
            print(name,'signed treatment by pretreatment j,k share quartile',fmt(*(lift[q].mean() for q in bins)))


def report_file(file):
    z = data(HERE/(file+'.npz'))
    r = data(HERE/'return0.npz')
    np.testing.assert_array_equal(r['ids'],z['ids'])
    for t in (0,-1):
        summarize(z,str(r['ages'][t]),r['who'][:,t])
    if 'partial' not in sys.argv:
        q = data(HERE/'independent.npz')
        c = z['ids'][:GROUP,0]
        idx = np.arange(GROUP)
        np.testing.assert_array_equal(q['arms'][:3],['N','J','K'])
        np.testing.assert_array_equal(q['edge'][idx,0,c],r['who'][:GROUP,-1,0])
        summarize(z,'future B',q['edge'][idx,1:6:2,c])


if __name__=='__main__':
    for ridge,file in ((.1,'forecast_planned'),(1.,'forecast')):
        print('Ridge factor on preconditioned mean feature energy',ridge,file)
        if sys.argv[1] in ('dev','main'):
            collect(sys.argv[1]=='dev',ridge,file)
        else:
            report_file(file)
