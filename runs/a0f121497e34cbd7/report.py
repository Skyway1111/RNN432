"""Pointwise start bootstrap, pooling counts before ratios. All arms stay paired."""
from functools import lru_cache
import sys
from experiment import *

passed = []


@lru_cache(maxsize=2)
def draws(n):
    rng = np.random.default_rng(2176000)
    idx = rng.integers(n,size=(20000,n))
    return np.vstack([np.ones(n),np.stack([np.bincount(a,minlength=n) for a in idx])])


def mean(v):
    a = np.asarray(v,dtype=float)
    return (draws(len(a))@a)/len(a)


def ratio(a,b):
    num,den = mean(a),mean(b)
    return np.divide(num,den,out=np.full_like(num,np.nan),where=den!=0)


def interval(v):
    return np.r_[v[0],np.quantile(v[1:],[.025,.975])]


def show(name,v,lo=None,hi=None):
    p,a,b = interval(v)
    prefix,goal = '    ',''
    if lo is not None or hi is not None:
        ok = bool(np.isfinite(v).all() and (lo is None or a>lo) and (hi is None or b<hi))
        passed.append((name,ok))
        prefix = 'PASS' if ok else 'MISS'
        goal = (f' > {lo}' if lo is not None else '')+(f' < {hi}' if hi is not None else '')
    missing = (~np.isfinite(v[1:])).sum()
    bounds = f'undefined in {missing} of {len(v)-1} resamples' if missing else f'{a: .7f},{b: .7f}'
    print(f'{prefix} {name:<52} {p: .7f} [{bounds}]{goal}')


def fmt(*values):
    return ' '.join(f'{float(q):.5f}' for q in values)


def f1(x):
    return ratio(2*x[:,2],x[:,0]+x[:,1])


def row(v,match):
    return v[np.arange(len(v)),match]


def hit(v,match):
    return (v==match)&(match>=0)


def nat(z,w,primary=True):
    ages = z['ages']
    n = len(z['c'])

    stop = list(ages).index(STOP)
    i = np.arange(n)
    ep,e = z['Ep'][:,-1],z['E'][:,-1]
    good = ep>=0
    j = row(z['edge'][:,-1],ep)
    je = row(z['edge'][:,-1],e)
    cp,c = z['cp'],z['c']
    G = z['gamma'][i[:,None],np.arange(len(ages)),cp]
    err,sd = np.sqrt(((G-1)**2).mean(2)),G.std(2)
    src = z['pred'][i[:,None],np.arange(len(ages)),ep[:,None]]
    oracle = (src==j[:,None])&good[:,None]
    exact = hit(cp,ep[:,None])
    k = c[:,-1]
    edge = row(z['edge'][:,-1],k)
    predicted = row(z['pred'][:,-1],k)
    w = w[:n]
    r = w[:,-1,16:272].reshape(-1,16,16)
    raw = abs(row(r,k)).argmax(1)
    print('\nP1 identity and chronology. n',n,'positions zero-based')
    b = lambda v:v if primary else None
    show('N1 early positive pulse matches final E+',mean(exact[:,0]),b(.50))
    show('N2 early detector advantage over oracle edge',mean(exact[:,0]*1.-oracle[:,0]),b(.20))
    show('N3 final minus early oracle edge',mean(oracle[:,-1]*1.-oracle[:,0]),b(.30))
    show('N4 final pulse matches E either sign',mean(k==e),b(.65))
    show('N5 final predicted sender matches J(c)',mean(edge==predicted),b(.75))
    show('N6 sender advantage vs largest |R|',mean((edge==predicted)*1.-(raw==edge)),b(.18))
    show('N7 positive pulse RMS, 4096 minus 65536',mean(err[:,0]-err[:,stop]),b(0))
    show('N8 positive pulse SD, 4096 minus 65536',mean(sd[:,0]-sd[:,stop]),b(0))
    print('age avgAcc c+/E+ c/E oracleJ+ oracleJ c&J/E c+/J+ RMS+ SD+ CDFfixed rawInput/E+ veto/E+ diag/E+ rawEdge/J+ sdEdge/J+')
    for u,t in enumerate(ages):
        a = z['a'][:,u]
        r = w[:,GRID.index(t),16:272].reshape(n,16,16)
        d = z['diag'][:,u]
        ve = z['veto'][:,u]
        diag = np.where(a>0,abs(d-1),np.inf).argmin(1)
        veto = np.where(a>0,ve,-np.inf).argmax(1)
        raw = abs(row(r,ep))
        oj = row(z['pred'][:,u],e)==je
        print(t,fmt(z['model_acc'][:,u].mean(),exact[:,u].mean(),(c[:,u]==e).mean(),oracle[:,u].mean(),oj.mean(),
              ((c[:,u]==e)&oj).mean(),(exact[:,u]&oracle[:,u]).mean(),err[:,u].mean(),sd[:,u].mean(),
              z['gate_cdf'][:,u].mean(),hit(a.argmax(1),ep).mean(),hit(veto,ep).mean(),hit(diag,ep).mean(),
              ((raw.argmax(1)==j)&good).mean(),(((raw*z['sd'][:,u]).argmax(1)==j)&good).mean()))
    print('age cpPersistence E+Persistence senderAtFinalCP CpriorJ RMSEcurrent signPositive betaC+median')
    for u,t in enumerate(ages):
        f = row(z['pred'][:,u],cp[:,-1])
        top = row(z['edge'][:,-1],cp[:,-1])
        ac = z['pred'][:,u][i,c[:,u]]
        print(t,fmt((cp[:,u]==cp[:,-1]).mean(),hit(z['Ep'][:,u],ep).mean(),(f==top).mean(),
                    (ac==row(z['edge'][:,u],c[:,u])).mean(),row(z['gate_rmse'][:,u],c[:,u]).mean(),
                    z['orient'][:,u].mean(),np.median(row(z['diag'][:,u],cp[:,u]))))
    print('terminal acc min p10 median p90 max',np.quantile(z['model_acc'][:,-1],[0,.1,.5,.9,1]))
    print('terminal negative E/c, missing E+, self J(c), near-tie <5%',(z['eplus'][:,-1]==0).sum(),
          (z['orient'][:,-1]==0).sum(),(~good).sum(),(edge==k).sum(),(row(z['power_gap'][:,-1],k)<.05).sum())
    print('terminal stratified by accuracy quartile: counts, acc, early positive identity, late sender, N7,N8')
    for ix in np.array_split(z['model_acc'][:,-1].argsort(),min(4,n)):
        print(len(ix),fmt(z['model_acc'][ix,-1].mean(),exact[ix,0].mean(),(edge[ix]==predicted[ix]).mean(),
                          (err[ix,0]-err[ix,stop]).mean(),(sd[ix,0]-sd[ix,stop]).mean()))
    print('terminal sender reliability by sign and receiver among P1 panel')
    for sign in (True,False):
        idx = (z['orient'][:,-1]==sign)
        if idx.any():
            print(sign,idx.sum(),fmt((edge[idx]==predicted[idx]).mean(),(k[idx]==e[idx]).mean(),
                                    (edge[idx]==k[idx]).mean(),z['model_acc'][idx,-1].mean()))
    if primary:
        print('N per-start seed accuracy early-c+ E+ early-j oracle-J+ final-j+ c E j J physical-c j0 k0')
        for l in range(n):
            print(FIRST+l,round(z['model_acc'][l,-1],6),cp[l,0],ep[l],src[l,0],j[l],src[l,-1],k[l],e[l],
                  predicted[l],edge[l],*z['ids'][l,:3])


def agreement(z,k,errors=False):
    v = z['sub/'+k]
    return ratio(v[:,5],v[:,4]) if errors else ratio(v[:,3],v[:,0])


def causal(z,primary=True):
    age = int(z['age'])
    n = len(z['c'])
    i = np.arange(n)
    b = lambda v:v if primary and age==END else None
    print('\nP2 substitution and quantile transfer at',age,'n',n,'raw [N,correct,donorCorrect,donorChanged]',z['base'].sum(0))
    p,two,mid = [agreement(z,k) for k in ('pulse','two','mid')]
    show('S1 pulse agreement',p,b(.73))
    for m,k in enumerate(('maximum','parity'),2):
        show(f'S{m} gain over '+k,p-agreement(z,k),b(.03))
    show('S4 two-leader agreement',two,b(.85))
    show('S5 exact same mistakes given native mistake',agreement(z,'two',True),b(.54))
    show('S6 two-leader minus pulse',two-p,b(.015))
    for tag in ('row','edge'):
        show('F1 '+tag+' pulse',f1(z[tag+'/pulse']),b(.75))
    show('F1 edge pulse minus flat',f1(z['edge/pulse'])-f1(z['edge/flat']),b(.06))
    for tag in ('row','edge'):
        x = z[tag+'/pulse']
        show('new error recall '+tag,ratio(x[:,6],x[:,5]),b(.62))
    show('row rule vs reachable whole transfer',f1(z['row/reachable']),hi=b(.52))
    show('S7 binary minus pulse',agreement(z,'binary')-p,b(0))
    show('S8 fraction closed by midpoint',(mid-p)/(two-p),b(.35))
    print('rule | accuracy, agreement, exact wrong recall, threshold RMSE last/all, start wins vs pulse')
    for k,v in z.items():
        if k.startswith('sub/'):
            count,base,correct,same,err,eqerr,sq,allsq = v.sum(0)
            print(k,fmt(correct/count,same/count,eqerr/err,np.sqrt(sq/count),np.sqrt(allsq/count/10)),
                  (v[:,3]>z['sub/pulse'][:,3]).sum())
    for k in ('maximum','power','wave','eigen','binary','mid','two','fit'):
        show('gain '+k+' vs pulse wrong recall',agreement(z,k,True)-agreement(z,'pulse',True))
        show('gain '+k+' vs pulse all',agreement(z,k)-p)
    for sign in [True,False]:
        ix = z['sign']==sign
        if not ix.any(): continue
        print('pulse c positive?',sign,ix.sum(),'agreement M / pulse / parity / mid / two / fit',
              fmt(*(z['sub/'+k][ix,3].sum()/z['sub/'+k][ix,0].sum() for k in ('maximum','pulse','parity','mid','two','fit'))))
    print('intervention | actual forecast correct-changed inducedMistakes hit | F1 wrongRecall newRecall bothWrongRecall relSSE')
    for k,v in z.items():
        if k.startswith(('row/','edge/')):
            q = v.sum(0)
            error = fmt(q[16]/q[15]) if len(q)>15 else '-'
            print(k,*q[[0,1,2,5,6]].astype(int),fmt(2*q[2]/(q[0]+q[1]),q[4]/q[3],q[6]/q[5],q[8]/q[7]),error)
    j = z['j']
    true = z['rank'].argmax(1)
    print('best threshold vs selected, best changes, most new wrong incl wrong-to-wrong',*(np.sum(j==u) for u in
          [true,z['causes'].argmax(1),z['wrong'].argmax(1)]),'of',n)
    print('alternative hits vs actual J: |R| |R*a| |R*sd| |R*mean pulse| self',np.sum(z['alternatives']==true[:,None],axis=0))
    show('predicted edge share of oracle power',mean(z['rank'][i,j]/z['rank'][i,true]))
    show('predicted edge share of most choice changes',ratio(z['causes'][i,j],z['causes'].max(1)))
    print('RMS threshold movements by lag relative to positive M movement, predicted strongest / self / nonself / all')
    for l,q in enumerate(z['lag'].sum(0).T):
        print(l,fmt(*np.sqrt(q[:4]/q[4])))


def rhythm(z,primary=True):
    t = int(z['age'])
    b = lambda v:v if primary and t==END else None
    print('\nCut seven reachable cyclic shift both directions. Age',t,'min singular ratio',z['shift/smin'].min())
    def recall(name,num=2,den=0):
        v = z['shift/'+name]
        return ratio(v[:,num],v[:,den])
    show('R1 two-leader shift changed recall',recall('top2'),b(.45))
    show('R2 two-leader minus single',recall('top2')-recall('top1'),b(.10))
    show('R3 new wrong recall top2 minus sham',recall('top2',6,5)-recall('top2Sham',6,5),b(.08))
    s = recall('lead',15,16)-recall('second',15,16)-recall('lead',17,18)+recall('second',17,18)
    show('R4 rank-selective shift '+str(t),s,.12 if primary and t in (16384,END) else None)
    print('rule changedRecall F1 wrongRecall newRecall bothWrongRecall H L any-negative meanSquareDose')
    for k,v in z.items():
        if k.startswith('shift/') and v.ndim==2 and v.shape[1]==19:
            q = v.sum(0)
            off = z.get('shift/off/'+k[6:])
            offratio = ('-' if off is None else fmt(off[:,0].sum()/off[:,1].sum(),off[:,2].sum()/off[:,1].sum()))
            print(k,fmt(q[2]/q[0],2*q[2]/(q[0]+q[1]),q[4]/q[3],q[6]/q[5],q[8]/q[7],q[15]/q[16],q[17]/q[18]),offratio)
    print('shift/top2 counts',z['shift/top2'].sum(0))
    for m in ('phase','copy','top1','top3','matched','clipped'):
        show('two minus '+m+' on changed errors',recall('top2',4,3)-recall(m,4,3))


def pair(z,ids,primary=True):
    age = int(z['age'])
    names = list(z['arms'])
    n = len(z['E'])
    c,j,k,_ = ids[:n].T
    i = np.arange(n)
    a = {name:idx for idx,name in enumerate(names)}
    print('\nP3 paired training at',age,'starts',n,'arms',len(a))
    edge = z['edge'][i[:,None],np.arange(len(a)),c[:,None]]
    d = (edge==j[:,None])*1.-(edge==k[:,None])
    vote = (z['pred'][i[:,None],np.arange(len(a)),c[:,None]]==j[:,None])*1.-(
            z['pred'][i[:,None],np.arange(len(a)),c[:,None]]==k[:,None])
    beta = z['diag'][i[:,None],np.arange(len(a)),c[:,None]].clip(-.5,1.5)
    b = lambda v:v if primary and age==STOP else None
    def diff(v,arm=''):
        return v[:,a[arm+'K']]*1.-v[:,a[arm+'J']]
    def mismatch(v,left='J',right='K'):
        return mean(v[:,a[left]]!=v[:,a[right]])
    def lift(prefix=''):
        return mean(diff(d,prefix)/2)
    if 'J' in names and 'K' in names:
        show('P3A signed J/K lift '+str(age),lift(),0 if primary and age==END else b(.10))
        if 'zK' in names:
            show('P3B lift less sign sham',lift()-lift('z'),b(.06))
        show('P3C sender switches less receptor switches',mismatch(edge)-mismatch(z['Ep']),b(0))
        show('pulse power identity lift',mean(diff(vote)/2))
        show('J vs K different measured sender',mismatch(edge))
        show('J vs K different measured detector',mismatch(z['Ep']))
        show('J vs K different pulse detector',mismatch(z['cp']))
        show('J vs K switch in delayed reliance on j vs k',
             mean(diff(z['rms'][:,:,1,2]-z['rms'][:,:,1,3])/2))
        show('J vs K difference in choice effect of j vs k',mean(diff(z['direct'][:,:,2]-z['direct'][:,:,3])/2/PANEL))
        jl = diff(d)/2
        print('lift distribution',np.unique(jl,return_counts=True))
        for prefix in ('z','o','low'):
            if prefix+'K' in names:
                show('lift '+prefix,lift(prefix))
                show('J/K less '+prefix+' lift',lift()-lift(prefix))
        j_actual = edge[:,0]==j
        show('preassignment j captures N strongest sender',mean(j_actual))
        show('J prevents retention among N j users',ratio((edge[:,a['J']]!=j)&j_actual,j_actual))
        show('K prevents retention among N j users',ratio((edge[:,a['K']]!=j)&j_actual,j_actual))
        show('J substitutes k when N uses j',ratio((edge[:,a['J']]==k)&j_actual,j_actual))
        show('J substitutes third when N uses j',ratio((edge[:,a['J']]!=k)&(edge[:,a['J']]!=j)&j_actual,j_actual))
    if 'D' in a and 'zD' in a:
        d0,d1 = a['D'],a['zD']
        show('P3D beta zD minus D',mean(beta[:,d1]-beta[:,d0]),b(0))
        show('P3E H accuracy zD minus D',mean(z['timing'][:,d1,0,0,0]-z['timing'][:,d0,0,0,0]),b(0))
        show('CDF error D minus zD',mean(z['gate_cdf'][:,d0]-z['gate_cdf'][:,d1]))
        show('native accuracy zD minus D',mean(z['model_acc'][:,d1]-z['model_acc'][:,d0]))
        if 'rescue/native' in z:
            def wrong(kind,idx):
                v = z['rescue/'+kind][:,idx]
                return ratio(v[:,20],v[:,21])
            show('P3F D same N mistakes exact minus marginal',wrong('native',d0)-wrong('marginal',d0),b(0))
    if 'adj' in a and 'far' in a:
        hit = z['timing'][:,:,:,:,0].mean(3)
        tilt = hit[:,:,0]-hit[:,:,1]
        show('P3G distance interaction far minus adj',mean(tilt[:,a['far']]-tilt[:,a['adj']]),b(.10))
    print('arm acc nll cdf beta E+=c J=j J=k J=c RMS[lag0,1+] model agreement sameNerror accuracy(H S farH farS pairH pairS)')
    for name,l in a.items():
        v = z['agreement'][:,l].sum(0)
        print(name,fmt(z['model_acc'][:,l].mean(),z['model_nll'][:,l].mean(),z['gate_cdf'][:,l].mean(),beta[:,l].mean(),
            (z['Ep'][:,l]==c).mean(),(edge[:,l]==j).mean(),(edge[:,l]==k).mean(),(edge[:,l]==c).mean(),
            *np.median(z['rms'][:,l,:,0],axis=0),v[1]/v[0],v[3]/v[2],*z['timing'][:,l,:,:,0].mean(0).ravel()))
    print('arm median R_cj R_ck R_cc, median RMS movement immediate [all c j k] delayed [all c j k rest], choice change rates [all c j k]')
    for name,l in a.items():
        print(name,fmt(*np.median(z['edge_w'][:,l],0),*np.median(z['rms'][:,l,0,:4],0),
            *np.median(z['rms'][:,l,1,[0,1,2,3,7]],0),*z['direct'][:,l].mean(0)/PANEL))
    if 'rescue/native' in z:
        print('all calls restore into recipient. arm/site, donor agreement, exact N mistakes, changed-to-N recall, gate target prevalence, treated prevalence, restored, before/after gate disagreement')
        for name,l in a.items():
            if name=='N':continue
            for key in ['native','marginal','edge','remainder']:
                v = z['rescue/'+key][:,l].sum(0)
                print(name,key,fmt(v[9]/v[10],v[20]/v[21],v[2]/v[0],*(v[m]/v[10]/10 for m in (17,18,15,19,16))))


def accounting():
    z = data(HERE/'active.npz')
    stat = z['log'][:,-1]
    print('\nAdam edit sum, L1, energy, max cumulative absolute rounding')
    for l,name in enumerate(['J','K','D','zJ','zK','zD','oJ','oK','oD','JK:j','JK:k','lowJ','lowK']):
        print(name,fmt(*stat[:,l,:3].mean(0),stat[:,l,3].max()))
    np.testing.assert_array_equal(stat[:,:3,1:3],stat[:,3:6,1:3])
    print('all primary and random-sign planned magnitudes and squared doses exactly matched')


def report(repeat=False):
    tag = '_repeat' if repeat else ''
    z = data(HERE/('natural'+tag+'.npz'))
    ids = z['ids']
    nat(z,native_array(),not repeat)
    for age in ([END] if repeat else FOCUS):
        v = data(HERE/(f'terminal{age}'+tag+'.npz'))
        causal(v,not repeat)
        rhythm(v,not repeat)
    if not repeat:
        accounting()
    for age in ((STOP,END) if repeat else PAIR):
        pair(data(HERE/(f'paired{age}'+tag+'.npz')),ids,not repeat)
    if not repeat:
        print('Primary passes',sum(ok for _,ok in passed),'of',len(passed))
        print('Misses',[name for name,ok in passed if not ok])


def smoke():
    z = data(CACHE/'dev.npz')

    rows = []
    for i in range(3):
        w = {arm:unpack(z['w'][i,k,-1]) for k,arm in enumerate(ARMS)}
        p = Panel(DEV+950+i,1024)
        cal = gaussian(DEV+960+i,2048)
        q = terminal(w['N'],p,cal,DEV+970+i)
        m = natural({CUT:unpack(z['cut'][i,0]),STOP:w['N']},p,(CUT,STOP))
        d = fork(w,p,z['ids'][i])
        rows.append((m,q,d))
    m,q,d = [stack(s) for s in zip(*rows)]
    q['age']=d['age']=END
    m['ages'] = (CUT,STOP)
    zz = np.zeros((3,len(GRID),432))
    zz[:,GRID.index(CUT)] = z['cut'][:3,0]
    zz[:,GRID.index(STOP)] = zz[:,-1] = z['w'][:3,0,-1]
    d['arms'] = ARMS
    nat(m,zz)
    causal(q)
    rhythm(q)
    pair(d,z['ids'])


if __name__=='__main__':
    if 'smoke' in sys.argv:
        smoke()
    else:
        report('repeat' in sys.argv)
