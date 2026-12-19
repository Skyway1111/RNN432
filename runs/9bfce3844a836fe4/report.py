"""Paired analysis by independent initialization. Binary contrasts use strict support."""
from functools import lru_cache
from archive import *
from forecast import summary

np.set_printoptions(precision=7,suppress=False,linewidth=160)


@lru_cache(maxsize=2)
def weights(n):
    """Paired percentile bootstrap. One vector of resampling counts per draw."""
    r=rng(1740000,90)
    w=np.empty((20000,n))
    for i in range(0,len(w),500):
        ix=r.integers(n,size=(500,n))
        ix+=np.arange(500)[:,None]*n
        w[i:i+500]=np.bincount(ix.ravel(),minlength=500*n).reshape(500,n)
    return w/n


def estimate(label,x,den=None,other=None):
    x=np.asarray(x,float)
    if den is None:
        den=np.ones_like(x)
    w=weights(len(x))
    obs=x.mean()/den.mean()
    samples=(w@x)/(w@den)
    if other is not None:
        y,m=other
        obs-=y.mean()/m.mean()
        samples-=(w@y)/(w@m)
    low,high=np.quantile(samples,[.025,.975])
    print(f'{label:43} {obs: .7f} [{low: .7f}, {high: .7f}]')
    return obs,low,high


def subgroup(label,x,mask):
    print(label,'n in,out',mask.sum(),(~mask).sum())
    estimate('  in',x*mask,mask)
    estimate('  out',x*(~mask),~mask)
    estimate('  in minus out',x*mask,mask,(x*(~mask),~mask))


def raw(kind,cache_only=False):
    z=load(kind)
    data=cohort(load('prefix'),kind)
    n=len(z['seed'])
    meta=select(data,slice(n))
    np.testing.assert_array_equal(z['seed'],meta['seed'])
    if cache_only:
        s=dict(np.load(TMP/(kind+'-scores.npz')))
    else:
        s=score(z,kind)
    print('\n',kind,'n',n,'seeds',z['seed'][[0,-1]],'group counts',np.bincount(meta['group']+1),
          'at cut + / - / both / tie',*[int((meta['side']==j).sum()) for j in (1,-1,0,2)])
    print('raw',digest(*z.values()),'score',digest(*s.values()))
    names=arms_for(kind)
    early=dict(zip(names,(s['warm'][:,:,0].T==0).astype(float)))
    late=dict(zip(names+(SWAPS if kind=='main' else []),(s['late'][:,:,0].T==0).astype(float)))
    return meta,z,s,early,late


def summary_table(kind,s,y,g):
    print('arm  16384 +   -  both tie  ->32768 +   -  both tie   open lost   acc16 acc32 tie32 strict-correct-0,1   choice-diff(N16,N32,S32)')
    for i,name in enumerate(y):
        a,b=s['warm'][:,i],s['late'][:,i]
        def counts(h):
            return ' '.join(f'{(h[:,0]==j).sum():3d}' for j in [1,-1,0,2])
        print(f'{name:6}',counts(a),'        ',counts(b),' ',
              f'{(g[name]>y[name]).sum():3d} {(g[name]<y[name]).sum():3d}',
              ' '.join(f'{v:.5f}' for v in [a[:,2].mean(),b[:,2].mean(),b[:,1].mean(),b[:,3].mean(),
                       b[:,4].mean(),a[:,5].mean(),b[:,5].mean(),b[:,8].mean()]))
    print('arm-pair       16 net+,net-    32 net+,net-    same-direction retained  new diff')
    for a,b in [('N','S'),('N','R'),('T','S'),('All','S'),('T','IAC'),('IA','I'),('IC','I'),('IAC','I'),
                ('Hi','Lo'),('M3','M2'),('Late','Early'),('N','All')]:
        if a in y and b in y:
            x=y[a]-y[b]
            z=g[a]-g[b]
            print(f'{a+"-"+b:12}',*(f'{int(t):5d}' for t in [(x>0).sum(),(x<0).sum(),(z>0).sum(),
                    (z<0).sum(),((x>0)&(z>0)).sum(),((x<0)&(z<0)).sum(),((x==0)&(z!=0)).sum()]))


def causal(y,g,kind):
    contrasts=[('N','R'),('N','S'),('S','R'),('V','N'),('All','N'),('T','S'),('T','IAC'),('T','N'),
               ('T','KB'),('T','KO'),('T','KR'),('IA','I'),('IC','I'),('IA','IC'),('IAC','I'),
               ('T','I'),('T','IA'),('T','IC'),('Hi','Lo'),('Hi','Coin'),('Coin','Lo'),
               ('Late','Early'),('Coin','Block'),('M3','M2')]
    for t,r in [(END,y),(LAST,g)]:
        for a,b in contrasts:
            if a in r and b in r:
                val=estimate(f'{t} {a}-{b}',r[a]-r[b])
                if a=='M3':
                    print('Preregistered abs <.07 point, ±.08 interval',abs(val[0])<.07,val[1]>-.08 and val[2]<.08)
        if 'I' in r:
            estimate(f'{t} T−I minus sum of single links',r['T']+2*r['I']-r['IA']-r['IC']-r['IAC'])
    estimate('N−S change after restoration',g['N']-g['S']-y['N']+y['S'])
    if kind!='main':
        return
    gap=(g['N']>g['S'])
    print('Among realized N-only openings at 32768, n',gap.sum(), 'also open (postselected)')
    for a in ['T','KA','KC','IAC','All','KB','KO','KR','Hi','Lo','S_AC','S_K','S_mom','S_O']:
        if gap.any():
            print(a,int(g[a][gap].sum()),end='  ')
    print()
    for a in ('KA','KC','KB','KO','KR','A','C','Coin','Block','Early','Late','Hi','Lo'):
        estimate(f'32768 {a}−S',g[a]-g['S'])


def risks(meta,y,g):
    v=y['N']-y['S']
    u=g['N']-g['S']
    print('Frozen risk strata')
    subgroup('N−S warmup Z>0',v,meta['warm'])
    subgroup('N−S restoration |Z+.30|<.60',u,meta['near'])
    for tag,mask in [('incumbent +',meta['p']>0),('low |a_j|',np.abs(meta['duo'][:,0,0,:2]).min(1)<.215)]:
        subgroup('32768 N−S '+tag,u,mask)


def restoration_split(meta,z,y,g):
    """Additive contributions to the net gap, stratified by realized warm support."""
    print('Descriptive split after intervention. Warm group; n; +,− at 32768; contribution to full mean gap')
    for a,b in [('N','S'),('T','IAC'),('IA','I'),('IC','I'),('Hi','Lo')]:
        late=g[a]-g[b]
        print(a,b)
        for i,j in [(0,0),(1,0),(0,1),(1,1)]:
            mask=(y[a]==i)&(y[b]==j)
            print(' ',i,j,mask.sum(),int((late[mask]>0).sum()),int((late[mask]<0).sum()),
                  round((late*mask).mean(),6))
    w=oriented(z['warm'][:,:,0],meta)
    print('Diagnostic among warm sole or tied. n; Y32768 by A<=0, (0,.55], >.55; median A,C')
    for i,name in enumerate(NAMES):
        if name not in ('N','R','S','T','IA','IC','I','IAC','Hi','Lo'):
            continue
        a=w[:,i,0]
        closed=y[name]==0
        subsets=[closed&(a<=0),closed&(a>0)&(a<=.55),closed&(a>.55)]
        print(name,closed.sum(),[(int(g[name][m].sum()),int(m.sum())) for m in subsets],
              np.median(w[closed,i,:2],axis=0))


def oriented(w,meta):
    n=np.arange(len(w))
    k=meta['k']
    return np.stack([w[n,:,1-k]*meta['p'][:,None],w[n,:,3+k],w[n,:,2+3*k]],-1)


def wedge_status(meta):
    w=meta['duo'][:,0,0]
    ix=np.arange(len(w))
    k,p=meta['k'],meta['p']
    a,b=w[ix,1-k]*p,w[ix,k]*p
    lo,hi=np.tan(np.pi*np.array([15,17])/64)
    weak=w[ix,5-3*k]*np.maximum(0,a)+w[ix,4-k]*b
    closed=weak+np.maximum(a*lo,a*hi)<=0
    print('At cut common input sign, weak receiver closed throughout wedge, both',
          (a>0).sum(),closed.sum(),((a>0)&closed).sum())
    print('sole sign differs from p',(meta['side']!=p).sum(),
          'lambda A,C 5,50,95 percentiles',np.quantile(meta['lam'],[.05,.5,.95],axis=0))


def displacement(meta,z,arms,base):
    f=load('predictions')
    n=len(meta['seed'])
    f=select(f,slice(n))
    np.testing.assert_array_equal(f['seed'],meta['seed'])
    u=oriented(meta['duo'][:,0,None,0],meta)
    v=oriented(z['snaps'][:,0],meta)-u
    res=(v[:,:,:2]-meta['lam'][:,None]*v[:,:,2:])**2
    r=dict(zip(arms,res.transpose(1,0,2)))
    print('At +64 mean squared residual A,C; pooled uncentered cosines gK vs p*g_j and gC, one-lag gK vs itself')
    gram=z['gram'].mean(0)
    lag=z['lag'].mean(0)
    for i,name in enumerate(arms):
        a=gram[i]
        print(f'{name:6}',r[name].mean(0),np.round(np.array([
              (z['gram'][:,i,0,1]*meta['p']).mean()/np.sqrt(a[0,0]*a[1,1]),a[0,2]/np.sqrt(a[0,0]*a[2,2])]),5),
              f'{lag[i,0]/a[0,0]:.6f}')
    for i,name in enumerate(['IA','IC']):
        site='AC'[i]
        estimate('squared residual '+site+' '+name+'/I',r[name][:,i],r['I'][:,i])
        for kind,x in [('F',r['I'][:,i]-r[name][:,i]),('H',r['Lo'][:,i]-r['Hi'][:,i])]:
            pred=f[kind][:,i]
            label=site+' '+kind
            estimate(label+' observed difference',x)
            estimate(label+' mean observed / predicted',x,pred)
            gain=(x-pred)**2
            estimate(label+' MSE gain over zero',x*x-gain)
            estimate(label+' MSE gain vs outcome mean fit',(x-x.mean())**2-gain)
            if kind=='F':
                estimate(label+' MSE gain vs proportional',(x-f['same'][:,i])**2-gain)
            print('pred mean, MSE ratio to zero, predicted/observed quartile means',pred.mean(),
                  gain.mean()/(x*x).mean(),
                  [(round(pred[t].mean(),6),round(x[t].mean(),6)) for t in np.array_split(np.argsort(pred),4)])
    h=oriented(z['snaps'][:,1],meta)
    a=dict(zip(arms,h[:,:,0].T))
    c=dict(zip(arms,h[:,:,1].T*np.sign(u[:,0,1])))
    for name in ('IA','IC','IAC','T'):
        estimate('8448 A(I)−A('+name+')',a['I']-a[name])
        estimate('8448 sign(C0)*(C(I)−C('+name+'))',c['I']-c[name])
    j=oriented(z['snaps'][:,4],meta)
    vals=dict(zip(arms,j[:,:,0].T))
    for k,sv in [('A>.55',1),('A<−.55',-1)]:
        hit={name:(sv*v>.55).astype(float) for name,v in vals.items()}
        print('10240',k,'counts',[(name,int(hit[name].sum())) for name in arms])
        estimate('10240 S−N '+k,hit['S']-hit['N'])
    for name in ('Hi','Lo'):
        audit=z['audit'][:,arms.index(name)]
        print(name,'share frequency, squared K diff retained, tie frequency',
              audit[:,0].mean()/(END-CUT),audit[:,1].sum()/audit[:,2].sum(),audit[:,3].mean()/(END-CUT))
    if base:
        print('Diagnostic after early excursions at 10240 (selected post-treatment)')
        for name in ('N','S','T','I','IA','IC','IAC','Hi','Lo'):
            print(name,'counts n, bilateral at 16384,32768',
                  [(int(mask.sum()),int(base[0][name][mask].sum()),int(base[1][name][mask].sum())) for mask in
                   (vals[name]<-.55,abs(vals[name])<=.55,vals[name]>.55)])


def transfers(meta,z,y,g):
    paired=(y['N']==0)&(y['S']==0)
    s=oriented(z['warm'][:,:,0],meta)
    same=paired&(s[:,0,0]>0)&(s[:,NAMES.index('S'),0]>0)
    print('32768 transfer at 16384, both closed then',paired.sum(),'and A>0 both',same.sum())
    for name in SWAPS:
        native=name[0]
        delta=g[name]-g[native]
        print(name,'n open',int(g[name].sum()),'gain and loss counts',int((delta>0).sum()),int((delta<0).sum()))
        estimate(name+' minus '+native,delta)
        estimate('  among both closed',delta*paired,paired)
        if name.endswith('_AC'):
            estimate('  among both closed same signs',delta*same,same)
    for role in ('K','raw','mom','O'):
        estimate('S_AC−S_'+role,g['S_AC']-g['S_'+role])
        estimate('N_'+role+'−N_AC',g['N_'+role]-g['N_AC'])


def decisions(s):
    for part,t in [('warm',END),('late',LAST)]:
        for name in ['N','S','T','I','IA','IC','Hi','Lo','M3','M2']:
            item=s[part][:,NAMES.index(name)]
            if name in ('N','S','T'):
                print(t,name,'mean strict correct incl ties scored wrong',item[:,3:5].sum(1).mean(),
                      'mean disagreement N,S first-index / strict three-way',
                      item[:,[5,8,7,10]].mean(0))
        for a,b in [('N','S'),('T','S'),('Hi','Lo'),('IA','IC'),('M3','M2')]:
            ar=s[part]
            estimate(str(t)+' accuracy '+a+'−'+b,ar[:,NAMES.index(a),2]-ar[:,NAMES.index(b),2])
        side=s[part][:,NAMES.index('S')]
        estimate(f'{t} choice disagreement S vs N',side[:,5])
        estimate(f'{t} S correct, N wrong',side[:,6])
        estimate(f'{t} N correct, S wrong',side[:,5]-side[:,6])
    print('Checkpoints, bilateral counts in',*NAMES)
    for t,col in zip(np.r_[TIMES,AFTER],np.concatenate([s['ys'],s['yl'][:,:,:len(NAMES)]],1).transpose(1,0,2)):
        print(t,*((col==0).sum(0)))


def cross(main,s2):
    for t,a,b in zip([END,LAST],main,s2):
        n=len(b['N'])
        print('Second independent continuation at',t,'n',n)
        for name in ALT:
            estimate('within recipe disagreement '+name,(a[name][:n]!=b[name]))
        for name in ['N','T','Hi','IA','M3']:
            ref={'N':'S','T':'S','Hi':'Lo','IA':'I','M3':'M2'}[name]
            difference=a[name][:n]-a[ref][:n]
            second=b[name]-b[ref]
            estimate(name+'−'+ref+' main minus alternate',difference-second)
            estimate(name+' vs '+ref+' crossed disagreement',(a[name][:n]!=b[ref]))
            estimate(name+' vs '+ref+' same-draw disagreement',(a[name][:n]!=a[ref][:n]))


def report(cached=False):
    print('Pointwise 95% intervals, 20000 paired resamples of starts; all endpoints included')
    summary(load('predictions'))
    meta,z,s,y,g=raw('main',cached)
    wedge_status(meta)
    summary_table('main',s,y,g)
    causal(y,g,'main')
    risks(meta,y,g)
    restoration_split(meta,z,y,g)
    displacement(meta,z,NAMES,(y,g))
    transfers(meta,z,y,g)
    decisions(s)
    for kind in KINDS[1:]:
        if not (HERE/(kind+'.npz')).exists():
            continue
        data,other,info,e,h=raw(kind,cached)
        summary_table(kind,info,e,h)
        causal(e,h,kind)
        if kind=='alt':
            risks(data,e,h)
            displacement(data,other,ALT,None)
            cross([y,g],[e,h])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cached',action='store_true')
    report(parser.parse_args().cached)
