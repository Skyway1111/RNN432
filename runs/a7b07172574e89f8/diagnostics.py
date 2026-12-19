"""Natural incidence and tests conditional on the actual pre-update state."""
from metrics import *
from paths import *
from theory import qpair,impulses,zero_pressure,Z,R

def incidence(base,blind,obs):
    u=base['u']
    v=base['take']
    print('\nScreen n U, all prefixes, aligned, first, qualifying, earlier L/D crossings before first')
    for mask in (u,~u,np.ones(len(u),bool)):
        print(mask.sum(),base['aligned'][mask].sum(),base['stop'][mask].sum(),v[mask].sum(),
              base['previous'][mask&v].sum(0))
    excluded=(base['stop']>0)&~v
    print('aligned negative entries failing initial eligibility, seeds and oriented weights',
          base['seed'][excluded],base['z'][excluded,0])
    np.testing.assert_array_equal(base['seed'][u],blind['seed'])
    np.testing.assert_array_equal(base['seed'][v],obs['seed'])
    z=u&v
    assert np.array_equal(blind['at'][v[u]],base['z'][z,0])
    assert np.array_equal(blind['w'][v[u]],obs['w'][u[v],0,7])
    assert np.array_equal(blind['seen'][v[u]],obs['seen'][u[v],0])
    print('Unselected cut, critical visits and endpoint equal independent S replay',z.sum())
    t=base['t'][v]
    quantiles('S age at first entrance',t)
    print('Unselected step 1536..16384. Weak means A<0<B,D,E,J<0, |AD|<=.10, −BE>20, |AC|<.05B')
    panel=Panel(blind['seed'])
    aligned=base['aligned'][u]
    a0=base['base'][u,0,A]
    entered=blind['cuts'][:,0]>0
    for name,test in [('aligned',aligned),('already negative',a0<0),('new entry',entered),
                      ('never negative',(a0>=0)&~entered),('no new entry',~entered),
                      ('qualifies S',v[u])]:
        panel.value(name,test)
    panel.value('no entry conditional aligned',~entered,aligned)
    for group,mask in [('any U',True),('U aligned',aligned)]:
        for origin in ('seen','interval'):
            data=blind[origin]
            print(group,origin,'counts',data[np.broadcast_to(mask,len(data))].sum(0))
            for k,name in enumerate(('adverse','weak','near L*','near L* weak','between L* and 0 weak')):
                panel.value(group+' '+origin+' '+name,data[:,k],mask)
    score=decisions(blind['w'],base['p'][u])
    minority('U at W',panel,score)
    for name,mask in [('all',np.ones(len(u[u]),bool)),('aligned',aligned),('no new entry',~entered),
                      ('aligned entered',aligned&entered),('aligned no entrance',aligned&~entered),('S',v[u])]:
        print('U',name,'n',mask.sum(),'mean',score[mask].mean(0))
        panel.value('U '+name+' Y',score[:,0],mask)
    print('S term starts no L/D crossings, entrances, later sustained are assessed below')
    print('S visited through W suffix 10/11',obs['seen'].sum(0))

def local(base,obs):
    r=obs['entry']
    s=r[:,6:30].reshape(-1,3,8)
    w,m,v=s.transpose(1,2,0)
    a,b,c,k,l,j,d,e=w
    g=r[:,30:38].T
    seed,stage,t,length,censored,pre=r[:,:6].T
    start=base['t'][np.searchsorted(base['seed'],seed)]
    valid=t<start+H
    print('\nS entry counts all, valid update, pre-route/thru onset, first, single-state, sustained, right censored, no next update')
    print(len(r),valid.sum(),pre.sum(),(start==t).sum(),(length==1).sum(),(length>=64).sum(),censored.sum(),(~valid).sum())
    weak=(a<0)&(b>0)&(d<0)&(e<0)&(j<0)&(abs(a*d)<=.1)&(-b*e>20)&(abs(a*c)<.05*b)
    crit=weak&((abs(l-STAR)<.1)|((l>STAR)&(l<0)))
    panel=Panel(obs['seed'])
    share=panel.value('S start with weak entry near L* or between it and 0',np.isin(obs['seed'],seed[crit]))
    if 'seenH' in obs:
        hits=(obs['seenH'][:,:,[3,4]]>0).any((1,2))
        assert (hits|~np.isin(obs['seed'],seed[crit])).all()
        share=panel.value('S start visiting weak critical region by H',hits)
    bound('P1 distinct S weak critical visit by H',share,'>',.30)
    print('S weak pre entries, near STAR, between, near STAR first, nonnegative L first, root sign differs',
          (weak&(pre>0)).sum(),(weak&(abs(l-STAR)<.1)).sum(),(weak&(l>STAR)&(l<0)).sum(),
          ((t==start)&(abs(l-STAR)<.1)).sum(),((t==start)&(l>=0)).sum(),(crit&(l>STAR)&(l<0)).sum())
    quantiles('S L at first',l[start==t])
    quantiles('S first depth',-a[start==t])
    quantiles('|AD| before threshold',abs(a[pre>0]*d[pre>0]))
    quantiles('AD and sign scale first',a[start==t]*d[start==t])
    q,u=qpair(l)
    alt=np.where(l<0,-abs(u),abs(u))
    ug=u+(-a*d)*(1+l*(np.pi/2+np.arctan(l)))/(8*np.pi)
    finite=moments(w.T,True)[0].T
    prop=np.array([-d*q+c*np.log(2)/(2*np.pi*b),-a*d*u,-a*q])
    fs=finite[[A,L,D]]
    real=g[[A,L,D]]
    def movement(gg):
        lr=eta(t)
        f=(.9*m[[A,L,D]]+.1*gg)/(np.sqrt((.999*v[[A,L,D]]+.001*gg**2)/(1-.999**(t+1)))+1e-8)
        return (1-.001*lr)*w[[A,L,D]]-lr*np.array([[1],[1],[2]])*f/(1-.9**(t+1))
    obs_next=r[:,38:41].T
    projected=movement(prop)
    full=movement(fs)
    inert=movement(0.)
    actual=(obs_next-w[[A,L,D]])
    print('max recovered update error',abs(movement(real)-obs_next)[:,valid].max())
    for title,x in [('first',start==t),('pre',pre==1),('all',np.ones(len(t),bool)),
                    ('nearSTAR',abs(l-STAR)<.10),('disputed',(l>STAR)&(l<0))]:
        use=valid&x
        if not use.any(): continue
        pp=Panel(seed[use])
        print('Conditional diagnostic',title,'n',use.sum(),'nonweak',(~weak&use).sum(),'zero L gradient',(use&(g[L]==0)).sum())
        for y,pred in [('Q',prop),('polar',fs)]:
            print(y,'A,L,D gradient sign',((pred*real)[:,use]>0).mean(1),
                  'abs median',np.median(abs(pred-real)[:,use],1))
        qhit=(prop[1]*g[L]>0)[use]
        zhit=((-a*d*alt)*g[L]>0)[use]
        print('zero, linear negative-side, root using field L',zhit.mean(),
              ((-a*d*ug*g[L]>0)[use]).mean(),(finite[L]*g[L]>0)[use].mean())
        gain=pp.value('Qprime minus zero sign hit',qhit.astype(float)-zhit)
        for name,y in [('Q',projected),('finite',full),('inertia',inert)]:
            print(name,'A,L,D next movement sign',(((y-w[[A,L,D]])*actual)[:,use]>0).mean(1),
                  'abs median',np.median(abs(y-obs_next)[:,use],1),'A rebound sign',np.mean((y[0]*obs_next[0])[use]>0))
        if title=='pre':
            bound('P1 Qprime gain vs zero',gain,'>',.05)
            val=pp.med('pre shock next A median error',abs((projected[0]-obs_next[0])[use]))
            bound('P1 next A error',val,'<',.005)
            print('other L drift thresholds, sign success')
            for root in (-1.,-.75,-.55,STAR,-.35,-.25,0.,.25,1.):
                print(root,((-a*d*(l-root)*g[L]>0)[use]).mean())
            zz=-a*d*g[L]
            grid=np.arange(-1,.251,.005)
            hits=np.array([((l[use]-val)*zz[use]>0).mean() for val in grid])
            print('optimistic fitted root',grid[hits.argmax()],hits.max())
        if title=='all':
            enough=use&((start+H-t)>=63)
            for name,flag in [('L>1',l>1),('D>0',d>0),('D(L-1)<0',d*(l-1)<0),('C>0',c>0),
                              ('Q next A negative',projected[0]<0),('inert A negative',inert[0]<0)]:
                print(name,'n predicts sustain64, TP FP FN',*(int(z.sum()) for z in
                     (enough&flag,enough&flag&(length>=64),enough&flag&(length<64),enough&~flag&(length>=64))))
