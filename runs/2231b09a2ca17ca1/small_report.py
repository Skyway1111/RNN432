"""Forecast and measure intervention contrasts, paired by ordinary prefix."""
from small import *
from paired import Table,display

CONTRASTS = [('P','Q'),('PN','QN'),('NP','NQ'),('A','N'),('AN','N'),('NA','N')]
LABELS = ('MC','normal','static')


def length(w):
    return overlap.widths(w,32)


def slope(w):
    return -((w[...,8:]-w[...,6:8])*w[...,:2]).sum(-1)


def diff(x):
    return np.stack([x[:,RULES.index(a)]-x[:,RULES.index(b)] for a,b in CONTRASTS],1)


def main(repeat=False):
    cohort=load(ROOT/'tiny_start.npz')
    f=load(ROOT/'tiny_pred.npz')
    z=load(ROOT/('tiny_repeat.npz' if repeat else 'tiny_post.npz'))
    n=len(z['seed'])
    t=Table(n,BOOT)
    use=cohort['keep']
    np.testing.assert_array_equal(z['seed'],cohort['seeds'][use][:n])
    np.testing.assert_array_equal(f['rules'],RULES)
    init=cohort['start'][use][:n,0]
    err=z['error'][:,:,-1]
    w=z['st'][:,:,-1,0]
    width=length(w)
    pe=[f[key+'error'][:n,:,-1] for key in ('','normal_','static_')]
    pw=[f[key+'w'][:n,:,-1] for key in ('','normal_','static_')]
    ix=RULES.index
    e=err.sum(-1)
    print('P1 n2', 'repeat' if repeat else 'main', 'n',n,'eligible',use.sum(),'of',len(use),'indices',z['seed'][0],z['seed'][-1])
    print('orientation loss steps',z['losses'].sum(),'sign-disjoint steps',z['disjoint'].sum())
    print('forecast fallbacks',*(int((~f[key+'valid'][:n]).sum()) for key in ('','normal_','static_')),
          'max clamp frequency',f['clip'][:n].max())
    print('arm  mean risk, positive and negative; estimated MC Gaussian static total; mean ratio Eabs/RMS; final slope; width movement; R-step norm; vR mean')
    for i,arm in enumerate(RULES):
        sd=np.sqrt(z['center2'][:,i,-1])
        q=[e[:,i].mean(),*err[:,i].mean(0),*[x[:,i].sum(1).mean() for x in pe],
           (4*np.pi*err[:,i]/sd).mean(),slope(w[:,i]).mean(),(width[:,i]-length(init)).mean(),
           np.linalg.norm(w[:,i,2:6]-init[:,2:6],axis=1).mean(),z['st'][:,i,-1,2,2:6].mean()]
        print(f'{arm:4}',' '.join(f'{k:.8g}' for k in q))
    for a,b,lo,hi in [('AN','N',-np.inf,.50),('D','N',1.10,np.inf),('NA','N',1,np.inf),
                      ('A','N',.4,.70),('AN-','N-',-np.inf,.05),('AN+','N+',.35,np.inf),
                      ('A-','AN-',5,np.inf)]:
        t.ratio(f'risk {a}/{b}',e[:,ix(a)],e[:,ix(b)],lo,hi)
        t.add(f'fraction starts {a} better {b}',e[:,ix(a)]<e[:,ix(b)])
    t.add('slope A vs N',slope(w[:,ix('A')])-slope(w[:,ix('N')]),15)
    t.add('width AN vs N',width[:,ix('AN')]-width[:,ix('N')],.03)
    sign=np.array([1,-1])
    for i,name in enumerate(('P Q','PN QN','NP NQ')):
        t.add('risk sign-selective '+name,diff(err)[:,i]*sign,
              .00002 if i==2 else -np.inf,[-.0001,-.00014,np.inf][i])
        t.add('width sign-selective '+name,diff(width)[:,i]*sign,
              .05 if i==0 else -np.inf,-.02 if i==2 else np.inf)
    for i,name in enumerate(RULES):
        if i<5:t.ratio('predicted/actual risk '+name,pe[0][:,i],err[:,i],.75,1.25)
        t.ratio('predicted/actual center square '+name,f['center2'][:n,i,-1],z['center2'][:,i,-1])
    for which,actual,start,predicted,gate in [
        ('W',w,init,pw,.05),('width',width,length(init),[length(p) for p in pw],.12),
        ('R',w[:,:,2:6],init[:,2:6],[p[:,:,2:6] for p in pw],np.inf)]:
        a=diff(actual)
        est=[diff(p) for p in predicted]
        for j,(label,p) in enumerate(zip(LABELS,predicted)):
            t.ratio(which+' / persistence '+label,(p-actual)**2,(actual-start[:,None])**2,upper=gate if j==0 else np.inf)
            t.ratio(which+' contrasts / zero '+label,(est[j]-a)**2,a*a,upper=.45 if j==0 and which=='width' else np.inf)
        t.ratio(which+' contrasts vs Gaussian',(est[0]-a)**2,(est[1]-a)**2,upper=1 if which=='width' else np.inf)
        # Recompute leave-one-out baseline in every bootstrap draw.
        mse=t.w@((est[0]-a)**2).reshape(n,-1).mean(1)
        flat=a.reshape(n,-1)
        loo=(t.w@(flat*flat).mean(1)-((t.w@flat)**2).mean(1))*(n/(n-1))**2
        display(which+' contrasts vs leave-one-out mean',mse/loo,upper=1 if which=='width' else np.inf)
        if which=='width':
            for j,(u,v) in enumerate(CONTRASTS):
                t.ratio(f'width {u} {v} vs zero',(est[0][:,j]-a[:,j])**2,a[:,j]**2)
    for j,p in enumerate(pe):
        mse=((t.w@(p-err).reshape(n,-1))**2).mean(1)
        if not j: base=mse
        else: display('MSE of 34 arm-sign means MC/'+LABELS[j],base/mse,upper=.4)
        t.ratio('individual risk / iid persistence '+LABELS[j],(p-err)**2,(err-err[:,:1])**2)
    t.report()
    if not repeat:
        for j,tap in enumerate(TAPS):
            qm=z['error'][:,:,j].sum(-1).mean(0)
            pe0=f['error'][:,:,j].sum(-1).mean(0)
            print('tap',tap,'actual and projected MC average risk',' '.join(f'{a:.6g}/{b:.6g}' for a,b in zip(qm,pe0)))
        for a,b in [('AN','N'),('AN-','N-'),('NA','N'),('A','N')]:
            r=e[:,ix(a)]/e[:,ix(b)]
            print('exceptions',a,b,'ratio q0/10/50/90/100',np.quantile(r,[0,.1,.5,.9,1]),'worst start',z['seed'][r.argmax()])


if __name__=='__main__':
    main()
    main(True)
