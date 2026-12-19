"""Post-outcome test of common-input exceptions and the volume of new strict winners."""
from archive import *
from gauge import ROLES
from report import estimate


def thresholds(x,meta):
    n=len(x)
    w=x.reshape(n,-1,10)
    i=np.arange(n)
    k,p0=meta['k'][:n],meta['p'][:n,None]
    a,b=w[i,:,1-k],w[i,:,k]
    d,e=w[i,:,9-k]-w[i,:,7-k],w[i,:,8+k]-w[i,:,6+k]
    K,C=w[i,:,2+3*k],w[i,:,3+k]
    r,J=w[i,:,5-3*k],w[i,:,4-k]
    p=np.sign(b)
    q=-np.sign(e)
    A,B0,D,E=p*a,p*b,q*d,q*e
    assert np.all((A!=0)&(B0>0)&(E<0))
    tk=-K-C*A/B0
    tj=-r-J*B0/A
    start=np.sign(tk-tj)
    end=np.sign(A*D+B0*E)
    mixed=(A>0)&(D>0)
    window=mixed&(start*end<0)
    both=window|((A<0)&(D>0))
    sole=np.where(mixed,-q*np.where(start!=0,start,end),q)
    result=np.where(both,0,np.where(sole==0,2,sole))
    np.testing.assert_array_equal(result,sides(w))
    simple=np.where((p0*a<0)&(p0*d>0),0,p0)
    missed=simple!=result
    print('checked, old k sign changes, old k readout changes, simple misses, same-sign windows, '
          'window where weak opens first, missed windows',
          result.size,(p0!=p).sum(),(p0!=q).sum(),missed.sum(),window.sum(),
          (window&(start>0)).sum(),(window&missed).sum())
    if window.any():
        y0=(A*D*tj+B0*E*tk)[window]/(A*D+B0*E)[window]
        volume=(np.arctan(y0)-np.arctan(np.minimum(tj,tk)[window]))/(2*np.pi)
        assert (volume>0).all()
        print('first strict interval Gaussian mass quantiles',np.quantile(volume,[0,.05,.5,.95,1]))
    return window.reshape(x.shape[:-1])


def sizes(w):
    y=np.empty((len(w),3))
    for i,v in enumerate(w):
        edges,info=geometry(v)
        sign=edges[1]
        mass=np.diff(np.r_[0,edges[0]])
        y[i]=info[2],min(mass[sign==1].sum(),mass[sign==-1].sum()),info[0]==0
    return y


def compare(y,ref):
    strict,meaningful=y[:,2],y[:,1]>.05
    other=ref[:,1]>.05
    print('strict both, minority >1%, >5%, >10%, mean accuracy, strict gains, >5% gains',
          int(strict.sum()),int((y[:,1]>.01).sum()),int(meaningful.sum()),int((y[:,1]>.10).sum()),
          round(float(y[:,0].mean()),6),int(((strict>0)&(ref[:,2]==0)).sum()),int((meaningful&~other).sum()))
    estimate('  accuracy difference',y[:,0]-ref[:,0])
    estimate('  minority >5% difference',meaningful.astype(float)-other)


def report():
    print('Exploratory. Compare strict winners with a minimum angular mass for each. No training exclusions.')
    q=load('main')
    meta=cohort(load('prefix'),'main')
    w=q['late'][:,-1]
    table={}
    for name in ['N','S','T','I','IA','IC','IAC','Hi','Lo','A']:
        table[name]=sizes(w[:,NAMES.index(name)])
        print(name,'strict, minority >1%, >5%, >10%',int(table[name][:,2].sum()),
              *[(table[name][:,1]>d).sum() for d in (.01,.05,.10)])
    print('Transfer controls')
    mask=thresholds(q['late'][:,:,len(NAMES):],meta)
    for i,name in enumerate(SWAPS):
        print(name,'same-sign windows at last checkpoint',mask[:,-1,i].sum())
        table[name]=sizes(w[:,len(NAMES)+i])
        compare(table[name],table[name[0]])
    g=load('gauge')
    ix=np.searchsorted(q['seed'],g['seed'])
    take=select(meta,ix)
    print('Function-preserving controls')
    mask=thresholds(g['late'],take)
    k=take['k']
    sign=np.sign(take['p']*(q['warm'][ix,NAMES.index('S'),0,1-k]-q['warm'][ix,0,0,1-k]))
    effects={}
    for a,role in enumerate(ROLES):
        difference=[]
        for b,arm in enumerate(('S','N')):
            s=sizes(g['late'][:,-1,a,b])
            print(arm,role,'same-sign windows at last checkpoint',mask[:,-1,a,b].sum())
            ref=table[arm][ix]
            compare(s,ref)
            difference.append(np.column_stack([s[:,0]-ref[:,0],(s[:,1]>.05).astype(float)-(ref[:,1]>.05)]))
        effects[role]=sign[:,None]*(difference[0]-difference[1])/2
    for u,v in [('A','C'),('AC','G'),('clipAC','clipG'),('O','G')]:
        for name,x in zip(['accuracy','minority >5%'],(effects[u]-effects[v]).T):
            estimate('D_'+u+'−D_'+v+' '+name,x)


if __name__=='__main__':
    report()
