"""Effect of finite sample spaces. All interventions use that product's own projection."""
import sys
import numpy as np
from model import END,NAMES,STOPS,weights
from products import fmt,inversion,label_mass,products,tail


def report(n,q,t,name,z,detailed=False,group=None):
    e = z[:,:n+1]
    v = e @ inversion(n,q)
    d = e.sum(1)
    raw = e[:,3:].sum(1)
    corrected = e @ tail(n,q)
    err = np.max(abs(corrected-v[:,3:].sum(1)))/d.mean()
    assert err<1e-10
    if group is None:
        print('product',n,q,name,t,len(d),fmt(d),fmt(raw,d),fmt(corrected,d),
              fmt(raw,corrected),fmt(v[:,3],d),fmt(v[:,4:].sum(1),d),
              'panel fractions',*(fmt(u,r) for u,r in zip(np.split(corrected,2),np.split(d,2))))
    else:
        def mean_ratio(x,y):
            den = y.mean(1,keepdims=True)
            mu = x.mean(1,keepdims=True)/den
            return fmt((mu+(x-mu*y)/den).mean(0))
        total = group.sum(-1)
        raw = group[:,:,3:].sum(-1)
        corr = group @ tail(n,q)
        third = group @ inversion(n,q)[:,3]
        print('product',n,q,name,t,len(d),'equal-weight in-network ratios',
              mean_ratio(raw,total),mean_ratio(corr,total),mean_ratio(raw,corr),
              mean_ratio(third,total),mean_ratio(corr-third,total))
    if detailed:
        print('  normalized raw',*(fmt(u,d) for u in e.T))
        print('  normalized inv',*(fmt(u,d) for u in v.T),
              'max abs aggregate delta over mean energy',err)
    if z.shape[1]>n+1:
        base,pair,triple,rot,flip,cf,cg,ch = z[:,n+1:n+9].T
        print('  behavior',*(fmt(u) for u in (base,pair,triple,rot,flip,cf,cg,ch,
                                              base-pair,rot-pair,triple-pair)),
              'recover',fmt(triple-pair,base-pair) if abs((base-pair).mean())>1e-5 else 'undefined')
        if n==3:
            assert np.array_equal(base,triple)
            print('  exact F tie, near P2 tie',fmt(z[:,-2]),fmt(z[:,-1]))
    sys.stdout.flush()


def series(n,q,t,count):
    names = NAMES if n==10 and t==END else NAMES[:5]
    seeds = [s+10*n+q for s in (966800,967000)]
    print('products PCG64',n,q,t,seeds,'per panel',count,'forward rows/model',2*count*q**n)
    compute = [weights(name,t,n) for name in names]
    data = [products(compute,n,q,count,s,labels=t==END) for s in seeds]
    out = np.concatenate([v for v,_ in data],axis=1)
    if t==END:
        print('exact label fractions 1 2 >2',*(label_mass(n)/(1-1/n)))
        report(n,q,t,'label',np.concatenate([a for _,a in data]),True)
    for name,z in zip(names,out):
        report(n,q,t,name,z,t==END)
    if n==10 and t==END:
        report(n,q,t,'heldout_equal',out[2:].mean(0),group=out[2:,:,:n+1])


if __name__=='__main__':
    print('SE by iid product, paired models share sites. No clipping of inverted energy')
    print('product n q model t N total raw>2/total inv>2/total raw>2/inv>2 inv3/total inv>3/total panels')
    print('behavior acc_F acc_P2 acc_P3 acc_rot flip2 CE_F CE2 CE3 F-P2 rot-P2 P3-P2 recovery=(P3-P2)/(F-P2)')
    for n in map(int,sys.argv[1:]):
        if n==10:
            for t in STOPS[:-1]:
                series(n,2,t,128)
            for q,b in ((2,1024),(3,128),(4,12)):
                series(n,q,END,b)
        else:
            for q,b in ((2,16384),(4,4096),(32,128)):
                series(n,q,END,b)
