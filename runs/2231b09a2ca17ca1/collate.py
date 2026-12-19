"""Condense held endpoints and measurements. The training stream is reproducible by group."""
from cohort import *

ORIGINAL = ('main','select')


def combine(kind,repeat):
    n=128 if repeat else COUNT
    suffix='_rep' if repeat else '_res'
    collect = [load(file(kind+suffix,g)) for g in range(0,n,GROUP)]
    together={}
    for k in collect[0]:
        if k in ('arms','keys','steps','selected'):
            together[k]=collect[0][k]
            for q in collect:np.testing.assert_array_equal(q[k],together[k])
        else:
            together[k]=np.concatenate([q[k] for q in collect])
    print(kind,suffix,'shape',together['data'].shape,'finite',np.isfinite(together['data']).all())
    put(ROOT/(kind+suffix+'.npz'),**together)


def endpoints(kind):
    grid=(512,1024)
    early,stop,rows,probes,masks0=[],[],[],[],[]
    for g in range(0,COUNT,GROUP):
        d=load(file(kind,g))
        np.testing.assert_array_equal(d['arms'],SETS[PLAN.index(kind)])
        np.testing.assert_array_equal(d['mask'],panel(g))
        early.append(d['w'][:,:,[list(d['steps']).index(k) for k in grid]])
        stop.append(d['w'][:,:,-1])
        rows.append(d['stats'])
        probes.append(d['x'])
        masks0.append(d['mask'])
    stats=np.concatenate(rows)
    for j,arm in enumerate(d['arms']):
        if '/' in arm:
            target=list(d['arms']).index(arm.split('/')[1])
            orig,base=stats[:,j,:,:2],stats[:,target,:,:2]
            print(kind,arm,'max relative discrepancy cumulative step power and L1 by anchor',np.max(abs(orig/base-1),axis=(0,1)))
    x=np.concatenate(probes)
    print(kind,'unique Gaussian probes',len(np.unique(x.reshape(-1,10),axis=0)),'of',x.size//10)
    put(ROOT/(kind+'_early.npz'),arms=d['arms'],steps=grid,mask=np.concatenate(masks0),w=np.concatenate(early))
    put(ROOT/(kind+'_end.npz'),arms=d['arms'],steps=d['steps'],x=x,stats=stats,w=np.concatenate(stop))


if __name__=='__main__':
    kind,mode=sys.argv[1:3]
    if mode=='end':endpoints(kind)
    else:combine(kind,mode=='repeat')
