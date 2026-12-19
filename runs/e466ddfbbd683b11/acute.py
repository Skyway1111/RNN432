"""Acute on- and off-panel checks at the fork, and exact functional symmetries."""
import sys
import numpy as np

from engine import LIB,WIDTHS,SIGNS,ROOT,CACHE,pack,iid,derivative,evolve
from study import N,CORE,key,FORK,TRUE,digest,load,direction,calib,SEED
from cube import panel,Cube,split


def contrasts(w,x):
    d=len(split(w)[0])
    sl=slice(d,d*(d+1))
    t,m=np.zeros((2,w.size),np.float32)
    LIB.bottleneck(d,x.shape[1],w,x,t,m)
    g,v,late=derivative(w,x)
    return np.stack([g,t,late,m])[:,sl].astype(float)


def cosine(grad,u):
    norm=np.linalg.norm(grad,axis=1)*np.linalg.norm(u)
    return np.divide(grad@u,norm,out=np.zeros(len(grad)),where=norm>0)


def geometry(c,w):
    z=c.forward(w)[0]
    m,t,d,l=c.geometry(z)
    ce=np.logaddexp(0,np.logaddexp(-m,-m/2-l)).mean()
    return np.array([-ce,t.mean(),(np.arctan((t-d)/.2)/.2).mean(),(t>d).mean()])


def item(pre,i,d,c,raw,y):
    q=key(d)
    state=pre[q+'state'][i]
    mask=pre[q+'mask'][i]
    w=state[0]
    common,lg=evolve(state,FORK,y,[FORK+1])
    check=contrasts(w,raw)
    train=contrasts(w,calib('P','D')[0])
    train[0]=contrasts(w,y[0])[0]
    val=[]
    for arm in 'HLADXv':
        ref={'v':'L','X':'H','D':'H'}.get(arm,arm)
        support=np.isin(np.arange(d),mask['HLA'.index(ref)]).repeat(d)
        moves=[]
        for a in (-1.,1.):
            new,log=evolve(state,FORK,y,[FORK+1],rows=mask['HLA'.index(ref)],
                    dose=lg[:,0]*(a*.5),pulse=calib('P',arm)[:1],target=arm in 'DXv')
            moves.append(new[0,0].astype(float))
        impulse=(moves[1]-moves[0])/2
        assert not impulse[:d].any() and not impulse[d*(d+1):].any()
        delta=impulse[d:d*(d+1)]
        assert not delta[~support].any()
        t=cosine(train[:,support],delta[support])
        h=cosine(check[:,support],delta[support])
        actual=(geometry(c,moves[1])-geometry(c,moves[0]))/2
        linear=check@delta
        val.append(np.r_[t,h,linear,actual])
    return np.array(val)


def gauges(w,seed,x):
    """Function-level quantities under hidden-coordinate relabeling and powers of two."""
    a,r,o=split(w)
    gen=np.random.default_rng(seed)
    d=len(a)
    p=gen.permutation(d)
    s=2.**gen.integers(-3,4,d)
    a1,r1,o1=s*a[p],r[p][:,p]*s[:,None]/s,o[:,p]/s
    w1=np.r_[a1,r1.ravel(),o1.ravel()]
    first,t1,q1=x.lin(w)
    second,t2,q2=x.lin(w1)
    z0,z1=[x.forward(u)[0] for u in (w,w1)]
    values=x.measure(z0)[0]
    alt=x.measure(z1)[0]
    err=np.max(np.abs(np.array(list(values.values()))-np.array(list(alt.values()))))
    return np.array([abs(z0-z1).max(),err,abs(first[p]-second).max(),abs(q1[p]-q2).max(),
                     abs(t1[p][:,p]/s[:,None]*s-t2).max()])


def audit(pre,main,n):
    x=panel(1790100,2048)
    raw=pack((x[None]*SIGNS[:,None]).reshape(1,-1,3),'P')[0]
    c=Cube(x,'P')
    result=[]
    g=[]
    for i in range(n):
        # Same first actual batch as the suffix. No future information used in the edit.
        y=iid(SEED+i+1000,FORK+1,'P')[-1:]
        result.append([item(pre,i,d,c,raw,y) for d in CORE])
        if i<16:
            g.extend([gauges(main[key(d)+'base'][i,4],1790200+i,c) for d in CORE])
    return dict(acute=np.array(result),sym=np.array(g))


def report(a):
    import report as rep
    g=a['sym']
    print('Power-of-two reciprocal hidden rescaling plus permutation on',len(g),'models.')
    print('Max deviations: logits, metrics, T_i, switches, mapped late gradients',np.max(g,0))
    assert g.max()<1e-10
    effects=a['acute'].mean(1)
    b=rep.Boot(len(effects),1791002)
    print('Acute ± first update at 2048. Gradient cosines on selected R rows.')
    print('Batch descent, design T, design late T, design bottleneck, then same four on 1790100;')
    print('independent linear effect on -CE, T, late T, bottleneck then observed -CE, T, bottleneck, S.')
    for j,arm in enumerate('HLADXv'):
        v=effects[:,j]
        rep.raw(arm,v.mean(0))
        for z,k in zip(('CE descent','T','bottleneck'),(4,5,7)):
            b.report(arm+' off-panel cosine '+z,v[:,k])
            b.report(arm+' off-panel |cos| '+z,abs(v[:,k]))
        for z,k in zip(('-CE','T','bottleneck','S'),range(12,16)):
            b.report(arm+' acute half effect '+z,v[:,k])
        print(arm,'mean absolute linear error -CE T bottleneck',abs(v[:,[8,9,11]]-v[:,12:15]).mean(0))


if __name__=='__main__':
    if '--pilot' in sys.argv:
        z=[]
        for k in ('prefix','primary'):
            with np.load(CACHE/f'fixture_{k}.npz') as f:
                z.append({k:v[None] for k,v in f.items()})
        result=audit(*z,1)
        print('acute test shape',result['acute'].shape,'symmetry check',result['sym'].max())
    elif '--run' in sys.argv:
        result=audit(load('prefix'),load('primary'),N)
        np.savez_compressed(ROOT/'acute.npz',**result)
        print('acute',digest(result))
    else:
        report(load('acute'))

