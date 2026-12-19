"""Pair opposite final-rank orders without changing the frequency of any single sign cube."""
from functools import lru_cache
import time
import numpy as np
from scipy.special import ndtri

from cube import Cube,split
from study import CORE,N,load,key,ROOT


@lru_cache(8)
def strata(seed,n,task='P'):
    # Each of 3 equally probable strata, both prefix assignments and reflected final magnitudes.
    u=np.random.default_rng(seed).random((3,5,n))
    blocks=[]
    for mode,(m,x,y,w,p) in enumerate(u):
        m=m**(1/3)
        if mode==0:
            big,small=np.maximum(x,y)*m,np.minimum(x,y)*m
            l=h=m
        else:
            big=m
            t=(np.sqrt(x) if mode==1 else 1-np.sqrt(x))/2
            small=m*(np.where(w<.5,t*y,1-t*y) if mode==1 else t+(1-2*t)*y)
            l,h=m*t,m*(1-t)
        ux=np.stack([np.stack([a,b,v],axis=-1) for a,b in ((big,small),(small,big)) for v in (l,h)])
        blocks.append(ux)
    z=np.stack(blocks).reshape(-1,3)
    return Cube(ndtri(.5+.5*z),task)


FIELDS='S acc T demand F S_last S_other S_unpaired S_cross S_low S_high S16 acc_last acc_other acc_cross T_last T_other D_last D_other F_last F_other Tsel_last Tsel_other'.split()


def measure(c,w,rows):
    z,last,h,q=c.forward(w)
    m,t,d,l=c.geometry(z)
    s=((m>0)&(m/2+l>0)).all(0).reshape(3,2,2,-1)
    f=((m[::2]+m[1::2])>0).all(0).reshape(3,2,2,-1)
    acc=(z.argmax(2)==c.win).mean(0).reshape(3,2,2,-1)
    t,d=[v.reshape(3,2,2,-1) for v in (t,d)]
    o=split(w)[2]
    row=np.einsum('smd,sm->md',last,c.s)*(o[c.B]-o[c.C])/8
    sel=row[:,rows].sum(1).reshape(t.shape)
    def stats(v):
        return [v[0].mean(),v[1:].mean()]
    return np.array([s.mean(),acc.mean(),t.mean(),d.mean(),f.mean(),*stats(s),s[1].mean(),
                     s[2].mean(),s[2,:,0].mean(),s[2,:,1].mean(),s[2].all(1).mean(),
                     *stats(acc),acc[2].mean(),*stats(t),*stats(d),*stats(f),*stats(sel)])


def run(count):
    from report import Boot
    pre=load('prefix')
    main=load('primary')
    c=strata(1790302,256)
    t=time.process_time()
    for d in CORE:
        q=key(d)
        def observe(tag):
            values=[]
            for i in range(count):
                w=main[q+tag][i]
                if tag=='base':
                    w=w[4]
                elif w.ndim==2:
                    w=w[2]
                values.append(measure(c,w,pre[q+'mask'][i,0]))
            return np.stack(values)
        b=Boot(count,1791000)
        print('development d',d,*FIELDS)
        plain=observe('base')
        print('plain',*np.round(plain.mean(0),5))
        for arm in 'HLDXvj':
            z=observe(arm+'+')-observe(arm+'-')
            print(arm,*np.round(z.mean(0),5))
            if arm in 'HD':
                for name in ('S','S_last','S_other','S_cross','S16','acc_last','acc_other','T_last','T_other'):
                    b.report(name,z[:,FIELDS.index(name)])
        print('cpu',time.process_time()-t)


if __name__=='__main__':
    import sys
    run(int(sys.argv[1]))
