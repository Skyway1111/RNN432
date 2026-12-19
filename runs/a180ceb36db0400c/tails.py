"""Additional paired samples to check high-variance models, especially s2."""
import sys
import numpy as np

from energy import data,dot
from grids import tables
from model import END,anchors,forward,lookup,norm2,substitutions,weights
from products import fmt


def sample(w,table,x,y):
    f = forward(w,x)
    g = lookup(table,x)[1]
    _,_,a = anchors(substitutions(w,y,x))
    r = f-g
    return np.column_stack([norm2(f),dot(r,f-a),dot(f,f-a),norm2(r),(x>0).sum(1),
                            f.argmin(1),f.argmax(1)!=g.argmax(1)])


def run(name,t,b):
    w = weights(name,t)
    table = tables(10,name,t)['G']
    z = []
    for seed in range(967231,967235):
        p = np.concatenate([sample(w,table,x,y) for x,y in data(seed,10,b)])
        z.append(p)
        print('replicate',name,t,seed,len(p),fmt(p[:,1],p[:,0]),fmt(p[:,2],p[:,0]))
    e,u,a,r,sign,loser,flip = np.concatenate(z).T
    print('combined',name,t,len(e),'V>2',fmt(u,e),'noCV',fmt(a,e),'paired delta',fmt(u-a,e),
          'table residual',fmt(r,e),'excess',fmt(r-u,e))
    for label,mask in [('highest1%',e>=np.quantile(e,.99)),('highest0.1%',e>=np.quantile(e,.999)),
                       ('atMost1positive',sign<=1),('atLeast9positive',sign>=9)]:
        print('  stratum',label,'N',mask.sum(),'shares of total and residual, flip rate',
              round((mask@e)/e.sum(),6),round((mask@r)/r.sum(),6),fmt(flip[mask]))
    j = np.bincount(loser.astype(int),weights=e,minlength=10)
    print('  total and squared-residual shares by position of lowest score')
    print(' ',np.round(j/e.sum(),5))
    print(' ',np.round(np.bincount(loser.astype(int),weights=r,minlength=10)/r.sum(),5),flush=True)
    share = u.mean()/e.mean()
    return share+(u-share*e)/e.mean()


if __name__=='__main__':
    b = int(sys.argv[1])
    a = run('s2',65536,b)
    c = run('s2',131072,b)
    print('s2 V>2 change 65536 to 131072',fmt(c-a))
    for name in ('s2','s4','example'):
        run(name,END,b)
