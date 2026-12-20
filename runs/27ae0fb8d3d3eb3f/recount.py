"""Independent CPU float64 forward and first-principles recount of all registered outcomes."""
import sys
from time import monotonic
import numpy as np
from spec import *
from panel import panel

def run(x,w):
    x = x.reshape(-1,10)
    h = np.zeros((len(x),16))
    for column in x.T:
        h = h@w[16:272].reshape(16,16).T
        h += np.outer(column,w[:16])
        np.maximum(h,0,out=h)
    return h@w[272:].reshape(10,16).T

def count(w,Q,y):
    z = run(Q,w)
    pred = z.argmax(1)
    best = z[np.arange(len(z)),pred]
    tied = (z==best[:,None]).sum(1)>1
    hit = ((pred==y.ravel())&~tied).reshape(-1,4).all(1)
    return hit.mean(),int(tied.sum())

def audit(age,j,rep,n):
    tic = monotonic()
    # Directly enumerate the arms in each contrast, independent of the score routine.
    W = read(file('live',j,age,rep))['w']
    V = read(file('test',j,age,rep))['scores']
    names = {0:('D','T','M','S'),128:('N','D','T','M','pM','d','t','eD','eT'),
             512:('M','D'),2560:('M','D')} if age==65536 else {0:('D','T','M')}
    from score import METRICS
    total,ties,ordinary = 0,0,0
    for i in range(n):
        x,y,z = panel(START+4000+rep*1000+j*GROUP+i,NQ,NI)
        # Recover all labels and the roles of the high and low draws directly.
        np.testing.assert_array_equal(np.argsort(x,axis=-1)[:,:,-2],y)
        assert (x[:,0,9:]>x[:,0,:9]).all() and (x[:,1,9]<np.sort(x[:,1,:9],axis=1)[:,-2]).all()
        assert (x[:,:2,:9]==x[:,:1,:9]).all() and (x[:,2:,:9]==x[:,2:3,:9]).all()
        assert (x[:,0,:9]!=x[:,2,:9]).sum(1).min()==2
        for time,arms in names.items():
            k = GRID.index(time)
            for arm in arms:
                a = ARMS.index(arm)
                value,nt = count(W[i,k,a].astype(float),x,y)
                assert value==V[i,k,a,METRICS.index('Y')],(age,j,i,k,arm,value,V[i,k,a,0])
                total += 1
                ties += nt
            if time==128:
                label = np.argpartition(z,-2,axis=-1)[:,-2]
                high = z[:,-1]==np.max(z,axis=1)
                ref = None
                for arm in ('N','M'):
                    a = ARMS.index(arm)
                    choice = run(z,W[i,k,a].astype(float)).argmax(1)
                    if ref is None:
                        ref = choice
                    good = choice==label
                    wrong = (~good)&(ref!=label)&(ref!=choice)
                    for key,value in [('acc',good.mean()),('H',good[high].mean()),('wrong',wrong.mean())]:
                        assert abs(value-V[i,k,a,METRICS.index(key)])<1e-14
                        ordinary += 1
    print('direct',age,j,rep,'Y arms, iid metrics, tied cells',total,ordinary,ties,'s',round(monotonic()-tic,2))

if __name__=='__main__':
    rep,n = map(int,sys.argv[1:])
    for age in (65536,16384):
        for j in range(COUNT//GROUP if n==GROUP else 1):
            audit(age,j,rep,n)
