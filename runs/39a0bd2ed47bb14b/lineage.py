"""Exploratory denominator check over every directed nonself edge, without conditioning on selected sites."""
from az.zoo import initialize,flat
from common import run,unpack,F,HERE,digest
from features import path
from force import design
from pack import load,TOTAL
from study import Draw
import numpy as np
import sys

TIMES = (0,4096,8192)
RULES = ('increment','binary','token','running','input','path','uniform')
X,D = design(1024,1711090)
H = X[:,:9].clip(min=0)
TARGET = np.stack((D,D>0,H,np.maximum.accumulate(H,1)),2).reshape(-1,4)
TARGET /= np.linalg.norm(TARGET,axis=0)
OFF = ~np.eye(16,dtype=bool)


def predict(w):
    a,r,_ = unpack(w)
    h = run(w,X[:,:9],True).reshape(-1,16)
    cos = TARGET.T@h/np.linalg.norm(h,axis=0).clip(min=1e-30)
    val = np.vstack([cos,a,np.linalg.norm(path(w)*OFF,axis=0)])
    eligible = a>0
    assert eligible.any()
    ids = np.where(eligible,val,-np.inf).argmax(1)
    return np.vstack((np.eye(16)[ids],eligible/eligible.sum()))


def forecasts(n):
    z = load(HERE/'prefix.npz',['early','w'])
    w = np.stack([np.stack([flat(initialize(i)) for i in range(F,F+n)]),
                  z['early'][:n],z['w'][:n,0]],1)
    p = np.array([[predict(row) for row in seq] for seq in w])
    np.testing.assert_allclose(p.sum(-1),1.)
    signs = w[:,:,16:272].reshape(n,len(TIMES),16,16)<0
    return p,signs,w


def report():
    d = load(HERE/'lineage.npz')
    p,signs = d['p'],d['signs']
    for obs,saved in zip(forecasts(8)[:2],(p,signs)):
        np.testing.assert_array_equal(obs,saved[:8])
    w = load(HERE/'active.npz',['w'])['w'][:,0]
    x = load(HERE/'release.npz',['w','repeat32'])
    b = Draw(len(p))
    print('All nonself edges over',len(p),'starts, count',len(p)*OFF.sum(),'forecast digest',digest(p,signs))
    print('Earlier negative fractions',signs[:,:,OFF].mean((0,2)),'at',TIMES)
    print('Strong = Q_ij > 1. Count ratios pool edges, intervals resample starts. Strength = mean log(1+off-diagonal column norm) including zeros.')
    for name,y in [('N32',w),('X32',x['repeat32']),('N64',x['w'][:,0]),('X64',x['w'][:,-1])]:
        q = np.stack([path(row) for row in y])*OFF
        hits = q>1.
        count = hits.sum((1,2))
        col = np.log1p(np.linalg.norm(q,axis=1))
        print(name,'starts with strong edge',np.sum(count>0),'strong edges',count.sum())
        for i,t in enumerate(TIMES):
            print('From t',t)
            neg = signs[:,i]&OFF
            old = (hits&neg).sum((1,2))
            print('Strong previously negative, previously nonnegative, all prior negatives',old.sum(),count.sum()-old.sum(),neg.sum())
            b.fraction('share already negative',old,count)
            b.fraction('P(strong | previously negative)',old,neg.sum((1,2)))
            b.fraction('P(strong | previously nonnegative)',count-old,OFF.sum()-neg.sum((1,2)))
            strength = np.einsum('nsj,nj->ns',p[:,i],col)
            caught = np.einsum('nsj,nj->ns',p[:,i],hits.sum(1))
            print('Sender rules',*RULES)
            print('Mean strength',strength.mean(0).round(7))
            print('Share strong captured',(caught.sum(0)/count.sum()).round(7))
            b.rows({'increment minus '+k:strength[:,0]-strength[:,j] for j,k in enumerate(RULES) if j})


if __name__=='__main__':
    arg = sys.argv[1]
    if arg=='report':
        report()
    else:
        from pack import write
        assert arg in ('check','freeze')
        p,s,w = forecasts(TOTAL if arg=='freeze' else 8)
        from risk import change
        rng = np.random.default_rng(1711091)
        for row in w[0]:
            scale,perm = 2**rng.uniform(-5,5,16),rng.permutation(16)
            keep = [0,1,2,3,5,6]  # Raw input is scale dependent.
            np.testing.assert_array_equal(predict(change(row,scale,perm))[keep],predict(row)[keep][:,perm])
        print('Early sender selections and recurrence signs',p.shape,s.shape,digest(p,s))
        if arg=='freeze':
            write('lineage',dict(p=p,signs=s),True)
