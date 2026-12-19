"""Predict inhibitory sign after erasing three edges and their Adam state."""
import sys
from scipy.special import ndtr
from common import F,HERE,digest
from force import fields,design
from pack import load,write
from study import Draw,rho
from reset import erase,GRID,BRANCH
import numpy as np

N = 256
ARMS = 'NRSCAZ'
X,INC = design(8192,1711080)
HIT = INC>0
PREV = np.maximum.accumulate(np.column_stack((np.zeros(len(X)),X[:,:8])),1)
SMALL = HIT & (ndtr(-X[:,:9])>=.5*ndtr(-PREV))
SHUFFLED = HIT[np.arange(len(X))^1]
KEEP = np.stack([np.ones_like(HIT),~HIT,~SHUFFLED,HIT,~SMALL,~(HIT&~SMALL)])


def probability(x,n):
    mu,s = x.mean(1),x.std(1)
    return np.where(s==0,(mu>0).astype(float),ndtr(np.sqrt(n)*mu/s.clip(min=1.e-30)))


def forecast(w,ix):
    h,u,_ = fields(w,X)
    uses = h[:,:,ix[0],None]*u[:,:,ix[1:4]]
    g = np.einsum('ant,nti->ani',KEEP,uses)
    np.testing.assert_allclose(g[0],g[1]+g[3],rtol=1e-10,atol=1.e-12)
    np.testing.assert_allclose(g[4]+g[5],g[0]+g[1],rtol=1e-10,atol=1.e-12)
    # Secondary check for dependence of the exchanged adjacent masks.
    paired = g.reshape(len(ARMS),-1,2,3).sum(2)
    return np.stack([probability(g,1024),probability(paired,512)])


def source(n):
    w = load(HERE/'prefix.npz',['w'])['w'][:n]
    ix = load(HERE/'pred.npz',['sites'])['sites'][:n]
    v = erase(ix,w)
    ids = 16+16*ix[:,1:4]+ix[:,:1]
    prior = np.take_along_axis(w[:,0],ids,axis=1)
    np.testing.assert_array_equal(np.take_along_axis(v[:,0],ids,axis=1),0.)
    return ix,np.concatenate([w,v],1),prior


def compute(ix,w):
    p = np.stack([[forecast(row,i) for row in pair] for pair,i in zip(w,ix)])
    assert p.shape==(len(ix),2,2,len(ARMS),3) and np.isfinite(p).all()
    return p


def check():
    p = compute(*source(3)[:2])
    assert (HIT.sum(0)==SHUFFLED.sum(0)).all()
    assert probability(np.zeros((1,2,1)),1024).item()==0
    np.testing.assert_allclose(probability(np.array([[[-1],[1]]]),1024),.5)
    print('Regrowth probability preflight',p.shape,digest(p))


def freeze():
    p = compute(*source(N)[:2])
    print('Estimated negative fraction by arm',ARMS,'before and after erasure',p[:,:,0].mean((0,3)))
    write('regrow',dict(p=p),True)


def report():
    p = load(HERE/'regrow.npz')['p']
    ix,w,prior = source(N)
    np.testing.assert_array_equal(compute(ix[::32],w[::32]),p[::32])
    before,after = p[:,0,0],p[:,1,0]
    paired = p[:,1,1]
    # Scores use edge indicators, resampling complete starts.
    data = load(HERE/'reset.npz',['values'])['values'][:,[BRANCH.index(k) for k in ARMS]]
    assert len(data)==N
    b = Draw(N)
    print('Exploratory forecast after erasure. PCG64 1711080 n8192, starts',F,F+N-1,ARMS)
    print('Before / after, probability of negative on first update',before.mean((0,2)),after.mean((0,2)))
    gain = []
    for t,step in enumerate(GRID):
        y = (data[:,:,t]<0).astype(float)
        constant = y.mean((0,2),keepdims=True)
        print('t',step,'negative share',constant.ravel().round(6))
        err = [((x-y)**2).mean(2) for x in [after,before,prior[:,None]<0,constant,paired]]
        print('Brier score by arm. Reset gradient, original gradient, prior sign, observed frequency, paired variance')
        print(np.stack(err[:5]).mean(1).round(6))
        print('Pooled',np.asarray(err).mean((1,2)).round(7))
        for tag,res in zip(['pre','sign','constant','adjacent variance'],err[1:]):
            b.mean(tag+' Brier minus reset',(res-err[0]).mean(1),0 if t==0 and tag in ['pre','constant'] else None)
        gain.append((err[3]-err[0]).mean(1))
        for u,v in ('SR','ZA'):
            i,j = ARMS.index(u),ARMS.index(v)
            z = y[:,i]-y[:,j]
            x = after[:,i]-after[:,j]
            pre = before[:,i]-before[:,j]
            print(u+v,'predicted, observed, rho over starts',x.mean(),z.mean(),rho(x.mean(1),z.mean(1)))
            b.mean(u+v+' MSE pre minus reset',((z-pre)**2-(z-x)**2).mean(1))
    b.mean('Brier gain over constant, first minus last',gain[0]-gain[-1],0)


if __name__=='__main__':
    dict(check=check,freeze=freeze,report=report)[sys.argv[1]]()
