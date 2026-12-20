"""Report independent conditional generator, controls, rival decomposition."""
import numpy as np
from pathlib import Path
from itertools import combinations
d=Path(__file__).parent
p=np.load(d/'structure.npz')['p']
aux=[]; hits=[]; orig=[]
for b in range(len(p)):
    with np.load(d/f'sorted-{b}.npz') as z:
        aux.append(z['pred'])
        hits.append(z['raw']/512)
    a=np.load(d/f'validation-{b}.npy')
    orig.append(a[:,1:]/a[:,:1])
x=np.stack(hits)
y=x[:,:,:,0]
aa=p[...,3,1]
m=np.array([2/3,1/3])
loss=(x.mean((0,1,2,-1))@m)
print('prob mass success/closest/other leader/remaining',loss, 'among errors',loss[1:]/(1-loss[0]))
for c in (0,1):
    print('noise',c, 'outcomes',x[:,:,c].mean((0,1,-1))@m)
print('sample means sorted vs direct RMS',np.sqrt(np.mean(((y.mean((1,-1))-np.array(orig).mean((1,-1)))@m)**2)))
print('individual quality')
def scores(q,y):
    measure=np.broadcast_to(m[:,None],y.shape[1:])
    truth=y.mean(1)
    residual=q-truth[:,None]
    u,v=y[:,0],y[:,1]
    def ip(a,b):
        return np.sum(a*b*m[None,None,:,None]**2,axis=(2,3))
    def center(a):return a-a.mean(3,keepdims=True)
    V=ip(center(u),center(v))
    Z=ip(center(u-q),center(v-q))
    E=ip(u-q,v-q)
    assert np.max(abs((E-Z)-360*ip((u-q).mean(3,keepdims=True),(v-q).mean(3,keepdims=True))))<1e-10
    r=(y-q[:,None]).mean(-1)@m
    return V,Z,E,r[:,0]*r[:,1]
rng=np.random.default_rng(5696998)
b=rng.integers(24,size=(20000,24))
for method,q in [('point',np.stack(aux)[:,:,0]),('D only',np.stack(aux)[:,:,1]),('pair',p[...,3,0]),('all rivals',aa)]:
    V,Z,E,K=scores(q,y)
    rows=[]
    for e in (Z,E):
        boot=1-e[b].sum((1,2))/V[b].sum((1,2))
        rows.append(np.r_[1-e.sum()/V.sum(),np.percentile(boot,[2.5,97.5])])
    print(method, np.round(rows,4).ravel(),'whole',np.sqrt(K.mean()),'median',np.median(1-Z/V))
    if method=='all rivals':
        poor=np.argsort(V.sum(1))[-3:]
        keep=np.delete(np.arange(24),poor)
        print('without largest 3',poor,1-Z[keep].sum()/V[keep].sum())
        print('raw RMSE vs calibration offsets',np.sqrt((E.sum(),E.sum()-Z.sum()))/np.sqrt(V.sum()))
        for w in range(2):
            print('scale',w,1-Z[:,w].sum()/V[:,w].sum(),1-E[:,w].sum()/V[:,w].sum(),np.sqrt(K[:,w].mean()))
