from position import design,load,mass,d
from gaps import onehot
from pathlib import Path
import numpy as np,hashlib

def inputs():
    assert hashlib.sha256((d/'structure.npz').read_bytes()).hexdigest()=='20ead3d6e67e8fa093e70b800f22848c7694594267345305fe1ca074f8aa49a0'
    p=np.load(d/'structure.npz')['p']
    items=(d/'validation.log').read_text().splitlines()
    y=[]
    for j,line in enumerate(items):
        b,stamp=line.split()
        assert j==int(b)
        path=d/f'validation-{b}.npy'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==stamp
        a=np.load(path)
        assert (a[:,0]>0).all() and (a[:,0].sum((1,2))==2**19).all()
        y.append(a[:,1:]/a[:,:1])
    y=np.array(y)
    assert y.shape==(24,2,2,2,360)
    return p,y

def analyze(p,y):
    r,R=design()
    c=R[:,:10].argmax(1)
    i,j=R[:,10:].nonzero()[1].reshape(-1,2).T
    a,b,z=np.sort(np.column_stack([i,j,c]),axis=1).T
    loc=(c>i)*1+(c>j)*1
    x=y-y.mean(-1,keepdims=True)
    X=x*mass[None,None,None,:,None]
    q=(p-p.mean(3,keepdims=True))*mass[None,None,:,None,None,None]
    def inner(A,B):return (A*B).sum((1,2,3))
    G=inner(X[:,0],X[:,1])
    H={}
    for name,B in [('absolute',R),('order',onehot(loc)),('gap',onehot(j-i)),('relative',onehot(loc,b-a,z-b)),
                   ('pairwise',np.hstack([onehot(i,j),onehot(i,c),onehot(j,c)]))]:
        Q,s,_=np.linalg.svd(B,full_matrices=False)
        rank=(s>1e-8).sum()
        t=X@Q[:,:rank]
        N=inner(t[:,0],t[:,1])
        H[name]=G-(G-N)*(359/(360-rank))
        H[name+'-raw']=N
        if name=='relative':
            # Verify one-hot conditional projection without a least squares solve.
            vals=(X@B/B.sum(0))@B.T
            np.testing.assert_allclose(inner(vals[:,0],vals[:,1]),N,atol=1e-12)
    H['lag-minus-abs']=H['relative']-H['absolute']
    U=X[:,0,...,None,None]-q
    V=X[:,1,...,None,None]-q
    for k,tag in enumerate(['tan','short','long','full']):
        for r in range(2):H[tag+str(r)]=G-inner(U[...,k,r],V[...,k,r])
    h=X.reshape(*X.shape[:-1],36,10).mean(-1)
    H['shift-ratio']=inner(h[:,0],h[:,1])*10/(350/359/10)
    print('estimates: adjusted R2 except raw, or forecast R2 vs true side mean')
    for start,stop in ((0,24),(0,6),(6,24)):
        rng=np.random.default_rng(5695000+start+stop)
        B=rng.integers(start,stop,size=(20000,stop-start))
        denom=G[B].sum(1)
        print('cohort',start,stop,'mean energy',G[start:stop].mean())
        for label,v in H.items():
            if start+stop!=24 and label not in ('relative','absolute','lag-minus-abs','full1','full0','shift-ratio'):continue
            print(label,np.round(np.r_[v[start:stop].sum()/G[start:stop].sum(),np.quantile(v[B].sum(1)/denom,[.025,.975])],4))
    # full aggregate error decomposition, weighted by actual side mass
    yy=(y.mean(-1)@mass)
    means=np.einsum('u,bnukv->bnkv',mass,p.mean(3))
    for tag,sl in [('all',slice(None)),('named',slice(6)),('extra',slice(6,None))]:
        e=means[sl,None]-yy[sl,...,None,None]
        s=(e[:,0]*e[:,1]).mean((0,1))
        print('accuracy RMSE',tag,np.sqrt(np.maximum(0,s)).round(5))
        print('bias',e.mean((0,1,2)).round(5))
    D=np.einsum('u,bhnu->bhn',mass,y.mean(-1))
    print('accuracy range',D.mean(1).min(),D.mean(1).max())
if __name__=='__main__':analyze(*inputs())
