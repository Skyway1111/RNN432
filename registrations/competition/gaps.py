from position import design,load,mass
import numpy as np

def onehot(*vs):
    a=np.column_stack(vs)
    x,i=np.unique(a,axis=0,return_inverse=True)
    return np.eye(len(x))[i]

def diagnostic():
    r,R=design()
    cells,y=load()
    g=cells[:,r].mean(3)[:,:,:,-1,1]
    c=R[:,:10].argmax(1)
    t=R[:,10:].nonzero()[1].reshape(-1,2)
    i,j=t.T
    a,b,z=np.sort(np.column_stack([i,j,c]),axis=1).T
    loc=(c>i)*1+(c>j)*1
    X=(g-g.mean(-1,keepdims=True))*mass[None,:,None]
    X=X.reshape(-1,360).T
    V=(X**2).sum()
    for name,B in [('absolute',R),('end',onehot(z)),('order',onehot(loc)),('tie lag',onehot(j-i)),
                   ('pair',onehot(i,j)),('order+span',onehot(loc,z-a)),('relative',onehot(loc,b-a,z-b)),
                   ('add-order',np.hstack([R,onehot(loc)])),('lag1',np.hstack([onehot(c-i),onehot(c-j),onehot(j-i)])),
                   ('pairwise',np.hstack([onehot(i,j),onehot(i,c)+0,onehot(j,c)]))]:
        u,s,_=np.linalg.svd(B,full_matrices=False)
        rank=(s>1e-8).sum()
        p=u[:,:rank].T@X
        q=(p*p).sum()/V
        print(name,rank,round(q,4),round(1-(1-q)*359/(360-rank),4))
    # Under random time permutations, covariance depends exactly on the intersections.
    a=R[:,:10];b=R[:,10:]
    code=np.rint(12*(a@a.T)+6*(a@b.T)+3*(b@a.T)+b@b.T).astype(int)
    C=(X@X.T)/(V/360)
    counts=np.bincount(code.ravel())
    means=np.bincount(code.ravel(),C.ravel())/np.maximum(1,counts)
    np.testing.assert_allclose((counts*means).sum(),0,atol=1e-9)
    D=np.arange(360).reshape(36,10)
    blocks=means[code[D[:,:,None],D[:,None,:]]].mean((1,2))
    baseline=350/359/10
    print('relative to SRS',blocks.min()/baseline,blocks.mean()/baseline,blocks.max()/baseline)
    unique,idx,cnt=np.unique(np.round(blocks,10),return_index=True,return_counts=True)
    lookup=np.zeros((10,10,10),int)
    lookup[c,i,j]=lookup[c,j,i]=np.arange(len(c))
    rng=np.random.default_rng(5692000)
    perm=np.argsort(rng.uniform(size=(32768,10)),axis=-1)
    for k,n in zip(idx,cnt):
        ids=D[k]
        mapped=lookup[perm[:,c[ids]],perm[:,i[ids]],perm[:,j[ids]]]
        approx=(X[mapped].mean(1)**2).sum(1)/(V/360)
        se=approx.std()/np.sqrt(len(approx))
        assert abs(approx.mean()-blocks[k])<6*se
        print('orbit',n,'eg',i[10*k],j[10*k],'relative',round(blocks[k]/baseline,5),'check z',round((approx.mean()-blocks[k])/se,3))
    print('relation, number, mean covariance')
    for k in np.flatnonzero(counts):
        print((k//12,k%12//6,k%6//3,k%3),counts[k],round(means[k],5))
if __name__=='__main__':diagnostic()
