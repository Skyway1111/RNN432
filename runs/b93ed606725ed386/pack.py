"""Reduce raw half counts without rounding any forecast or mixing reference halves."""
from reference import *
from controls import NCTX, PER

def compress(p,h,mass):
    # Store all signed effects by knot, X position and band. Ground-truth denominator = 7*k*(k-1)*DRAWS.
    by_k=np.stack([p[:,PLACES[:,2]==k].mean((1,2)) for k in range(2,10)],1)
    actual=np.stack([h[:,:,PLACES[:,2]==k].sum((2,3),dtype=np.uint16) for k in range(2,10)],2)
    g=h.astype(float)/DRAWS
    # Average by placement after integrating the fourth slot and label bands.
    pc=(p.mean(2)*mass[:,None,:]).sum(-1)
    gc=(g.mean(3)*mass[:,None,:]).sum(-1)
    mse=((pc-gc[0])*(pc-gc[1])).mean(1)
    var=(gc.mean(0)-gc.prod(0)).mean(1)
    # Cell risks are averaged over true slot and label probabilities.
    cell=((p-g[0])*(p-g[1])).mean((1,2))
    bern=(g.mean(0)-g.prod(0)).mean((1,2))
    return dict(by_k=by_k,counts=actual,conditional=np.stack([mse,var],1),cell=cell,bern=bern)

def assemble():
    with np.load(TMP/'lock.npz') as z:
        base=dict(z)
    c,names,q=base['c'],base['names'],base['q']
    mass=-np.diff(edges(c))/ndtr(-c[:,5,None])
    np.testing.assert_allclose(mass.sum(1),1,atol=2e-15)
    models=[]
    factorial=[]
    for i,(b,j,s,w) in enumerate(cases()):
        ids=ids_for(i,q)
        p,work,wall=load_prediction(i,w,ids)
        with np.load(loc('truth',i)) as z:
            h,y=z['grid'],z['raw']
        assert h.shape==(2,*p.shape) and h.max()<=DRAWS and y.min()>0
        d=compress(p,h,mass[ids])
        raw=fingerprint(h,y)
        with np.load(loc('controls',i)) as z:
            c0,u,price,cheap=z['c'],z['p'],z['work'],z['value']
        with np.load(loc('ctruth',i)) as z:
            v=z['y']
        assert fingerprint(w,c[ids],p,work)==base['hashes'][i,0]
        assert fingerprint(cheap[:,:4],c0,u,price)==base['hashes'][i,1]
        if s==1:
            with np.load(loc('coupled',i)) as z:
                factorial.append(z['est'])
        d.update(model=[b,j,s],w=w,work=work,wall=wall,raw=y,raw_hash=raw,
                 cheap=cheap,continuous=np.stack([u,*v,price],1))
        models.append(d)
        print(i,NETS[b],j,SCALES[s],'physical+raw SHA256',raw,'raw half counts',*y)
    with np.load(TMP/'signed.npz') as z:
        extra={f'sign_{k}':z[k] for k in z.files}
    def gather(rows):
        return {k:np.stack([d[k] for d in rows]) for k in rows[0]}
    np.savez_compressed(TMP/'measurements.npz',**base,**gather(models[:6*J]),**extra,mass=mass,factorial=factorial)
    ids=ids_for(6*J,q)
    mask=np.zeros(len(c),bool)
    mask[ids]=True
    subset=(q[:,~mask]==0).all(1)
    np.savez_compressed(TMP/'lower.npz',**gather(models[6*J:]),c=c[ids],x=base['x'][ids],q=q[subset][:,ids],
                        names=names[subset],mass=mass[ids],hashes=base['hashes'][6*J:])
    print('rows',len(models),'nodes',len(c),'raw n/half',RAW,'cell n/half',DRAWS,
          'ideal contexts',NCTX,'ideal draws per cell/half',PER)

def smoke():
    c,x,names,q=rules()
    with np.load(loc('forecast',99)) as z:
        p,ids,w=z['p'],z['ids'],z['w']
    c=c[ids]
    h=np.stack([physical(w,c,DRAWS,rng(5540050,t)) for t in range(2)]).astype(np.uint8)
    mass=-np.diff(edges(c))/ndtr(-c[:,5,None])
    d=compress(p,h,mass)
    u,v=d['by_k'],d['counts']
    n=np.arange(2,10)*np.arange(1,9)
    np.testing.assert_allclose(u.transpose(0,2,1)@(n/240),p.mean((1,2)),atol=1e-14)
    np.testing.assert_array_equal(v.sum(2),h.sum((2,3)))
    print('packing pilot',u.shape,v.shape,d['conditional'].shape)

if __name__=='__main__': globals()[sys.argv[1]]()
