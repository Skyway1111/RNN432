"""Test the fixed-tape cross moment and measure how feedback alters it."""
from sim import CONTRAST, load, np, rng
from study import methods,STAGE
from inference import ratio,means
from analysis import idx,ys


def projected(a):
    return ((a[...,0]-a[...,1])*(a[...,8]-a[...,9]))@CONTRAST


def native_scales(z):
    from sim import B, amplitude
    shapes=[]
    for seed,w in zip(z['seed'],z['start']):
        x=rng(seed,STAGE['N']).standard_normal((1536,2,B))
        s,_=amplitude(w,1536,0,x)
        shapes.append(s[:,0])
    h=np.stack(shapes)
    return .001*h*h*.999**np.arange(1535,-1,-1)


def project():
    z=load('trainN')
    f=load('predN')
    names=methods('N','train')
    w=native_scales(z)
    d=w.sum(1)**2
    np.testing.assert_allclose(d,(.001*.999**1535*z['weighted'][:,0])**2,rtol=1.e-12)
    q=ys(z,names,16384)
    sign=np.sign(ys(f,methods('N','pred'),4096)[:,0])
    for h in (1,16,256,1536):
        key='N' if h==1536 else 'N::'+str(h)
        sl=idx(names,key)
        v=z['cut'][:,sl,2]
        info=z['cutinfo'][:,sl]
        direct=info[...,36:46]
        extra=info[...,26:36]
        base=v-extra
        g=w.reshape(len(w),-1,h).sum(2)
        expected=(g*g).sum(1)
        draws=np.stack([1.-2.*rng(seed,STAGE['N']+2).integers(0,2,1536,dtype=np.int32)
                        for seed in z['seed']])
        realized=(g*draws[:,:g.shape[1]]).sum(1)**2
        err=abs(projected(direct)-realized)/d
        print('ΔQ(v)',key,'direct identity peak normalized error',err.max())
        assert err.max()<1.e-11
        for name,num in [('fixed tape expectation',expected),('direct squares',projected(direct)),
                         ('incl interference',projected(extra)),('native via path',projected(base)),
                         ('total on live path',projected(v)),('path times extra',projected(v)-projected(extra)-projected(base))]:
            ratio(name,num,d)
        means(signed=sign*q[:,names.index(key)],deviation_linear=sign*(q[:,names.index(key)]-expected/d*q[:,0]))
    for k in ['N:square','N:second','N:flip','N:first']:
        ratio(k,projected(z['cut'][:,idx(names,k),2]),d)


if __name__=='__main__':
    project()
