"""Symmetric two-factor decomposition of the gain, after changing the X knots."""
from score import *

def analyze(path=HOME):
    with np.load(path/'summary.npz') as z:
        c=z['c']
        a=z['tab'][...,[2,3]]
    bound=np.max(ndtr(-9)*(6/ndtr(c[...,5])+1/ndtr(-c[...,3])))
    print('Omitted conditional mass, union bound at 9 for six lowers and X',bound)
    v=sample_means(a,weights())
    s,b,x,f,both,collapsed=[v[...,IDX[k],:] for k in ('s4','near4','splitX','early','pair','collapsed')]
    components=np.stack([s-b,.5*((b-f)+(x-both)),.5*((b-x)+(f-both))],axis=-1)
    np.testing.assert_allclose(components.sum(-1),s-both,atol=1e-17)
    values=np.concatenate([components,(collapsed-both)[...,None]],axis=-1)/(s-both)[...,None]
    print('Exploratory gain shares. Knots first, then early and X partition gains averaged over both orders. Last row is a separate terminal deletion contrast, not a fourth contribution.')
    for k,role in enumerate(('knots','early-group','X-group','terminal deletion')):
        for s,sigma in enumerate(SCALES):
            for e,name in enumerate(('MSE','bias2')):
                t=values[:,s,e,k]
                print(sigma,name,role,fmt([t[0],*np.quantile(t[1:],[.025,.975])]))

if __name__=='__main__': analyze(TMP if (TMP/'summary.npz').exists() else HOME)
