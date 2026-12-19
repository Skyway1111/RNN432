"""Compare supervision dose with realized prefix movement at the frozen cut."""
from study import *
from acquire import transfer


def lengths(x):
    p = np.linalg.norm(x[:,:,None]-x[:,None],axis=-1)
    return np.stack([p[:,:2,2:].mean((1,2)),.5*(p[:,0,1]+p[:,2,3])],1)


def compare(c):
    vals = []
    for u in (1.,W):
        t = (1-u)*I[None,None]+u*(1+c[:,:4,:,None]*c[:,4,None,None,:])/10
        d = np.linalg.norm(t[:,:,None]-t[:,None],axis=(-2,-1))
        assert np.allclose(d,np.sqrt(1.6)*u*(1-np.eye(4)))
        e = np.linalg.eigvalsh(t.swapaxes(-1,-2)@t)
        assert np.allclose(e,e[0,0])
        vals.append([d[0,0,1],np.linalg.norm(t[0,0]-np.eye(10))])
    return vals


def run(dev,n):
    x = concat(dev,n,'cut')
    s = x['s']
    c = x['c']
    np.testing.assert_array_equal(c@c.swapaxes(-1,-2),np.broadcast_to(8*np.eye(5)+2,(*c.shape[:-1],5)))
    print('distinct c',np.unique(c[:,0,4],axis=0).shape[0])
    print('target distance, distance from N',compare(c[:,0]))
    np.testing.assert_allclose(compare(c[:,0]),compare(c[:,1]))
    tr = transfer(s,FULL)
    # Independent norm/mean checks on the four transplanted R matrices.
    g = tr[:,17:21,0,16:272].astype(float)-s[:,:1,0,16:272]
    mat = g@g.transpose(0,2,1)
    radius = np.trace(mat,axis1=1,axis2=2)/3
    err = np.max(abs(mat-radius[:,None,None]*(np.eye(4)-.25)))
    print('G centroid error and max Gram error',abs(g.mean(1)).max(),err)
    assert err<1e-6 and abs(g.mean(1)).max()<1e-6
    subsets = [('input',0,slice(16)),('R',0,slice(16,272)),('O',0,slice(272,None)),
               ('m',1,slice(None)),('v',2,slice(None))]
    data = {}
    for j,key in enumerate('EWP'):
        cols = slice(1+j*4,5+j*4)
        data[key+'path'] = x['log'][:,cols]
        data[key+'distance'] = np.stack([lengths(s[:,cols,i,q].astype(float)) for _,i,q in subsets],1)
        data[key+'toN'] = np.stack([np.linalg.norm(s[:,cols,i,q].astype(float)-
                                       s[:,:1,i,q],axis=-1) for _,i,q in subsets],1)
    data['Gdistance'] = lengths(g)
    data['GtoN'] = np.linalg.norm(g,axis=2)
    data['Npath'] = x['log'][:,0]
    for k,v in data.items():
        print(k,v.mean(0).round(6))
    print('layers', [k for k,i,q in subsets], 'distance columns cross vs shifted')
    write(WORK/('devdose.npz' if dev else 'dose.npz'),**data)


if __name__=='__main__':
    run(sys.argv[1]=='dev',DEVN if sys.argv[1]=='dev' else N)
