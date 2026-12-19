"""Verify the retained population and all released treatment trajectories."""
import sys
from spec import *


def scan(path):
    h = sha256()
    with path.open('rb') as f:
        while block := f.read(1<<20):
            h.update(block)
    z = data(path) if path.suffix=='.npz' else dict(cert=np.load(path))
    for k,x in z.items():
        if x.dtype.kind!='f' or np.isfinite(x).all():
            continue
        # Only unobserved disjoint-interval examples use missing data.
        assert path.stem.startswith('interval') and k=='witness'
        missing = np.isnan(x).reshape(*x.shape[:-2],-1)
        assert np.all(missing.all(-1)==missing.any(-1)) and not np.isinf(x).any()
    print(h.hexdigest(),path.name,len(z),'fields')
    return z


def verify(partial=False):
    w = data(HERE/'ordinary.npz')
    active = data(HERE/'active.npz')
    x = np.concatenate((w['earlier'],w['W'][:,None]),axis=1)
    np.testing.assert_array_equal(sites(x[:,GRID.index(CUT)]),active['ids'])
    np.testing.assert_array_equal(active['steps'],ACTIVE)
    np.testing.assert_array_equal(active['arms'],ARMS[1:])
    assert active['w'].shape==(COUNT,len(ARMS)-1,len(ACTIVE),432)
    for p in range(4):
        file = HERE/f'late{p}.npz'
        if partial and not file.exists():continue
        z = data(file)
        np.testing.assert_array_equal(z['arms'],LONG[2*p:2*p+2])
        np.testing.assert_array_equal(z['steps'],RETURN)
        assert z['w'].shape==(COUNT,2,len(RETURN),432)
    ordinary = data(HERE/'natural.npz')
    for key,arms in ((0,('N','J','K')),(2,('N','zJ','zK'))):
        path = HERE/f'return{key}.npz'
        if partial and not path.exists(): continue
        np.testing.assert_array_equal(data(path)['arms'],arms)
    for age in (32768,STOP,131072,END):
        file = HERE/f'paired{age}.npz'
        if partial and not file.exists():continue
        z = data(file)
        np.testing.assert_array_equal(z['arms'],ARMS if age<=STOP else ('N',*LONG))
        assert len(z['E'])==COUNT and (z['agreement'][:,:,0]==4096).all()
        for fieldname in ('E','Ep','edge','pred','model_acc'):
            np.testing.assert_array_equal(z[fieldname][:,0],ordinary[fieldname][:,list(ordinary['ages']).index(age)])
    if not partial:
        z = data(HERE/'window.npz')
        assert z['w'].shape[:2]==(COUNT,7)
        for j,t in enumerate(z['steps']):
            if t in ACTIVE:
                np.testing.assert_array_equal(z['w'][:,0,j],x[:,GRID.index(t)])
                np.testing.assert_array_equal(z['w'][:,1:3,j],active['w'][:,:2,ACTIVE.index(t)])
        np.testing.assert_array_equal(z['dose'][:,:2],active['log'][:,-1,:2,:3])
        second = data(HERE/'second.npz')
        np.testing.assert_array_equal(second['arms'],('N','J','K','D'))
        assert second['w'].shape==(GROUP,4,len(RETURN),432)
    for path in sorted(HERE.glob('*.np[yz]')):
        scan(path)
    print('All retained arrays checked. Partial',partial)


if __name__=='__main__':
    verify('partial' in sys.argv)
