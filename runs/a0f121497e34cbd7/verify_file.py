"""Verify exact flat order, seeds, RNG probe uniqueness, and committed readback."""
import subprocess
import io
import sys
from spec import *
from acquire import BREAKS,keys
from az.zoo import flat,initialize

PUBLISHED = 'fbaeef2fb7be5b03a233cb68c579144e9c22ccdeb4f555b0c6af1cc1a9882281'


def verify(src):
    fn = HERE/'ordinary.npz'
    if src is not None:
        raw = subprocess.check_output(['git','show',src+':'+str(fn.relative_to(Path.cwd()))])
        assert raw==fn.read_bytes()
        fn = io.BytesIO(raw)
    z = data(fn)
    w = z['W']
    assert w.shape==(COUNT,432) and w.dtype==np.float32
    assert digest(w)==PUBLISHED
    assert z['earlier'].shape==(COUNT,len(GRID)-1,432) and z['earlier'].dtype==w.dtype
    assert z['x'].shape==(COUNT,len(GRID)-1,3,10)
    np.testing.assert_array_equal(z['init'],FIRST+np.arange(COUNT))
    np.testing.assert_array_equal(z['steps'],GRID)
    np.testing.assert_array_equal(z['breaks'],BREAKS)
    blocks = np.stack([keys(i) for i in range(0,COUNT,GROUP)])
    assert np.unique(blocks).size==blocks.size
    np.testing.assert_array_equal(z['data_keys'],blocks.repeat(GROUP,axis=0))
    assert np.isfinite(w).all() and np.isfinite(z['earlier']).all()
    for i,v in enumerate(w):
        np.testing.assert_array_equal(field.pack(field.unpack(v,16,10)),v)
        np.testing.assert_array_equal(z['earlier'][i,0],flat(initialize(FIRST+i)))
    probes = z['x'].reshape(COUNT,-1).astype(float)
    assert np.unique(probes.reshape(-1,10),axis=0).shape[0] == probes.size//10
    corr = np.corrcoef(probes)[np.triu_indices(COUNT,1)]
    print('weights, steps, count, SHA256',w.shape,len(GRID),COUNT,digest(w))
    print('all 192 CPU initial states exact, all slots finite, all probe rows unique')
    print('x shape, mean, SD, mean corr, RMS corr, max absolute corr',z['x'].shape,probes.mean(),probes.std(),
          corr.mean(),np.sqrt((corr**2).mean()),abs(corr).max())
    print('keys per block',z['data_keys'][::GROUP],z['breaks'])
if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else None)
