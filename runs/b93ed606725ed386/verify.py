"""Compare a complete regenerated panel with the compact checked-in evidence."""
from nodes import TMP,HERE
import numpy as np

for name in ('measurements','lower','extra','s1'):
    with np.load(TMP/f'{name}.npz') as fresh, np.load(HERE/f'{name}.npz') as saved:
        assert set(fresh.files)==set(saved.files)
        for k in fresh.files:
            if k=='wall': continue
            a,b=fresh[k],saved[k]
            if k=='cheap': a,b=a[...,:4],b[...,:4]
            if np.issubdtype(a.dtype,np.floating):
                np.testing.assert_allclose(a,b,atol=1e-10,rtol=0,err_msg=k)
            else:
                np.testing.assert_array_equal(a,b,err_msg=k)
        print(name,'all regenerated columns except clocks checked',len(fresh.files))

from score import measures
with np.load(TMP/'measurements.npz') as z: compact=measures(dict(z))
with np.load(TMP/'direct_stats.npz') as z:
    for key in z.files:
        np.testing.assert_allclose(compact[key],z[key],atol=2e-14,rtol=0,err_msg=key)
    print('Regrouped vs unreduced primary arrays',z.files,'all passed at 2e-14 absolute')
