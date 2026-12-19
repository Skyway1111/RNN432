"""Raw data checks and immutable small artifacts for replication."""
import sys
from spec import *


def local(g):
    d=load(ROOT/f'local_pred{g}.npz')
    print('forecast cohort',g,'max direct check',d['check'].max(),'stiff max',d['stiff'].max())
    for k in ('full','cheap','rho','diag','stiff'):
        bad=int((~np.isfinite(d[k])).sum())
        print(k,d[k].shape,bad)
        assert not bad


if __name__=='__main__' and sys.argv[1]=='local':
    local(int(sys.argv[2]))
