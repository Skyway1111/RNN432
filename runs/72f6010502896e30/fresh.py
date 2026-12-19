"""Extract only ordinary W from a published training run. Verify the prefix and all identities."""
import io
import subprocess
import sys
from study import *
GROUP='runs/2231b09a2ca17ca1/'
PREFIX='dc991bb3695a0d1df136d8981096e64476f80636'

def archive(sha,name):
    return np.load(io.BytesIO(subprocess.check_output(['git','show',sha+':'+GROUP+name])))

def extract(sha1):
    with archive(PREFIX,'main_end.npz') as a:
        earlier=a['w'][:N,list(a['arms']).index('N')]
    with archive(sha1,'late_end.npz') as z:
        assert z['steps'][0]==65536 and z['steps'][-1]==1<<20
        full=z['w'][:,list(z['arms']).index('N')]
        np.testing.assert_array_equal(full[:,0],earlier)
        w=full[:,-1].copy()
    assert w.shape==(N,432) and w.dtype==np.float32
    assert np.isfinite(w).all() and len(set(map(sha,w)))==N
    print('terminal',w.shape,sha(w),flush=True)
    save(CACHE/'fresh.npz',W=w,init=2322000+np.arange(len(w)),source=sha1)

if __name__=='__main__':
    extract(sys.argv[1])
