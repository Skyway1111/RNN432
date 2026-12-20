"""Read the stored forecast arrays in declared order and verify the prereference hash."""
from bench import *

def primary():
    h=hashlib.sha256()
    n=0
    for i,(_,_,_,w,c) in enumerate(cases()):
        with np.load(loc('forecast',i)) as f:
            np.testing.assert_equal(f['w'],w)
            np.testing.assert_equal(f['c'],c)
            for field in ('w','c','p','mac','main_cost','live'):
                x=f[field]
                assert np.isfinite(x).all()
                h.update(x.tobytes())
            assert (f['mac'][-2:]<=f['mac'][MAIN]).all()
            n+=len(c)
    print('reloaded cases',n,'primary',h.hexdigest())
    assert h.hexdigest()=='1a31613ea5fb24f12ad3e819997fd9feeed80ab0e0e3fc637112d0d7204023e5'

def grid():
    from integrated import copies
    h=hashlib.sha256()
    for i,(_,_,_,w) in enumerate(copies()):
        with np.load(loc('integrated',i)) as f:
            np.testing.assert_equal(f['w'],w)
            h.update(w.tobytes())
            h.update(f['table'][:,:2].tobytes())
    print('reloaded grid',i+1,'forecast hash',h.hexdigest())

if __name__=='__main__': globals()[sys.argv[1]]()
