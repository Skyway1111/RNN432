"""Fingerprints of every clean and perturbed answer, preserving within-start order."""
from causal import *


def signatures(w,p,cal,eta):
    x = p[0]
    out = []
    for row in w:
        raw = sha256()
        for v in row:
            a,r,o = weights(v.astype(float))
            sd = scales(prefix(cal,a,r))[0]
            h = prefix(x,a,r)
            base = suffix(h,x,a,r,o)[2].argmax(1)
            plus,minus = perturbed(h,x,a,r,center(o),eta*sd*EPS)
            raw.update(np.column_stack((base,plus,minus)).astype('u1'))
        out.append(np.frombuffer(raw.digest(),dtype='u1'))
    return np.array(out)


def check(dev,start,stop):
    st = process_time()
    p = evaluation(dev)
    cal = stimulus(1899971 if dev else CALIBRATION)[0]
    eta = noise(dev)
    for i in range(start,stop,BLOCK):
        w = np.concatenate([arrays(dev,i,k)['w'][:,:,-1] for k in ('A2','B2')],1)
        d = signatures(w,p,cal,eta)
        write(path(dev,i,'proof'),digest=d)
        print('through',i+8,'CPU s',process_time()-st)


if __name__=='__main__':
    if sys.argv[1]=='audit':
        from bundle import read_archive
        final = read_archive(HERE,'weights')
        w = np.concatenate([final['a'],final['b']],1)
        d = signatures(w,evaluation(False),stimulus(CALIBRATION)[0],noise(False))
        np.testing.assert_array_equal(d,read_archive(HERE,'evidence')['checks'])
        print('NumPy fingerprints exact',w.shape[:2])
    else:
        assert sys.argv[1] in ('dev','held')
        check(sys.argv[1]=='dev',int(sys.argv[2]),int(sys.argv[3]))
