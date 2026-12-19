"""Check early identification and sustained agreement at all recorded updates."""
from growth import first_stable
from report import *


def predictions(w):
    a = w[:,:,:16]
    r = w[:,:,16:272].reshape(*a.shape,16)
    o = w[:,:,272:].reshape(*w.shape[:2],10,16)
    def positive(score):
        return np.where(a>0,score,-np.inf).argmax(-1)
    h = a.clip(0)
    energy = np.zeros_like(h)
    loss = np.zeros_like(h)
    for _ in range(9):
        energy += h*h
        drive = (r@h[...,None])[...,0]
        loss += (1+drive/a)**2
        h = drive.clip(0)
    assert (a>0).any(-1).all() and np.isfinite(loss).all()
    return dict(cp=positive(-loss),largest=a.argmax(-1),veto=positive(a*(o[:,:,:-1].mean(2)-o[:,:,-1])),
                diagonal=positive(-abs(1+r.diagonal(axis1=-2,axis2=-1))),
                pulse=(r*r*energy[:,:,None]).argmax(-1),raw=abs(r).argmax(-1))


def matches(q,z):
    e = z['Ep'][:,-1]
    assert (e>=0).all()
    n = len(e)
    i = np.arange(n)
    u = [GRID.index(t) for t in z['ages']]
    np.testing.assert_array_equal(q['cp'][:n,u],z['cp'])
    np.testing.assert_array_equal(q['pulse'][:n,u],z['pred'])
    j = z['edge'][i,-1,e]
    return {k:(v[:n]==e[:,None] if v.ndim==2 else v[i,:,e]==j[:,None]) for k,v in q.items()}


def summary(q,target):
    hit = matches(q,data(HERE/(target+'.npz')))
    n = len(hit['cp'])
    stable = {k:first_stable(hit[k]) for k in ('cp','largest','pulse')}
    print('Exploratory 40-age onset',target,n,'exact primary overlap. Correct counts targeting terminal E+ or J(E+)')
    print('age',*hit,'sustained',*stable)
    for t,age in enumerate(GRID):
        print(age,*(v[:,t].sum() for v in (*hit.values(),*stable.values())))
    for name,v in stable.items():
        counts = v.sum(0)
        print(name,'median first sustained age',GRID[np.flatnonzero(counts>=n/2)[0]],'unresolved',n-counts[-1])
    for age in (0,1024,2048,4096,8192):
        t = GRID.index(age)
        for k in ('cp','pulse'):
            show(f'{age} {k}',mean(hit[k][:,t]))
        show(f'{age} c+ minus largest a',mean(hit['cp'][:,t]*1.-hit['largest'][:,t]))


if __name__=='__main__':
    q = predictions(native_array().astype(float))
    for key in ('natural','natural_repeat'):
        summary(q,key)
