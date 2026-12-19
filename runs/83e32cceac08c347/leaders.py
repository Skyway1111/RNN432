"""Equal-weighted pairs of old leaders, both value assignments and three endings."""
from scipy.special import ndtr, ndtri

from probe import *
from study import *

SITES = np.array(list(combinations(range(8),2)))
DELAYS = np.diff(SITES,axis=1).ravel()
BASIS = PHASES[:,DELAYS]
BASIS = BASIS-BASIS.mean(1,keepdims=True)
ROWS = 64
ROLE = ('six','ll','high','lowOther','highOther','promotion','orientation','allMargins',
        'promoteMargin','llMargin','highMargin','nearsix','farsix')


def challenge(seed,n=ROWS):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n,8))
    order = base.argsort(1)
    hi,lo = np.take_along_axis(base,order[:,-2:],axis=1).T[::-1]
    a,b = rng.random((2,n,2))
    low = ndtri(a*ndtr(lo[:,None]))
    high = -ndtri(b*ndtr(-hi[:,None]))
    assert np.all(low<lo[:,None]) and np.all(high>hi[:,None])
    tail = np.stack((low,np.stack((high[:,0],low[:,1]),1),np.stack((low[:,0],high[:,1]),1)))
    tails = np.broadcast_to(tail,(2,28,3,n,2)).transpose(2,0,1,3,4).reshape(3,-1,2)
    old = np.empty((2,28,n,8))
    rest = np.take_along_axis(base,order[:,:6],axis=1)
    shuffle = rng.random((28,n,6)).argsort(2)
    rest = np.take_along_axis(rest[None],shuffle,axis=2)
    for j,(p,q) in enumerate(SITES):
        old[0,j,:,p],old[0,j,:,q] = hi,lo
        old[1,j,:,q],old[1,j,:,p] = hi,lo
        old[:,j][:,:,np.setdiff1d(np.arange(8),[p,q])] = rest[j]
    x = old.reshape(-1,8)
    s,m = x.argsort(1)[:,-2:].T
    assert np.all(np.sort(old,axis=-1)==np.sort(base,axis=-1))
    assert np.all(m.reshape(2,28,n)==SITES.T[...,None])
    return x,tails,m,s,hi-lo


def leader(v,trial):
    a,r,o = weights(v.astype(float))
    x,tail,m,s,gap = trial
    h = prefix(x,a,r)
    scores = []
    for q in tail:
        z9 = np.maximum(0.,h@r.T+q[:,:1]*a)
        z10 = np.maximum(0.,z9@r.T+q[:,1:]*a)
        scores.append(z10@o.T)
    z = np.stack(scores)
    i = np.arange(len(m))
    c = z.argmax(2)
    target = np.stack((s,m,m))
    hit = (c==target).reshape(3,2,28,-1)
    alt = (c==np.stack((m,s,s))).reshape(3,2,28,-1)
    margin = (z[:,i,m]-z[:,i,s]).reshape(3,2,28,-1)
    joint = hit.all((0,1))
    binary = (np.array([-1,1,1])[:,None,None,None]*margin>0).all((0,1))
    oriented = (hit.all(1)|alt.all(1)).mean(0)
    high = hit[1:].mean((0,1))
    low = hit[0].mean(0)
    lo = alt[0].mean(0)
    hi = alt[1:].mean((0,1))
    F = -margin[0].mean(0)
    G = margin[1:].mean((0,1))
    q = np.array([joint,low,high,lo,hi,high-lo,oriented,binary,.5*(F+G),F,G]).mean(-1)
    return np.vstack([q,joint[:,gap<=np.median(gap)].mean(-1),joint[:,gap>np.median(gap)].mean(-1)])


def measure(dev,start,stop):
    st = process_time()
    q = challenge(1899968 if dev else 1894004)
    for i in range(start,stop,BLOCK):
        w = arrays(dev,i,'A2')['w'][:,:,-1]
        data = np.array([[leader(v,q) for v in row] for row in w])
        write(path(dev,i,'leaders'),score=data)
        print('through',i+8,'CPU s',process_time()-st)


def test(n):
    y = concat(True,n,'leaders')['score']
    cs = concat(True,n,'scoreA2',['freq','spec'])
    print('role',ROLE)
    for a in FULL:
        idx = [i for i,k in enumerate(KEYS) if k[0]==a]
        r = y[:,idx]
        print(a,'mean',r.mean((0,1,3)).round(4))
        if len(idx)<2:
            continue
        e = jstat(r@BASIS.T/28)
        z = jstat(cs['freq'][:,idx,-1])
        print(' J cos',e.mean(0).round(5),'se',(e.std(0)/np.sqrt(n)).round(5),
              'native wrong J',z.mean().round(5),'se',z.std()/np.sqrt(n))
        h = len(idx)//2
        diff = (r[:,:h]-r[:,h:]).mean((1,3))
        print('L-H',diff.mean(0).round(5),'SE',(diff.std(0)/np.sqrt(n)).round(5))


if __name__=='__main__':
    if sys.argv[1]=='test':
        test(int(sys.argv[2]))
    else:
        _,mode,i,j = sys.argv
        assert mode in ('dev','held')
        measure(mode=='dev',int(i),int(j))
