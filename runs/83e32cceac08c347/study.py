"""Fixed panels, unfiltered trajectories and paired suffix response."""
from itertools import combinations
from hashlib import sha256

from features import *

FULL = 'NEWPRGOI'
REPEAT = 'NEWPRG'
K0 = keyset('NEWP')
KEYS = keyset(FULL)
KEYB = keyset(REPEAT)
FIRST = [512,1024]
PHASES = np.cos((2*np.pi/10)*np.arange(1,6)[:,None]*np.arange(10))
PANEL = 4096
N = 384
DEVN = 64


def evaluation(dev):
    base = 1899964 if dev else 1894000
    x = np.vstack([np.random.default_rng(base+i).standard_normal((PANEL,10)) for i in range(2)])
    return prepare(x)


def path(dev,start,key):
    return WORK/f'{"dev" if dev else "held"}-{start:04}-{key}.npz'


def sha(arrays):
    sig = sha256()
    for k,v in arrays.items():
        sig.update(k.encode())
        sig.update(np.ascontiguousarray(v))
    return sig.hexdigest()


def write(file,**data):
    for k,v in data.items():
        assert np.isfinite(v).all(),k
    if file.exists():
        with np.load(file) as z:
            assert list(z.files)==list(data)
            for k,v in data.items():
                np.testing.assert_array_equal(v,z[k])
        print('replay',file.name,sha(data))
    else:
        np.savez(file,**data)
        print('write',file.name,sha(data))


def concat(dev,n,what,names=None,start=0):
    out = {}
    for i in range(start,start+n,BLOCK):
        with np.load(path(dev,i,what)) as z:
            for k in z.files if names is None else names:
                out.setdefault(k,[]).append(z[k])
    return {k:np.concatenate(v) for k,v in out.items()}


def collect(w,p,code,keys,save_answers=False):
    y = p[2]
    res = batch(w,p,True)
    win = res.pop('answer')
    n,a = w.shape[:2]
    q = win.reshape(n,a,-1,len(y))
    groups = np.empty((*q.shape[:3],3))
    freq = np.empty((*q.shape[:3],5))
    for i in range(n):
        for j,f in enumerate(keys):
            h = int(f[1])*(2 if f[0] in 'OI' else 1)
            v = code[i,int(f[0]=='P')]
            u,b = v[4],v[h]
            choices = q[i,j]
            groups[i,j] = np.stack([(u[choices]==b[y]).mean(-1),(b[choices]==b[y]).mean(-1),
                                    ((b[choices]==b[y])&(choices!=y)).mean(-1)],1)
            for l,c in enumerate(choices):
                dist = np.bincount((c-y)%10,minlength=10)
                freq[i,j,l] = (PHASES@dist-dist[0])/max(1,len(y)-dist[0])
    res['group'] = groups.reshape(*w.shape[:-1],3)
    res['freq'] = freq.reshape(*w.shape[:-1],5)
    if save_answers:
        res['win'] = win[...,-1,:] if w.ndim==4 else win
    return res


def record(dev,at,p,stage):
    cut = arrays(dev,at,'cut')
    q = cut['c']
    if stage=='cut':
        w = np.stack([cut['w'],cut['s'][:,:,0]],2)
        data = collect(w,p,q,K0)
        data.update(log=cut['log'],code=q)
    else:
        raw = arrays(dev,at,stage)
        keys = KEYS if stage[0]=='A' else KEYB
        assert list(raw['keys'])==keys
        w = raw['w']
        if stage[0]=='B':
            w = w[:,:,-1]
        data = collect(w,p,q,keys,stage[-1]=='2')
    write(path(dev,at,'score'+stage),**data)


def quartet(a,b,answers=False,y=None):
    # D(i,j)=.5 <a_i-a_j,b_i-b_j>. For choices use an implicit one-hot embedding.
    assert a.shape==b.shape and a.shape[1]==4
    within,across = [],[]
    for i,j in combinations(range(4),2):
        if answers:
            def agree(u,v):
                same = u==v
                if y is not None:
                    same &= u!=y
                return same.mean(-1)
            d = .5*(agree(a[:,i],b[:,i])+agree(a[:,j],b[:,j])-
                    agree(a[:,i],b[:,j])-agree(a[:,j],b[:,i]))
        else:
            d = .5*((a[:,i]-a[:,j])*(b[:,i]-b[:,j])).sum(-1)
        (within if i//2==j//2 else across).append(d)
    return np.stack([np.mean(across,0),np.mean(within,0)],-1)


def jstat(x):
    n = x.shape[1]//2
    z = (x[:,:n]-x[:,n:]).mean(1)
    return .5*(z[...,0]-z[...,3])


def profile(dev,n):
    x,p,y,m = evaluation(dev)
    for phase,grid,keys in [('cut',FIRST,K0),('A1',EARLY,KEYS),('A2',LATE,KEYS)]:
        z = concat(dev,n,'score'+phase)
        s = z['spec']
        for l,t in enumerate(grid):
            print('age',t,'J S/Y/M/O/dual, s.e. S/O, dtheta S/M/O, native/high/low accuracy')
            for a in [k for k in FULL if k+'0' in keys]:
                idx = [i for i,k in enumerate(keys) if k.startswith(a)]
                q = s[:,idx,l]
                r = z['ang'][:,idx,l]
                h = len(idx)//2
                u = z['task'][:,idx,l,:3].mean((0,1))
                if h:
                    J = jstat(q)
                    ang = (r[:,h:]-r[:,:h]).mean((0,1))
                    print(a,np.r_[J.mean(0),J.std(0)[[0,3]]/np.sqrt(n),ang[[0,2,3]],u].round(4))
                else:
                    print(a,q[:,:,0].mean((0,1)).round(3),q[:,:,3].mean((0,1)).round(3),u.round(4))
    n2 = min(16,n)
    z2 = concat(dev,n2,'scoreB2')
    for family in REPEAT[1:]:
        idx = [i for i,f in enumerate(KEYB) if f[0]==family]
        u,v = z['win'][:n2,idx],z2['win'][:,idx]
        ds = [quartet(u,v,True),quartet(u,v,True,y),quartet(u,u,True),
              quartet(z['spec'][:n2,idx,-1],z2['spec'][:,idx])]
        val = np.concatenate([q.reshape(n2,-1,2) for q in ds],1)
        print(family,'D: answers wrong same stream S Y M O dual')
        print(np.c_[val.mean(0),np.diff(val.mean(0),axis=1)*-1,np.diff(val,axis=2).std(0)/n2**.5].round(5))


def score(dev,start,stop,stages):
    st = process_time()
    p = evaluation(dev)
    for at in range(start,stop,BLOCK):
        for phase in stages:
            record(dev,at,p,phase)
        print('through',at+BLOCK,'CPU s',process_time()-st)


if __name__=='__main__':
    if sys.argv[1]=='devreport':
        profile(True,int(sys.argv[2]))
    else:
        _,mode,start,stop,*phases = sys.argv
        assert mode in ('dev','held')
        score(mode=='dev',int(start),int(stop),phases)
