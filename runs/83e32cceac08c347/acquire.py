"""Prefix teaching, transfer, and ordinary native continuation in fixed blocks."""
from hashlib import sha256

from train import *

FIELDS = dict(R=slice(16,272),I=slice(16),O=slice(272,None))
H = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)/2


def polar(base,lesson):
    delta = H.T@lesson.astype(float)
    u,s,v = np.linalg.svd(delta,full_matrices=False)
    # Closest centered, scaled regular tetrahedron of four displacements about N.
    edit = (H@u@v)*s.mean(-1)[:,None,None]
    x = base.astype(float)+edit
    err = x.astype('f').astype(float)-base
    actual = err@err.transpose(0,2,1)
    ideal = (np.eye(4)-.25)*(s.mean(-1)**2)[:,None,None]
    assert np.max(abs(actual-ideal))<1e-5
    return x.astype('f')


def transfer(cut,arms):
    native = cut[:,:1]
    src = dict(N=native,E=cut[:,1:5],W=cut[:,5:9],P=cut[:,9:13])
    for letter,k in FIELDS.items():
        dest = src[letter] = np.repeat(native,FAMILIES[letter],axis=1)
        donor = src['E'][:,::(4//FAMILIES[letter])]
        dest[:,:,0,k] = donor[:,:,0,k]
    if 'G' in arms:
        dest = src['G'] = np.repeat(native,4,axis=1)
        dest[:,:,0,16:272] = polar(native[:,:,0,16:272],src['E'][:,:,0,16:272])
    return np.concatenate([src[x] for x in arms],axis=1)


def save(dev,at,name,repeat,**data):
    sig = sha256()
    for k,v in data.items():
        sig.update(np.asarray(v).tobytes())
    path = filename(dev,at,name)
    if repeat:
        ref = arrays(dev,at,name)
        assert list(ref)==list(data)
        for k,v in data.items():
            np.testing.assert_array_equal(v,ref[k])
    else:
        assert not path.exists(),path
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp,**data)
        tmp.replace(path)
    print('exact replay' if repeat else 'acquire',path.name,sig.hexdigest())


def prefix(dev,at,tr,repeat):
    seed = (DEV if dev else HELD)+at
    c = np.stack([codes(seeds(dev,at+i)) for i in range(BLOCK)])
    tr.start(init(seed,BLOCK),0,stream(dev,at,0),labels(c))
    w,x = tr.frames((512,CUT))
    s = tr.state()
    np.testing.assert_array_equal(w[:,:,-1],s[:,:,0])
    log = tr.distance.cpu().numpy().reshape(BLOCK,13,4)
    save(dev,at,'cut',repeat,c=c,w=w[:,:,0],s=s,x=x,log=log)


def suffix(dev,at,tr,repeat,arm,branch,late):
    key = branch+'1'
    if late:
        pre = arrays(dev,at,key)
        state,t = pre['s'],EARLY[-1]
        assert list(pre['keys'])==keyset(arm)
    else:
        state,t = transfer(arrays(dev,at,'cut')['s'],arm),CUT
    phase = (1 if branch=='A' else 2) + 2*late
    tr.start(state,t,stream(dev,at,phase))
    w,x = tr.frames(LATE if late else EARLY)
    s = tr.state()
    np.testing.assert_array_equal(w[:,:,-1],s[:,:,0])
    kw = {} if late else dict(s=s)
    save(dev,at,branch+str(late+1),repeat,keys=np.array(keyset(arm)),w=w,x=x,**kw)


def check_transfers():
    data = np.random.default_rng(1899970).normal(size=(BLOCK,13,3,432)).astype('f')*.1
    allarms = ''.join(FAMILIES)
    z = transfer(data,allarms)
    keys = keyset(allarms)
    np.testing.assert_array_equal(z[:,:13],data)
    for i,k in enumerate(keys[13:],13):
        letter = k[0]
        field = FIELDS['R' if letter=='G' else letter]
        got = z[:,i].copy()
        if letter!='G':
            j = 1+int(k[1])*(4//FAMILIES[letter])
            np.testing.assert_array_equal(got[:,0,field],data[:,j,0,field])
        got[:,0,field] = data[:,0,0,field]
        np.testing.assert_array_equal(got,data[:,0])
    g = z[:,[keys.index('G'+str(j)) for j in range(4)],0,16:272].astype(float)
    lengths = np.linalg.norm(g[:,:,None]-g[:,None],axis=-1)
    for i in range(4):
        for j in range(i):
            np.testing.assert_allclose(lengths[:,i,j],lengths[:,1,0],atol=2e-7,rtol=0)
    print('all transfers isolate requested coordinates, distances agree',keys)


def run(dev,start,stop,stage,branch,arms,repeat=False):
    assert start%8==stop%8==0 and 0<=start<stop<=(128 if dev else 2048)
    assert stage in ('cut','early','late','both','all') and branch in ('A','B')
    clock = monotonic()
    pre = Chain(BLOCK,13,True) if stage in ('all','cut') else None
    tr = Chain(BLOCK,len(keyset(arms))) if stage!='cut' else None
    for at in range(start,stop,BLOCK):
        st = monotonic()
        if pre:
            prefix(dev,at,pre,repeat)
        if stage in ('early','both','all'):
            suffix(dev,at,tr,repeat,arms,branch,False)
        if stage in ('late','both','all'):
            suffix(dev,at,tr,repeat,arms,branch,True)
        print('block',at,'seconds',monotonic()-st,'total',monotonic()-clock)
    resources()


if __name__=='__main__':
    if sys.argv[1]=='check':
        check_transfers()
    else:
        _,mode,start,stop,stage,branch,arms,*extra = sys.argv
        assert mode in ('dev','held') and extra in ([],['replay'])
        run(mode=='dev',int(start),int(stop),stage,branch,arms,bool(extra))
