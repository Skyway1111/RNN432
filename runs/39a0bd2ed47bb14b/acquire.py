"""Regenerate prefix states, synchronized intervention arms, release and independent control."""
from train import *

FIRST = F
TOTAL = 1280
BLOCK = 64
PRE = (4096,CUT)
ACTIVE = (CUT+1,CUT+64,CUT+512,*range(CUT+4096,MID+1,4096))
LATE = (MID+1024,MID+4096,MID+8192,MID+16384,END)
GROUP = 8


def path_for(stage,first):
    return CACHE/f'{stage}_{first}.npz'


def saved(stage,first,key=None):
    with np.load(path_for(stage,first)) as z:
        return dict(z) if key is None else z[key]


def store(stage,first,data,replay=False):
    path = path_for(stage,first)
    for k,v in data.items():
        assert np.isfinite(v).all(),(k,v.shape)
    if replay:
        ref = saved(stage,first)
        assert list(ref)==list(data)
        for key in data:
            np.testing.assert_array_equal(ref[key],data[key])
    else:
        assert not path.exists()
        tmp = CACHE/f'tmp{stage}{first}.npz'
        np.savez(tmp,**data)
        tmp.rename(path)
    return digest(*data.values())


def development():
    from risk import forecasts
    w = np.load(CACHE/'original.npy')
    early = previous()[:,0]
    out = forecasts(w,early)
    print('Archived cut forecasts, state, features, sites',digest(w),digest(*out.values()))
    print('cut source then three receivers, control sender then control receivers')
    for i,row in enumerate(out['sites']):
        print(813000+i,*row)
    np.savez(CACHE/'devpred.npz',**out)


def prefixes(tr,first,n):
    tr.start(make_init(first,n),0,first+1000000)
    return tr.frames(0,PRE)


def interventions(tr,state,sites,first,n):
    tr.start(state,CUT,first+2000000,sites)
    start = time.monotonic()
    out = tr.frames(CUT,ACTIVE)
    a = out['log']
    lens = a[:,:,0]
    err = abs(lens[:,:-1]/lens[:,0:1]-1).max()
    assert err<1e-5
    np.testing.assert_array_equal(a[:,ARMS.index('B'),4],0)
    for k in 'GH':
        np.testing.assert_array_equal(a[:,ARMS.index(k),3],a[:,ARMS.index(k),4])
    return out


def pieces(parts):
    return {key:np.concatenate([v[key] for v in parts]) for key in parts[0]}


def job(tr,stage,first,n):
    if stage=='prefix':
        return prefixes(tr,first,n)
    if stage=='repeat':
        base = saved('prefix',first,'state')
        tr.start(base,CUT,first+3000000)
        return tr.frames(CUT,(*ACTIVE,*LATE))
    if stage=='release':
        state = saved('active',first,'state')[:,[ARMS.index(a) for a in AFTER]]
        tr.start(state,MID,first+4000000)
        return tr.frames(MID,LATE)
    if stage=='active':
        base = saved('prefix',first,'state')[:,0]
        with np.load(CACHE/'pred.npz') as z:
            ids = z['sites'][first-FIRST:first-FIRST+n]
    else:
        assert stage=='archive'
        base = np.load(CACHE/'original.npy')[:n]
        with np.load(CACHE/'devpred.npz') as z:
            ids = z['sites'][:n]
    return pieces([interventions(tr,base[j:j+GROUP],ids[j:j+GROUP],first+j,GROUP) for j in range(0,n,GROUP)])


def run_jobs(stage,first,n,replay=False):
    kernel = setup()
    assert n>0
    if stage=='archive':
        assert n in (GROUP,BLOCK) and first==813000
    elif stage!='smoke':
        assert (first-FIRST)%BLOCK==0 and FIRST<=first<first+n<=FIRST+TOTAL and n%BLOCK==0
    if stage=='smoke':
        tr = Trainer(kernel,GROUP,ARMS)
        A = job(tr,'archive',813000,GROUP)
        print('smoke all active branches',digest(*A.values()))
        B = Trainer(kernel,GROUP,AFTER)
        B.start(A['state'][:,[ARMS.index(a) for a in AFTER]],MID,F+4000000)
        b = B.frames(MID,[MID+1,MID+256])
        tr = Trainer(kernel,GROUP)
        tr.start(A['state'][:,0],MID,F+4000000)
        single = tr.frames(MID,[MID+1,MID+256])
        np.testing.assert_array_equal(b['x'],single['x'])
        np.testing.assert_array_equal(b['state'][:,0],single['state'][:,0])
        print('release shares input and unedited outcome exactly vs solo, 256 updates')
        tr.start(A['state'][:,1],MID,F+4000000)
        tr.advance(256)
        np.testing.assert_array_equal(b['state'][:,1],tr.state()[:,0])
        print('record arm released identically to solo')
        return
    tr = Trainer(kernel,GROUP,ARMS) if stage in ('archive','active') else Trainer(kernel,BLOCK,AFTER if stage=='release' else 'N')
    for i in range(first,first+n,BLOCK):
        start = time.monotonic()
        out = job(tr,stage,i,min(BLOCK,n))
        sig = store(stage,i,out,replay)
        print('exact replay' if replay else 'saved',stage,i,out['w'].shape,sig,'seconds',round(time.monotonic()-start,3))


if __name__=='__main__':
    if sys.argv[1]=='dev':
        development()
    else:
        for arg in sys.argv[1:]:
            stage,start,n,*other = arg.split(',')
            run_jobs(stage,int(start),int(n),bool(other))
        resources()
