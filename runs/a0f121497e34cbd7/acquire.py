"""Blind acquisition. Fresh data on the start axis, reused across matched forks only."""
import sys
from time import monotonic
from spec import *

# Four sections after release, each at most 2^18 updates.
BREAKS = (0,CUT,STOP,262144,524288,786432,END)


def keys(i):
    return np.array([INPUT+i+200*j for j in range(len(BREAKS)-1)])


def path(stage,i,p=0):
    return CACHE/f'{stage}_{i}_{p}.npz'


def put(file,**row):
    if file.exists():
        prev = data(file)
        assert prev.keys()==row.keys()
        for k,val in row.items():
            np.testing.assert_array_equal(prev[k],val,err_msg=k)
        tag = 'REPLAY'
    else:
        tmp = file.with_suffix('.partial.npz')
        np.savez(tmp,**row)
        tmp.rename(file)
        tag = 'SAVED'
    print(tag,file.name,digest(*row.values()))


def sections(tr,i,state,first,last,ids=None):
    tic = monotonic()
    for stage in range(first,last):
        t,u = BREAKS[stage:stage+2]
        tr.start(state,t,int(keys(i)[stage]),ids)
        out = tr.frames([a for a in GRID if t<a<=u])
        state = out['state']
        print('batch',i,'arms',tr.a,'at',u,'elapsed',round(monotonic()-tic,3))
        yield out


def ordinary(i,upto=6):
    from train import Chain,init
    tr = Chain(GROUP)
    initial = init(FIRST+i,GROUP)
    runs = list(sections(tr,i,initial,0,upto))
    w = np.concatenate([initial[:,:1],*[out['w'][:,0] for out in runs]],1)
    x = np.concatenate([out['x'] for out in runs],1)
    put(path('ordinary' if upto==6 else 'repeat',i),w=w,x=x,cut=runs[0]['state'][:,0],
        stop=runs[1]['state'][:,0],last=runs[-1]['state'][:,0])
    if upto<6:
        src = data(path('ordinary',i))
        np.testing.assert_array_equal(w,src['w'][:,:w.shape[1]])
        np.testing.assert_array_equal(x,src['x'][:,:x.shape[1]])
        for k,z in [('cut',runs[0]),('stop',runs[1])]:
            np.testing.assert_array_equal(z['state'][:,0],src[k])
        print('independent prefix replay exact through',BREAKS[upto])


def active(i):
    from train import Chain
    src = data(path('ordinary',i))
    idx = sites(src['cut'][:,0])
    tr = Chain(GROUP,ARMS,True)
    out, = sections(tr,i,src['cut'],1,2,idx)
    np.testing.assert_array_equal(out['x'],src['x'][:,len(EARLY)-1:len(EARLY)-1+len(ACTIVE)])
    np.testing.assert_array_equal(out['w'][:,0],src['w'][:,len(EARLY):len(EARLY)+len(ACTIVE)])
    np.testing.assert_array_equal(out['state'][:,0],src['stop'])
    print('exact native probes, trajectory and Adam at 65536')
    put(path('active',i),ids=idx,**out)


def late(i,p,start,end):
    from train import Chain
    arms = LONG[2*p:2*p+2]
    assert len(arms)==2 and 2<=start<end<=6
    tr = Chain(GROUP,arms)
    if start==2:
        src = data(path('active',i))['state'][:,[ARMS.index(a) for a in arms]]
    else:
        src = data(path(f'late{start-1}',i,p))['state']
    ordinary_x = data(path('ordinary',i))['x']
    for j,out in enumerate(sections(tr,i,src,start,end),start):
        begin = GRID.index(BREAKS[j])
        np.testing.assert_array_equal(out['x'],ordinary_x[:,begin:begin+out['x'].shape[1]])
        put(path(f'late{j}',i,p),**out)


def combined(kind,keys_):
    rows = [data(path(kind,i)) for i in range(0,COUNT,GROUP)]
    return [np.concatenate([x[k] for x in rows]) for k in keys_]


def publish():
    w,x = combined('ordinary',('w','x'))
    assert w.shape==(COUNT,len(GRID),432) and w.dtype==np.float32
    assert x.shape==(COUNT,len(GRID)-1,3,10)
    print('n / grid / nonfinite W count',len(w),len(GRID),(~np.isfinite(w[:,-1]).all(1)).sum())
    print('unique x probes across starts and ages',np.unique(x.reshape(-1,10),axis=0).shape[0],'of',x.size//10)
    assert np.unique(x.reshape(-1,10),axis=0).shape[0]==x.size//10
    put(HERE/'ordinary.npz',W=w[:,-1],earlier=w[:,:-1],steps=np.array(GRID),
        init=FIRST+np.arange(COUNT),data_keys=np.stack([keys(i//GROUP*GROUP) for i in range(COUNT)]),
        breaks=np.array(BREAKS),x=x)
    print('W SHA256',digest(w[:,-1]))


def pack():
    ids,w,log = combined('active',('ids','w','log'))
    put(HERE/'active.npz',ids=ids,w=w[:,1:],arms=np.array(ARMS[1:]),steps=np.array(ACTIVE),log=log)
    for p in range(len(LONG)//2):
        rows = []
        for i in range(0,COUNT,GROUP):
            paths = [path(f'late{j}',i,p) for j in range(2,6)]
            if not all(f.exists() for f in paths):
                break
            rows.append(np.concatenate([data(f)['w'] for f in paths],axis=2))
        if rows:
            put(HERE/f'late{p}.npz',w=np.concatenate(rows),arms=np.array(LONG[2*p:2*p+2]),steps=np.array(RETURN))


if __name__=='__main__':
    name = sys.argv[1]
    f = dict(ordinary=ordinary,active=active,late=late,publish=publish,pack=pack)[name]
    args = list(map(int,sys.argv[2:]))
    if args:
        from train import resources
        assert args[0] in range(0,COUNT,GROUP)
    f(*args)
    if args:
        resources()
