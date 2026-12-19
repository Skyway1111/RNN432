"""Frozen cohorts and data collection. These commands never use response labels for selection."""
from sim import (np, initial, digest, save, load, trial, rows, collect, ROOT, TMP,
                 WARM, LATE, TIMES, engine, radius, supports, CONTRAST, time)
import sys

FLOW = ['N','L','V','N1','Nu1','N256','N1536','P24/1','P24/1536','P24/u1536','ownV']
CURVES = ['N',*FLOW[3:-1]]
STAGE = dict(U=10,N=20,L=30,V=40)
SIZES = dict(U=640,N=160,L=128,V=144)
SCREENS = dict(N=2048,L=5120,V=15000)
LANDMARKS = np.array([128,256,512,768,1024,1536,2048,3072,4096,8192,12288,WARM,LATE])
WARM_FRAMES = np.array([1024,2048,4096,8192,WARM])
EXTRA = {'N':['N::16','N::256','N:::s256','N:::s768','N:::s1536','N:::s-1536',
              'N1','Nu1','N1536','ownN','minN','L'],
         'L':['L::16','L::256','minN','ownN','N','V'],
         'V':['V::16','V::256','V1','ownV','minV','add','remove','N']}
MATCH = ['first','second','square','flip',':1','::global','::layer','::clock','::layers']


def methods(group,kind):
    if kind=='pred':
        arms=FLOW if group=='U' else [group,'N:race','L:race','V:race']
    elif kind=='long':
        arms=['N','V','L','P24/1','P24/1536','N:race']
    elif kind=='rep':
        arms=['N','V','L','N::1'] if group=='U' else [group,group+':square',group+'::1']
    elif kind=='stock':
        arms=['N','L','V'] if group=='U' else [group,group+':square']
    else:
        assert kind=='train'
        arms=FLOW+['N::1','remove'] if group=='U' else [group,*[group+':'+t for t in MATCH],*EXTRA[group]]
    return arms+['native']


def names(group,kind):
    return [x.split(':')[0] if x=='native' else x for x in methods(group,kind)]


def jobs(group,kind):
    settings=dict(times=LANDMARKS,stage=STAGE[group],end=WARM)
    if kind=='pred': settings.update(block=8,end=4096)
    if kind=='long': settings.update(block=8,times=WARM_FRAMES)
    if kind=='rep': settings.update(end=LATE,stage=STAGE[group]+50)
    if kind=='stock': settings.update(block=-1)
    return methods(group,kind),settings


def batches(tag,seq,fn,size=16):
    engine()
    radius()
    parts=[]
    for j in range(0,len(seq),size):
        f=TMP/f'{tag}-{j}.npz'
        start=time.process_time()
        todo=seq[j:j+size]
        if f.exists():
            z=load(f.with_suffix(''))
            np.testing.assert_array_equal(z['seed'],[item[0] for item in todo])
        else:
            z=collect(rows(todo,fn))
            np.savez(f,**z)
        parts.append(z)
        print(tag,'through',j+len(todo),'CPU',round(time.process_time()-start,2),flush=True)
    z={k:np.concatenate([row[k] for row in parts]) for k in parts[0]}
    save(tag,z)
    return z


def screenrow(job):
    seed,w=job
    names=[g for g,limit in SCREENS.items() if seed<2122000+limit]
    t=trial(job,names,block=8,end=4096,times=np.array([2048,3072,4096]))
    u=np.full((3,3,4),-1,np.int8)
    u[:,-len(names):]=supports(t['snaps']).reshape(3,-1,4)
    return dict(seed=seed,start=w,side=u)


def screen():
    seeds=np.arange(2122000,2122000+max(SCREENS.values()))
    z=batches('screen',list(zip(seeds,initial(seeds))),screenrow,256)
    for g in SCREENS:
        v=mark(g,z)
        print('screen',g,len(v),np.unique(v,return_counts=True))


def mark(group,z):
    i=list(SCREENS).index(group)
    side=z['side'][:SCREENS[group],-1,i]
    assert (side>=0).all()
    return (side==3)@CONTRAST


def selection(group):
    if group=='U':
        seed=np.arange(2120000,2120000+SIZES[group])
        return seed,initial(seed)
    z=load('screen')
    ix=np.flatnonzero(mark(group,z))[:SIZES[group]]
    return z['seed'][ix],z['start'][ix]


def sample(group,kind,n=None):
    names,settings=jobs(group,kind)
    seed,w=selection(group)
    if n is not None:
        seed,w=seed[:n],w[:n]
    def fn(item):
        z=trial(item,names,**settings)
        if kind in ('pred','long'):
            for k in ('info','cutinfo','cut','fourth'): del z[k]
        return z
    tag=kind+group
    z=batches(tag,list(zip(seed,w)),fn,32 if kind in ('pred','long') else 8)
    if kind=='pred' and group!='U':
        y=supports(z['snaps'][:,-1,:4])
        u=load('screen')['side'][seed-2122000,-1,list(SCREENS).index(group)]
        np.testing.assert_array_equal(y,u)
    print(tag,settings,names,flush=True)


def verify_screen():
    z=load('screen')
    for i in [0,2047,2048,5119,5120,14999]:
        actual=screenrow((z['seed'][i],z['start'][i]))
        for k in actual: np.testing.assert_array_equal(z[k][i],actual[k])
    print('Exact screen replay and counts',digest(z))
    for g in SCREENS:
        v=mark(g,z)
        print(g,len(v),np.unique(v,return_counts=True))


def dry():
    z=initial([2139400,2139401])
    lib=engine()
    radius()
    for s in [2122000,2124048,2127120]:
        f=screenrow((s,z[0]))
        print('dry screen shapes use dev W and no samples',f['side'].shape)
    for g in STAGE:
        for kind in ['pred','train','rep','stock']+(['long'] if g=='U' else []):
            names,kw=jobs(g,kind)
            # One cheap preflight per design before any acquisition.
            kw.update(end=1536)
            a=trial((2139400,z[0]),names,**kw)
            assert a['snaps'].shape[1]==4*(len(names)-1)+1
            assert np.max(a['info'][:,4:])<1.e-12
            print('preflight',g,kind,a['snaps'].shape,digest(a)[:12])


if __name__=='__main__':
    name,*args=sys.argv[1:]
    if name=='screen': screen()
    elif name=='dry': dry()
    elif name=='verify_screen': verify_screen()
    elif name=='forecast':
        for g in STAGE: sample(g,'pred')
        sample('U','long')
    else: sample(args[0],name,int(args[1]) if len(args)>1 else None)
