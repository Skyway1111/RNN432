"""Acquire blinded prefixes, event states, forecasts and independent continuations in restartable blocks."""
from study import *

N=192
UNSELECTED=256
STEP=8


def store(path,z):
    if path.exists(): raise FileExistsError(path)
    for name,x in z.items():
        if np.issubdtype(x.dtype,np.number) and not np.isfinite(x).all(): raise ValueError(name)
    np.savez_compressed(path,**z)
    print(path.name,len(z['seed']),digest(*z.values()),'bytes',path.stat().st_size,flush=True)


def prepare():
    build();kernel_polar()
    for name,n,ordinary in [('screen',N,False),('ordinary_prefix',UNSELECTED,True)]:
        path=TMP/(name+'.npz')
        if not path.exists():
            store(path,select(n,ordinary))
    panel=take(load(TMP/'screen.npz'),N)
    assert len(panel['seed'])==N
    print('cohort',N,panel['seed'][[0,-1]],'U,D',np.bincount(panel['branch']),digest(*panel.values()))
    path=TMP/'events.npz'
    if not path.exists():
        all_events=[]
        for left in range(0,N,16):
            all_events.extend(paired(event,[row(panel,i) for i in range(left,left+16)]))
            print('stopped at first negative or censored',left+16,flush=True)
        store(path,stack(all_events))
    store(TMP/'predictions.npz',make_predictions(panel,load(path)))


def agenda(root):
    return take(load(root/'screen.npz'),N),load(root/'events.npz'),load(root/'predictions.npz')


def collect(kind,start,stop):
    assert start%STEP==stop%STEP==0
    build()
    if kind=='ordinary':
        panel=load(TMP/'ordinary_prefix.npz')
        work=lambda i:special(kind,row(panel,i))
    else:
        panel,e,f=agenda(TMP)
        work=lambda i:special(kind,row(panel,i),row(e,i),row(f,i))
    assert 0<=start<stop<=len(panel['seed'])
    for begin in range(start,stop,STEP):
        t=time.process_time()
        path=TMP/f'{kind}-{begin:03}.npz'
        if path.exists(): raise FileExistsError(path)
        rows=stack(list(paired(work,range(begin,begin+STEP))))
        if kind=='event':
            other=load(TMP/f'base-{begin:03}.npz')
            i=list(BASE).index('Z')
            np.testing.assert_array_equal(rows['warm'][:,0],other['w'][:,13,i])
            np.testing.assert_array_equal(rows['later'][:,:,0],other['w'][:,14:,i])
            np.testing.assert_array_equal(np.minimum(other['first'][:,0,i],WARM+1),e['t'][begin:begin+STEP])
        store(path,rows)
        print(kind,begin,'CPU',round(time.process_time()-t,3),flush=True)


def pack():
    for name in ['screen','ordinary_prefix','events','predictions']:
        store(HERE/(name+'.npz'),load(TMP/(name+'.npz')))
    for kind in ['base','event','ordinary','altbase','alternate']:
        paths=sorted(TMP.glob(kind+'-[0-9]*.npz'))
        if not paths: continue
        rows=[load(p) for p in paths]
        z={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        ref=load(HERE/('ordinary_prefix.npz' if kind=='ordinary' else 'events.npz'))
        np.testing.assert_array_equal(z['seed'],ref['seed'][:len(z['seed'])])
        if kind in ('base','event','ordinary'): assert len(ref['seed'])==len(z['seed'])
        store(HERE/(kind+'.npz'),z)


if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    if sys.argv[1]=='prepare': prepare()
    elif sys.argv[1]=='pack': pack()
    else: collect(sys.argv[1],*map(int,sys.argv[2:]))
