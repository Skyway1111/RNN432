from jump_plan import *
spath=arena.parent/'spread'
spath.mkdir(exist_ok=True)
series=range(875000,875128)
ages0=(2048,4096,8192)
def pfile(s,key='source'):return spath/f'{key}_{s}.npz'
def obtain(job):
    s,model=job
    size=(16,10)
    p=pfile(s)
    if p.exists():return s
    state,g=zoo.prefix((s,model),ages0[0])
    snapshots=[zoo.snapshot(state)]
    for t in range(ages0[0]+1,ages0[-1]+1):
        x=torch.randn(1024,10,generator=g)
        zoo.update(state,x,x.argsort(dim=1,stable=True)[:,-2])
        if t in ages0:snapshots.append(zoo.snapshot(state))
    out=np.stack(snapshots)
    if s<series.start:
        np.testing.assert_array_equal(out,np.load(datafile(s,size))['states'][[ages.index(j) for j in ages0]])
    else:save(p,states=out)
    return s
def run(g):
    tic=process_time()
    jobs=[(s,zoo.initialize(s,(16,10))) for s in g]
    with ThreadPoolExecutor(2) as pool:
        for s in pool.map(obtain,jobs):print(s,process_time()-tic,flush=True)
    if min(g)>=series.start:
        h=sha256()
        for s in g:
            x=np.load(pfile(s))['states'];assert x.shape==(3,3,432) and np.isfinite(x).all()
            h.update(x.tobytes())
        print('prefix',g,h.hexdigest())
if __name__=='__main__':run(series if 'all' in sys.argv else (865000,))
