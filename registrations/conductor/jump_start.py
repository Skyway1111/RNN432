from jump import *
starts=range(871000,871096)
def target(s,z,tag='cut'):return arena/f'{tag}-{z[0]}-{s}.npz'
def obtain(job):
    s,z,net=job
    path=target(s,z)
    if not path.exists():
        v=zoo.snapshot(zoo.prefix((s,net),AGE)[0])
        if s<starts.start:np.testing.assert_array_equal(v,np.load(datafile(s,z))['states'][ages.index(AGE)])
        else:save(path,state=v)
    return s,z
def digest(g,z,tag):
    h={}
    for s in g:
        with np.load(target(s,z,tag)) as f:
            for k,v in f.items():
                assert np.isfinite(v).all()
                h.setdefault(k,sha256()).update(v.tobytes())
    for k,v in h.items():print('sha256',tag,z,k,v.hexdigest(),flush=True)
def launch(g,fn,tag,models=False,threads=2):
    jobs=[(s,z,zoo.initialize(s,z) if models else None) for s in g for z in sizes[::-1]]
    tic=process_time()
    with ThreadPoolExecutor(threads) as pool:
        for s,z in pool.map(fn,jobs):print(tag,s,z,process_time()-tic,flush=True)
    if g==starts:
        for z in sizes:digest(g,z,tag)
if __name__=='__main__':launch(starts if 'train' in sys.argv else range(865002,865003),obtain,'cut',True)
