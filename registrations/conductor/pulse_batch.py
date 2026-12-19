from pulse import *
group=range(867000,867128)
def file(s,size,tag):return outdir/f'{tag}_{s}_{size[0]}.npz'
def prefix(job):
    s,size,model=job
    path=file(s,size,'state')
    if not path.exists():
        v=zoo.snapshot(zoo.prefix((s,model),AGE)[0])
        if s<group.start:
            np.testing.assert_array_equal(v,np.load(datafile(s,size))['states'][ages.index(AGE)])
        else:save(path,state=v)
    return s,size
def estimate_pulse(job):
    s,size,model=job
    path=file(s,size,'model')
    if not path.exists():
        state=np.load(file(s,size,'state'))['state']
        f=forecast(s,size,state)
        assert all(np.isfinite(v).all() for v in f.values())
        save(path,**f)
    return s,size
def experiment(job):
    s,size,model=job
    path=file(s,size,'trial')
    if not path.exists():
        v=np.load(file(s,size,'state'))['state']
        a=train(s,size,v,model,check=(s==group.start))
        assert np.isfinite(a).all()
        save(path,actual=a)
    return s,size
def run(tag):
    tic=process_time()
    if tag=='test':
        for z in sizes:
            prefix((865000,z,zoo.initialize(865000,z)))
            print('verified first prefix',z,process_time()-tic,flush=True)
        return
    for z in sizes:panel(z[1],867800,13);panel(z[1],867810,14)
    jobs=[(s,z,zoo.initialize(s,z) if tag!='model' else None) for s in group for z in sizes[::-1]]
    with ThreadPoolExecutor(2) as pool:
        for s,size in pool.map(dict(state=prefix,model=estimate_pulse,trial=experiment)[tag],jobs):
            print(tag,s,size,process_time()-tic,flush=True)
    for size in sizes:
        hashes={}
        for s in group:
            p=file(s,size,tag)
            with np.load(p) as archive:
                for k,d in archive.items():
                    assert np.isfinite(d).all()
                    hashes.setdefault(k,sha256()).update(d.tobytes())
        for k,v in hashes.items():print('sha256',tag,size,k,v.hexdigest())
if __name__=='__main__':run(sys.argv[1])
