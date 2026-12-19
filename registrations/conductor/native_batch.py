from native_trial import *

cohort=range(865000,865048)
@cache
def design(n):
    return [ndtri(qmc.Sobol(n,scramble=True,seed=k+n).random_base2(e)) for k,e in [(865700,14),(865740,16)]]
def estimate(job):
    s,size=job
    path=datafile(s,size,'forecast')
    if path.exists():return s,size
    d,n=size
    x,y=design(n)
    params=np.load(datafile(s,size))['states']
    allrows=[];diag=[];force=[]
    for j,(age,v) in enumerate(zip(ages,params)):
        w=field.unpack(v[0],d,n)
        H=response.curvature(w,x)
        g=natural_gradient(w,y)
        p,q=projection(v,size,age,g,H,2870000+s+n*100+j*1000)
        assert np.isfinite(p).all()
        allrows.append(p);diag.append(q);force.append(g)
    save(path,pred=np.stack(allrows),eta=np.stack(diag),grad=np.stack(force))
    return s,size
def intervene(job):
    s,size,net=job
    path=datafile(s,size,'trial')
    if path.exists():return s,size
    a=np.stack([train(job,j,pilot=s==cohort.start) for j in range(len(ages))])
    r=np.stack([train(job,j,('N',),True) for j in range(len(ages))])
    save(path,actual=a,repeat=r)
    return s,size
def main(k):
    tic=process_time();wall=perf_counter()
    jobs=[(s,size) for s in cohort for size in sizes[::-1] if datafile(s,size).exists()]
    assert len(jobs)>0
    if k=='forecast':
        fn=estimate
        for d,n in sizes:design(n)
    else:
        assert len(jobs)==3*len(cohort)
        fn=intervene
        jobs=[(s,size,initialize(s,size)) for s,size in jobs]
    with ThreadPoolExecutor(2) as pool:
        for item in pool.map(fn,jobs):print(*item,process_time()-tic,perf_counter()-wall,flush=True)
    if len(jobs)==3*len(cohort):
        for tag in ('prefix',k):
            for size in sizes:
                digests={}
                for s in cohort:
                    a=dict(np.load(datafile(s,size,tag)))
                    for name,v in a.items():
                        digests.setdefault(name,sha256()).update(np.ascontiguousarray(v).tobytes())
                for name,v in digests.items():print(tag,size,name,v.hexdigest())
if __name__=='__main__':
    assert sys.argv[1] in ('forecast','trial')
    main(sys.argv[1])
