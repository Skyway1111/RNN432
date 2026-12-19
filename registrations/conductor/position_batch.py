from position_codes import *
dev=range(5,13)
held=range(866000,866048)
def output(path,**values):
    tem=path.with_suffix(".partial.npz")
    assert all(np.isfinite(x).all() for x in values.values())
    np.savez(tem,**values)
    os.replace(tem,path)
def individual(job):
    s,_=job
    path=folder/f'weights_{s}.npz'
    if not path.exists():
        b,a,r=actual(job,verify=s in (held.start, dev.start))
        output(path,b=b,a=a,r=r)
    return s
def train(group):
    tic=process_time()
    jobs=[prepare(s) for s in group]
    with ThreadPoolExecutor(2) as pool:
        for s in pool.map(individual,jobs):
            print(s,process_time()-tic,flush=True)
    for k in ('b','a','r'):
        print(k,sha256(np.stack([np.load(folder/f'weights_{s}.npz')[k] for s in group]).tobytes()).hexdigest())
if __name__=='__main__':
    if sys.argv[1]=='dev':train(dev)
    elif sys.argv[1]=='actual':train(held)
