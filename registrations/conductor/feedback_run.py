from adam_feedback import *

def first_force(w,panel):
    x,delta=panel
    return unpack(*gradients(w,x,delta[:,None]))[0]
def design_force(seed,n=2**17):
    x=np.random.default_rng(seed).normal(size=(n,10))
    y=teachers.labels(x)
    return x,np.eye(10)[y['N']]-np.eye(10)[y['Z']]
def calibrate(s,design,check=False):
    panels,x=design
    start=payload(s)['state']
    w=field.unpack(start[0],16,10)
    g=np.stack([first_force(w,p) for p in panels])
    matrices=gram(w,x)
    H,I,S,K=ablations(s,start,matrices)
    v=start[2]/(1-.999**4096)
    p=(np.sqrt(v)+1e-8)**(-.5)
    pred=[];largest=[]
    for A in (H,I,S,K):
        ev,u=spectrum(A,p)
        largest.append(ev[0])
        r=response(g.mean(0)[None],p,u,transfer_fb(ev))[:,0]
        if check:
            m,z=np.zeros_like(p),np.zeros_like(p)
            for t in range(4096,4160):
                rate=.01*(t/16384*.01**(2*t/2**20))
                m=.9*m+.1*(g.mean(0)+A@z)
                z=(1-.001*rate)*z-rate*p**2*m
                if t+1-4096 in stops:np.testing.assert_allclose(z,r[stops.index(t+1-4096)],atol=2e-9,rtol=1e-8)
        pred.append(r)
    pred.append(-transfer_fb(np.zeros(1))*p**2*g.mean(0))
    if check:
        np.testing.assert_allclose(np.diag(S),np.diag(H))
        np.testing.assert_allclose(np.linalg.eigvalsh(S),np.linalg.eigvalsh(H),atol=1e-10)
        np.testing.assert_allclose((p**2)@np.diag(K),(p**2)@np.diag(H),atol=1e-10)
        for a in pred[1:]:np.testing.assert_allclose(pred[0][0],a[0],atol=1e-11)
    return dict(g=g,grams=matrices,forecast=np.stack(pred),largest=largest)

def read(s,k='pre'):
    return dict(np.load(rootfb/f'{k}{s}.npz'))
def prepare_job(item,kind):
    s,obj=item
    path=rootfb/f'{kind}{s}.npz'
    if path.exists():return s
    if kind=='pre':
        result=calibrate(s,obj,s==cohort.start)
    else:
        grams=read(s)['grams']
        result=dict(actual=paired(s,obj,grams,s==cohort.start),repeat=paired(s,obj,grams,s==cohort.start,True))
    np.savez(path.with_suffix('.tmp.npz'),**result)
    os.replace(path.with_suffix('.tmp.npz'),path)
    return s
def design(k=14):
    x=ndtri(qmc.Sobol(10,scramble=True,seed=864603).random_base2(k))
    return [design_force(s,2**(k+3)) for s in (864600,864601)],x
def run(kind):
    tic=process_time();wall=perf_counter()
    if kind=='pilot':
        out=calibrate(863000,design(10),True)
        print('pilot',out['forecast'].shape,process_time()-tic)
        return
    if kind=='pre':
        a=design()
        job=[(s,a) for s in cohort]
    else:
        job=[(s,initialize(s)) for s in cohort]
    with ThreadPoolExecutor(2) as pool:
        for s in pool.map(lambda pair:prepare_job(pair,kind),job):
            print(s,process_time()-tic,perf_counter()-wall,flush=True)
    for name in read(cohort.start,kind):
        d=sha256()
        for s in cohort:d.update(np.ascontiguousarray(read(s,kind)[name]).tobytes())
        print(name,d.hexdigest())
if __name__=='__main__':
    assert sys.argv[1] in ('pilot','pre','train')
    run(sys.argv[1])
