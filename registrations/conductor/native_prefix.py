from adam_prefix import *
from functools import partial,cache
from scipy.special import softmax,ndtri
from scipy.stats import qmc
from scipy.linalg import eigh

root=dir0.parent/'native'
root.mkdir(exist_ok=True)
ages=(512,1024,2048,4096,8192,16384)
horizons=(1,4,16,64,256)
sizes=((2,2),(4,3),(16,10))
def datafile(seed,size,tag='prefix'):
    return root/f'{tag}_{seed}_{size[0]}_{size[1]}.npz'
def save(path,**kwargs):
    p=path.with_suffix('.tmp.npz')
    np.savez(p,**kwargs)
    os.replace(p,path)
def train_prefix(job,steps=ages,test=False):
    seed,size,model=job
    path=datafile(seed,size)
    if not test and path.exists():return seed,size
    net=training(deepcopy(model))
    a=[];b=[]
    rng=torch.Generator().manual_seed(seed+1000000)
    for i in range(1,steps[-1]+1):
        x=torch.randn(1024,size[1],generator=rng)
        y=x.sort(dim=1,stable=True).indices[:,-2]
        update(net,x,y)
        if i in steps:
            a.append(get_optimizer(net))
            b.append(rng.get_state().numpy().copy())
            if test:
                branch=get_state(model,a[-1],i)
                assert branch[2].get_last_lr()==net[2].get_last_lr()
                for _ in range(2):
                    update(branch,x,y)
                    update(net,x,y)
                    np.testing.assert_array_equal(get_optimizer(net),get_optimizer(branch))
    if not test:save(path,states=np.stack(a),rng=np.stack(b))
    return seed,size

def run(seeds,sizes=sizes):
    t=process_time();u=perf_counter()
    jobs=[(seed,size,initialize(seed,size)) for seed in seeds for size in sizes]
    with ThreadPoolExecutor(2) as pool:
        for s in pool.map(train_prefix,jobs):print(*s,process_time()-t,perf_counter()-u,flush=True)
if __name__=='__main__':
    for size in sizes:
        train_prefix((0,size,initialize(0,size)),(128,),True)
    print('small checks passed',flush=True)
    run(range(2))
