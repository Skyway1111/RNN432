from pathlib import Path
from az import teachers,field
from az.zoo import initialize,flat,update,training
import numpy as np
import torch
from time import process_time,perf_counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from copy import deepcopy
import os,sys

torch.set_num_threads(1)
dir0=Path(__file__).resolve().parent/'adam_forks'
dir0.mkdir(exist_ok=True)
seeds=range(863000,863048)
times=(1,4,16,64)
def get_optimizer(state):
    net,opt,clock=state
    mvs=[np.concatenate([opt.state[p][k].numpy().ravel() for p in net.parameters()]) for k in ('exp_avg','exp_avg_sq')]
    return np.stack([flat(net),*mvs])
def get_state(model,arrays,step=4096):
    state=training(deepcopy(model))
    net,opt,sch=state
    off=0
    for p in net.parameters():
        def part(k):
            return torch.from_numpy(arrays[k,off:off+p.numel()].copy()).float().view_as(p)
        with torch.no_grad():p.copy_(part(0))
        opt.state[p]=dict(step=torch.tensor(float(step)),exp_avg=part(1),exp_avg_sq=part(2))
        off+=p.numel()
    lr=sch.lr_lambdas[0](step)*sch.base_lrs[0]
    sch.load_state_dict(dict(sch.state_dict(),last_epoch=step,_step_count=step+1,_last_lr=[lr]))
    opt.param_groups[0]['lr']=lr
    return state
def prefix(job,pilot=False,steps=4096):
    seed,model=job
    dest=dir0/f'prefix{seed}.npz'
    if dest.exists() and not pilot:return seed
    state=training(deepcopy(model))
    rng=torch.Generator().manual_seed(seed+1000000)
    for t in range(steps):
        x=torch.randn(1024,10,generator=rng)
        update(state,x,x.sort(dim=1,stable=True).indices[:,-2])
    prefix=get_optimizer(state)
    counter=rng.get_state().numpy().copy()
    if pilot:
        other=get_state(model,prefix,steps)
        assert other[1].param_groups[0]['lr']==state[1].param_groups[0]['lr']
        for _ in range(16):
            x=torch.randn(1024,10,generator=rng)
            y=teachers.batch(x)['N']
            for s in (state,other):update(s,x,y)
            np.testing.assert_array_equal(get_optimizer(state),get_optimizer(other))
    if steps==4096:
        np.savez(dest.with_suffix('.tmp.npz'),state=prefix,rng=counter)
        os.replace(dest.with_suffix('.tmp.npz'),dest)
    return seed
if __name__=='__main__':
    tic=process_time();wall=perf_counter()
    if 'pilot' in sys.argv:
        prefix((0,initialize(0)),True,128)
        print('pilot ok',process_time()-tic,flush=True)
        for i in [0,1]:
            prefix((i,initialize(i)),True)
            print(i,process_time()-tic,flush=True)
    else:
        jobs=[(s,initialize(s)) for s in seeds]
        with ThreadPoolExecutor(2) as pool:
            for seed in pool.map(prefix,jobs):print(seed,process_time()-tic,perf_counter()-wall,flush=True)
        print('prefix SHA256',sha256(np.stack([np.load(dir0/f'prefix{s}.npz')['state'] for s in seeds]).tobytes()).hexdigest())
