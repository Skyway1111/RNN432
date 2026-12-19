"""Optional from-scratch reproduction of the fresh, CPU-only replication."""
from hashlib import sha256
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from az.zoo import checkpoint, flat, initialize, training, update

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
MID,END = 32768,65536
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def native(value):
    if isinstance(value,dict):
        return {k:native(v) for k,v in value.items()}
    if isinstance(value,list):
        return [native(v) for v in value]
    return value.item() if isinstance(value,np.generic) else value


def trajectory(seed, part, middle=MID, end=END):
    state = training(initialize(seed))
    net, opt, sch = state
    rng = torch.Generator().manual_seed(seed+1000000)
    path = CACHE/f'{seed}.pt'
    if part=='end':
        blob = torch.load(path,map_location='cpu',weights_only=True)
        for obj,d in zip(state,blob['state']):
            obj.load_state_dict(d)
        rng.set_state(blob['rng'])
    for step in range(middle if part=='end' else 0, middle if part=='mid' else end):
        x = torch.randn(1024,10,generator=rng)
        update(state,x,x.argsort(-1)[:,-2])
    if part=='mid':
        torch.save(dict(state=native([obj.state_dict() for obj in state]),rng=rng.get_state()),path)
    n = middle if part=='mid' else end
    assert sch.last_epoch==n and opt.param_groups[0]['lr']==.01*(min(1.,n/16384)*max(.01,.01**(2*n/2**20)))
    w = flat(net).astype(np.float32)
    assert np.isfinite(w).all()
    return w


def preflight():
    w = checkpoint(0,0)
    np.testing.assert_array_equal(flat(initialize(0)),np.concatenate([x.ravel() for x in w]))
    trajectory(0,'mid',32,64)
    test = trajectory(0,'end',32,64)
    np.testing.assert_array_equal(test,trajectory(0,'full',32,64))
    print('s0 init and exact 32+32 resume true',torch.__version__)


def main():
    part = sys.argv[1]
    if part=='smoke':
        return preflight()
    for s in map(int,sys.argv[2:]):
        start = time.process_time()
        w = trajectory(s,part,end=2048 if part=='pilot' else END)
        output = CACHE/f'{part}{s}.npy'
        np.save(output,w)
        print(part,s,sha256(w.tobytes()).hexdigest(),f'{time.process_time()-start:.3f}',
              'CPU s',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'KiB')


if __name__=='__main__':
    main()
