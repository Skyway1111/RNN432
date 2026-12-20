"""Independent AdamW learners in a batch, ordinary second-argmax recipe."""
import hashlib
import sys
import time
from pathlib import Path
import numpy as np
import torch as th
from az import zoo

def train(n, d, count, steps, offset=0):
    seeds = [5581000 + offset + i for i in range(count)]
    nets = [zoo.initialize(s, (d, n)) for s in seeds]
    params = [th.nn.Parameter(th.stack(p)) for p in zip(*(net.parameters() for net in nets))]
    wi, wh, wo = params
    rngs = [th.Generator().manual_seed(s+1000) for s in seeds]
    opt = th.optim.AdamW(params, lr=.04/np.sqrt(d), weight_decay=.001)
    sched = th.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.,t/16384)*max(.01,.01**(2*t/2**20)))
    single = zoo.training(nets[0])
    begin = time.perf_counter()
    for t in range(steps):
        x = th.stack([th.randn(1024, n, generator=g) for g in rngs])
        labels = x.sort(dim=-1, stable=True).indices[..., -2]
        opt.zero_grad(set_to_none=True)
        h = th.relu(x[:, :, 0, None]*wi.transpose(1,2))
        for i in range(1,n):
            h = th.relu(th.baddbmm(x[:, :, i, None]*wi.transpose(1,2), h, wh.transpose(1,2)))
        z = th.bmm(h, wo.transpose(1,2))
        loss = th.nn.functional.cross_entropy(z.flatten(0,1), labels.flatten(), reduction='sum')/1024
        loss.backward()
        opt.step()
        sched.step()
        if t < 4:
            zoo.update(single, x[0], labels[0])
            delta = max((p[0]-q).abs().max().item() for p,q in zip(params, nets[0].parameters()))
            assert delta < 2e-6, delta
        if t in [3,31,1023,4095,8191,steps-1]:
            print('train', n,d,count,'age',t+1,'single_delta_at_4_or_earlier',delta,'wall',round(time.perf_counter()-begin,3))
    w = th.cat([p.detach().flatten(1) for p in params],1).numpy()
    print('torch',th.__version__,'initializations',seeds,'batches +1000 shape (1024,n) float32',
          'sha256',hashlib.sha256(w.tobytes()).hexdigest())
    return w

if __name__ == '__main__':
    n,d,count,steps,offset = map(int,sys.argv[1:6])
    w = train(n,d,count,steps,offset)
    dest = Path(__file__).parent / sys.argv[6]
    if dest.is_file():
        np.testing.assert_array_equal(w, np.load(dest))
        print('replay identical')
    else:
        np.save(dest, w)
