"""Fresh independent standard B1024 learners. No scoring here."""
import sys
from pathlib import Path
from time import process_time, perf_counter
import numpy as np
from az.learner import initial, advance

D = Path(__file__).resolve().parent
AGES = [16384, 65536, 1048576]


def train(j, end, start=0, state=None):
    seed = 5649000 if j == -1 else 5640000 + j
    g = np.random.default_rng([5649000] if j == -1 else [5641000,j])
    if state is None:
        state = initial(seed)
    else:
        g.bit_generator.state = state[1]
        state = state[0].copy()
    x = np.empty((256,10,1024),np.float32)
    out = []
    for k in range(start,end,len(x)):
        g.standard_normal(x.shape,dtype=np.float32,out=x)
        advance(state,k,x)
        if k+len(x) in AGES:
            out.append(state[0].copy())
        if j==-1 and k==0:
            assert state.dtype==np.float32 and np.isfinite(state).all()
            t0 = process_time()
            v0 = perf_counter()
    assert np.isfinite(state).all()
    if j==-1:
        c = (process_time()-t0)/(end-len(x))
        print("pilot",seed,end,"s/update",c,"wall",perf_counter()-v0,"norm",np.linalg.norm(state[0]))
        n = min(64,int(1250/(65536*c))//4*4)
        print("N",n,"K max",min(8,int((1950/c-n*65536)//(1048576-65536))))
    return np.array(out), (state, g.bit_generator.state)


if __name__ == '__main__':
    if sys.argv[1]=='smoke':
        train(-1,8192)
    else:
        first, count, extend = map(int,sys.argv[1:4])
        t0 = process_time()
        for j in range(first,first+count):
            t = process_time()
            path = D/'tmp'/f'state{j}.npz'
            if extend:
                import json
                with np.load(path) as r:
                    base = r['weights']
                    st = r['state'], json.loads(str(r['rng']))
                w, _ = train(j,AGES[2],AGES[1],st)
                weights = np.concatenate((base,w))
            else:
                import json
                weights, (s,r) = train(j,AGES[1])
                np.savez(path,weights=weights,state=s,rng=json.dumps(r))
            np.save(D/'tmp'/f'w{j}.npy',weights)
            print("j",j,"ages",AGES[:len(weights)],"CPU",round(process_time()-t,3),"cumulative",round(process_time()-t0,3))
