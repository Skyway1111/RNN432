"""Ordinary-sized minibatches with independent conditional directions, and an iid control."""
from common import H, K, L, ORDERS, ROOT, Y, np, pool, process_time, reps, run, select, start
from design import digest
import sys

BEGIN = 5592000
N = 64


def make(seed, stratified, batch=1024):
    rng = np.random.default_rng([seed, 5])
    n = K*L
    x = np.empty((H, batch, 2))
    if stratified:
        # Draw each example independently within its sector or the opposite sector.
        for j in range(K):
            theta=np.pi/4 + np.pi*((j+rng.random((L,batch)))/K+rng.integers(2,size=(L,batch)))
            radius=np.sqrt(-2*np.log1p(-rng.random((L,batch))))
            part=x[j*L:(j+1)*L]
            part[...,0] = radius*np.cos(theta)
            part[...,1] = radius*np.sin(theta)
    else:
        rng.standard_normal(out=x[:n])
    np.random.default_rng([seed,6]).standard_normal(out=x[n:])
    return x


def propose(first=BEGIN, n=N):
    proposals, cost = [], []
    for seed in range(first,first+n):
        state=start(seed)
        t=process_time()
        out=run(state,reps(),mode=1)[0]
        proposals.append(select(out[:,1]))
        cost.append(process_time()-t)
    proposals=np.array(proposals,np.int16)
    print('transfer picks',first,n,digest(proposals),'mean design CPU',np.mean(cost),flush=True)
    np.savez(ROOT/'tmp'/f'proposals{first}.npz',picks=proposals,cost=cost)


def transfer(first=BEGIN,n=N,batch=1024):
    proposals=np.load(ROOT/'tmp'/f'proposals{first}.npz')['picks']
    print('read transfer picks',digest(proposals),flush=True)
    obs, costs = [], []
    for i, picks in enumerate(proposals):
        if i>=n:
            break
        s=start(first+i)
        pair, timing=[],[]
        for stratified in (True,False):
            t=process_time()
            x=make(first+i,stratified,batch)
            setup=process_time()-t
            out, _, _, _, work, cpu=run(s,x,ORDERS[picks])
            pair.append(out[:,1]); timing.append([setup,work,cpu])
            del x
        obs.append(pair); costs.append(timing)
        if i%16==15 or i+1==n:
            print('transfer completed',i+1, 'CPU',round(process_time(),3),flush=True)
    obs=np.array(obs)
    print('min slack',obs[...,5].min(),'fast slow late means',obs[...,1].mean(0),flush=True)
    np.savez_compressed(ROOT/'tmp'/f'transfer{first}.npz',obs=obs,costs=costs,picks=proposals[:n])


if __name__=='__main__':
    {'propose':propose,'transfer':transfer}[sys.argv[1]](*map(int,sys.argv[2:]))
