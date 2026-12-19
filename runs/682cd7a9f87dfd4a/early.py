"""Explore the same intervention at earlier ages without using the future cell assignment."""
import sys
from time import monotonic

from spec import *

AGES = (2048,4096)
EARMS = tuple('N A U V CEh CEs sign other'.split())


def lock():
    from analytic import panels,stats
    from blocks import cat
    prefix = cat('pre',512)['w'][:,0,:2]
    x,pre,*_ = panels(TEST)
    ids,terms,vetos = [],[],[]
    for ws in prefix:
        pair = [select(w,x) for w in ws]
        ids.append(pair)
        terms.append([stats(w,pre,j,k)[0] for w,(j,k) in zip(ws,pair)])
        vetos.append([unpack(w)[2][:,j].mean()-unpack(w)[2][9,j] for w,(j,k) in zip(ws,pair)])
    data = dict(sites=np.array(ids),terms=np.array(terms),veto=np.array(vetos))
    print('early all preintervention selections and forecasts',digest(*data.values()))
    np.savez(HERE/'early_forecast.npz',**data)


def pilot_or_acquire(start,n,replay):
    from acquire import BLOCK,load,record
    from train import Trainer,initial,setup,resources,th
    assert start%BLOCK==n%BLOCK==0
    kernel = setup()
    pre = Trainer(kernel,BLOCK)
    edit = Trainer(kernel,BLOCK,EARMS)
    selection = np.load(HERE/'early_forecast.npz')['sites']
    for i in range(start,start+n,BLOCK):
        tic = monotonic()
        ref = load('pre',i)
        pre.start(initial(FIRST+i,BLOCK),0,FIRST+i+2000)
        pre.advance(AGES[0])
        np.testing.assert_array_equal(pre.state()[:,0,0],ref['w'][:,0,0])
        all_runs = []
        for t,age in enumerate(AGES):
            state = pre.state()[:,0]
            rng = th.cuda.get_rng_state()
            edit.start(state,age,DEV+2950,selection[i:i+BLOCK,t])
            th.cuda.set_rng_state(rng)
            out = edit.run((age+64,2*age))
            np.testing.assert_array_equal(ref['w'][:,0,t+1],out['w'][:,0,-1])
            np.testing.assert_array_equal(ref['x'][:,t+1],out['x'][:,-1])
            all_runs.append(out['w'])
            th.cuda.set_rng_state(rng)
            pre.advance(age)
            np.testing.assert_array_equal(out['state'][:,0],pre.state()[:,0])
        np.testing.assert_array_equal(ref['state'],pre.state())
        record('early',i,dict(w=np.stack(all_runs,1)),replay)
        print('both natural prefixes, inputs and optimizer exact. seconds',monotonic()-tic)
    resources()


def pack(n):
    from blocks import cat
    z = cat('early',n)
    np.savez_compressed(HERE/'early.npz',**z)
    print('early raw archive',n,digest(*z.values()))


if __name__=='__main__':
    if sys.argv[1]=='lock':
        lock()
    elif sys.argv[1]=='pack':
        pack(int(sys.argv[2]))
    else:
        pilot_or_acquire(*map(int,sys.argv[1:3]),len(sys.argv)>3)
