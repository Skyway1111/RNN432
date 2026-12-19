"""Price frozen predictions by wall time. Hits from the clock never enter inference."""
import sys
from time import process_time
from study import *
from native_clock import measure

def clock(group,dev=False,where=OUT):
    data=load(where/f'forecast{group}.npz')
    W=panel(group,dev)[:len(data['W'])]
    t=process_time()
    obs=measure(W,2400400 if dev else 2411000,group)
    np.testing.assert_array_equal(obs['W'],data['W'])
    np.testing.assert_allclose(obs['values'][:,:,[0,1,4,5]],data['model'][:,:,[0,1,4,5],0],rtol=0,atol=2e-7)
    n=min(len(W),24)
    verify=measure(W[:n],2400410 if dev else 2411010,group,10,obs['matched'][:n,:,0])
    np.testing.assert_array_equal(verify['values'],obs['values'][:n])
    record={k:obs[k] for k in ('clock','rows','matched')}
    record.update(recheck=verify['clock'],direct=verify['matched'])
    save(where/f'time{group}.npz',**record)
    print('clock',group,len(W),digest(**record),round(process_time()-t,1),flush=True)

if __name__=='__main__':
    for g in map(int,sys.argv[2:]):clock(g,sys.argv[1]=='dev')
