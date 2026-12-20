"""Recover either primary row permutation without rerunning training."""
import json,sys
from common import *

def archive(path=root/'forecasts.npz'):
    w=np.stack([np.load(cache/f'vf{i}.npy') for i in range(N)])
    assert digest(w)==json.loads((root/'seal.json').read_text())['forecast_weights']
    ref=np.load(cache/'refw.npy')
    np.savez_compressed(path,virtual=w,reference=ref)
    print('forecast array SHA',digest(w),'reference',digest(ref))

def permutation(z):
    # Each output slot stores a source row in pool.transpose(0,2,1).reshape(-1,10).
    index=np.arange(POOL*1024,dtype=np.int32).reshape(POOL,1024)
    offset=z.astype(np.int32)*((LATE-FORK)*1024)
    index[EARLY]+=offset
    index[RESERVE]-=offset
    return index

def recover(seed):
    i=seed-KEY
    if not 0<=i<N: raise ValueError('use a seed in 5600000..5600095')
    f=np.load(root/'forecasts.npz')
    x=gen(5602000,POOL)
    ref=sum(pressure(w,x) for w in f['reference'])/16
    forecast=sum(pressure(w,x) for w in f['virtual'][i])*.5
    bits=pack(forecast-ref)
    assert digest(bits)==json.loads((root/'seal.json').read_text())[str(i)]['own']
    z=unpack(bits)
    for tag,swap in [('fast',z),('slow',~z)]:
        path=cache/f'{seed}-{tag}.npy'
        np.save(path,permutation(swap))
        print('predicted',tag,path)
    print('source indices use pool seed 5602000, transpose(0,2,1), flatten first two axes')

if __name__=='__main__': recover(int(sys.argv[1]))
